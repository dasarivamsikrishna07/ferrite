//! LoRA (Hu et al., 2021) and rank-stabilised LoRA (Kalajdzievski, 2023) adapters for [`Linear`]
//! layers, injected into a [`Gpt`] by target name.
//!
//! An adapter adds a trainable low-rank update to a frozen weight. With this crate's `x @ W`
//! orientation (`W` is `[in, out]`):
//!
//! ```text
//! y = x @ W + b + scaling · dropout(x) @ A @ B        A: [in, r]   B: [r, width]
//! scaling = alpha / r          (LoRA)
//! scaling = alpha / sqrt(r)    (RSLoRA: keeps the update's scale stable as r grows)
//! ```
//!
//! `A` starts N(0, 1/√in) and `B` starts at **zero**, so a freshly adapted model computes exactly
//! what the base model computes (the adapter output is a matmul by an all-zero matrix, i.e. exact
//! zeros) while the gradient of `B` is non-zero from the first step.
//!
//! An adapter may cover only a block of a layer's output columns: the fused attention projection
//! `qkv` produces q | k | v, so targeting `q` and `v` attaches two adapters to the same [`Linear`],
//! one writing columns `[0, C)` and one the v columns. Their outputs are laid side by side (zeros
//! in between) with [`Tensor::concat`] and added once.
//!
//! # Targets
//!
//! | target            | layer (in every block)         | columns                          |
//! |-------------------|--------------------------------|----------------------------------|
//! | `q`, `k`, `v`     | `attn.qkv`                     | the q, k or v block              |
//! | `qkv`             | `attn.qkv`                     | all (one adapter for the fused projection) |
//! | `o`               | `attn.proj`                    | all                              |
//! | `fc`              | `mlp.fc` (GELU MLP)            | all                              |
//! | `gate`, `up`      | `mlp.gate`, `mlp.up` (SwiGLU)  | all                              |
//! | `down`            | `mlp.proj`                     | all                              |
//! | `attn`            | = `q,k,v,o`                    |                                  |
//! | `mlp`             | every MLP matrix the model has |                                  |
//! | `all`             | = `attn,mlp`                   |                                  |
//!
//! Naming an MLP matrix the architecture does not have (`gate` on a GELU model) is an error.
//!
//! # Parameters, freezing and the optimizer
//!
//! Adapter tensors are listed by the [`Linear`] after its own: `lora_a`, `lora_b` for a full-width
//! adapter, `lora_q_a`, `lora_q_b` (etc.) for a column block, e.g. `h0.attn.qkv.lora_v_b`. The base
//! names are untouched. [`Gpt::add_lora`] freezes every non-adapter parameter, so
//! [`Module::trainable_parameters`] (and [`Gpt::lora_parameters`]) are exactly the adapters: give
//! only those to [`AdamW`]. Backward then computes no weight gradient for any base matrix.
//!
//! # Merging
//!
//! [`Gpt::merge_lora`] folds `scaling · A @ B` into each base weight and marks the adapters
//! merged (the forward then skips them, so the output is unchanged up to float rounding);
//! [`Gpt::unmerge_lora`] subtracts it again. [`Gpt::remove_lora`] drops the adapters, optionally
//! merging first: the result is a plain model that saves and loads like the base. [`Gpt::save`]
//! refuses a model with merged-but-attached adapters, which would otherwise be applied twice when
//! loaded back.
//!
//! # Dropout
//!
//! With `dropout > 0` the adapter's input is dropped (inverted dropout: kept values are scaled by
//! `1 / (1 − p)`) only while gradients are being recorded; under [`ferrite_core::no_grad`]
//! (evaluation, generation) and in the KV-cache path the adapter is deterministic. The masks come
//! from a per-adapter xorshift stream: [`Gpt::reseed_lora_dropout`] sets it, which is how a trainer
//! makes masks a function of the step (and so resumable).
//!
//! # Adapter files
//!
//! [`save_adapters`] writes only the adapter tensors (plus, optionally, their AdamW moments) to a
//! safetensors file, with the [`LoraConfig::describe`] text and the base model's
//! [`Config::describe`](crate::Config::describe) as metadata. [`load_adapters`] reads one into a
//! model that already has the same adapters; [`apply_adapter_file`] adds the adapters the file
//! describes to a base model and loads them.

use std::cell::Cell;
use std::io;

use ferrite_core::{Tensor, is_grad_enabled, kernels, safetensors};

use crate::gpt::Gpt;
use crate::layers::{FeedForward, Linear};
use crate::module::Module;
use crate::optim::AdamW;

/// Metadata key holding [`LoraConfig::describe`] in adapter files.
pub const LORA_CONFIG: &str = "lora_config";
/// Metadata key of the base model's `Config::describe` in adapter files.
pub const MODEL_CONFIG: &str = "model_config";

/// The layers an adapter can be attached to (see the [module docs](self)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LoraTarget {
    Q,
    K,
    V,
    Qkv,
    O,
    Fc,
    Gate,
    Up,
    Down,
}

impl LoraTarget {
    pub fn name(self) -> &'static str {
        match self {
            LoraTarget::Q => "q",
            LoraTarget::K => "k",
            LoraTarget::V => "v",
            LoraTarget::Qkv => "qkv",
            LoraTarget::O => "o",
            LoraTarget::Fc => "fc",
            LoraTarget::Gate => "gate",
            LoraTarget::Up => "up",
            LoraTarget::Down => "down",
        }
    }

    /// Parse a comma-separated list of targets and groups (`attn`, `mlp`, `all`). Groups that
    /// depend on the MLP kind are expanded by [`Gpt::add_lora`]; here `mlp` becomes
    /// `fc,gate,up,down` with the absent ones skipped later. Duplicates are removed; the result is
    /// sorted.
    pub fn parse_list(s: &str) -> Result<(Vec<LoraTarget>, bool), String> {
        let mut out = Vec::new();
        let mut mlp_group = false;
        for item in s.split(',').map(str::trim).filter(|x| !x.is_empty()) {
            use LoraTarget::*;
            match item {
                "q" => out.push(Q),
                "k" => out.push(K),
                "v" => out.push(V),
                "qkv" => out.push(Qkv),
                "o" => out.push(O),
                "fc" => out.push(Fc),
                "gate" => out.push(Gate),
                "up" => out.push(Up),
                "down" => out.push(Down),
                "attn" => out.extend([Q, K, V, O]),
                "mlp" => mlp_group = true,
                "all" => {
                    out.extend([Q, K, V, O]);
                    mlp_group = true;
                }
                o => {
                    return Err(format!(
                        "unknown LoRA target {o:?}; expected q, k, v, qkv, o, fc, gate, up, \
                         down, attn, mlp or all"
                    ));
                }
            }
        }
        out.sort();
        out.dedup();
        if out.is_empty() && !mlp_group {
            return Err("no LoRA targets given".into());
        }
        Ok((out, mlp_group))
    }
}

/// What to adapt and how.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraConfig {
    /// Rank r of every adapter (>= 1).
    pub rank: usize,
    /// The update is scaled by `alpha / r` (or `alpha / sqrt(r)` with `rslora`).
    pub alpha: f32,
    /// Dropout probability on the adapter input, in [0, 1). 0 disables it.
    pub dropout: f32,
    /// Rank-stabilised scaling `alpha / sqrt(r)`.
    pub rslora: bool,
    /// The target list as text (see [`LoraTarget::parse_list`]), e.g. `"q,v"` or `"all"`.
    pub targets: String,
    /// Seed of the `A` initialisation (one stream per adapter, in model order).
    pub seed: u64,
}

impl Default for LoraConfig {
    /// r = 8, alpha = 16, no dropout, plain LoRA scaling, targets `q,v` (the original paper's
    /// choice), seed 0.
    fn default() -> LoraConfig {
        LoraConfig {
            rank: 8,
            alpha: 16.0,
            dropout: 0.0,
            rslora: false,
            targets: "q,v".into(),
            seed: 0,
        }
    }
}

impl LoraConfig {
    /// `alpha / r`, or `alpha / sqrt(r)` with `rslora`.
    pub fn scaling(&self) -> f32 {
        if self.rslora {
            self.alpha / (self.rank as f32).sqrt()
        } else {
            self.alpha / self.rank as f32
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.rank == 0 {
            return Err("LoRA rank must be at least 1".into());
        }
        if !(self.alpha.is_finite() && self.alpha > 0.0) {
            return Err(format!(
                "LoRA alpha {} must be a positive number",
                self.alpha
            ));
        }
        if !(self.dropout.is_finite() && (0.0..1.0).contains(&self.dropout)) {
            return Err(format!("LoRA dropout {} must be in [0, 1)", self.dropout));
        }
        LoraTarget::parse_list(&self.targets).map(|_| ())
    }

    /// A stable text form (one `key=value` per line) stored in adapter files. Everything that
    /// changes what the adapters compute: rank, alpha, rslora, dropout and the targets in
    /// canonical form. The init seed is not included (it does not matter once weights are loaded).
    pub fn describe(&self) -> String {
        let targets = match LoraTarget::parse_list(&self.targets) {
            Ok((t, mlp)) => {
                let mut v: Vec<&str> = t.iter().map(|t| t.name()).collect();
                if mlp {
                    v.push("mlp");
                }
                v.join(",")
            }
            Err(_) => self.targets.clone(),
        };
        format!(
            "rank={}\nalpha={:?}\ndropout={:?}\nrslora={}\ntargets={targets}\n",
            self.rank, self.alpha, self.dropout, self.rslora
        )
    }

    /// Inverse of [`LoraConfig::describe`] (seed 0).
    pub fn parse(text: &str) -> Result<LoraConfig, String> {
        let mut c = LoraConfig::default();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| format!("bad LoRA config line {line:?}"))?;
            let num = |what: &str| format!("LoRA config {k} = {v:?}: expected {what}");
            match k {
                "rank" => c.rank = v.parse().map_err(|_| num("an integer"))?,
                "alpha" => c.alpha = v.parse().map_err(|_| num("a number"))?,
                "dropout" => c.dropout = v.parse().map_err(|_| num("a number"))?,
                "rslora" => c.rslora = v.parse().map_err(|_| num("true or false"))?,
                "targets" => c.targets = v.to_string(),
                o => return Err(format!("unknown LoRA config key {o:?}")),
            }
        }
        c.validate()?;
        Ok(c)
    }
}

/// One adapter: `scaling · dropout(x) @ a @ b`, written to output columns
/// `offset .. offset + width` of the [`Linear`] it is attached to.
pub struct LoraAdapter {
    /// `[in, r]`, N(0, 1/√in) at creation.
    pub a: Tensor,
    /// `[r, width]`, zero at creation.
    pub b: Tensor,
    pub scaling: f32,
    pub dropout: f32,
    /// First output column of the layer this adapter writes.
    pub offset: usize,
    /// `""` for a full-width adapter, otherwise the column block's name (`"q"`, `"k"`, `"v"`).
    pub tag: String,
    merged: Cell<bool>,
    rng: Cell<u64>,
}

impl LoraAdapter {
    /// A new adapter for a layer with `in_features` inputs, covering `width` output columns from
    /// `offset`. `a` is N(0, 1/√in) from `seed`, `b` zero; both trainable.
    #[allow(clippy::too_many_arguments)] // every argument is a distinct, required setting
    pub fn new(
        in_features: usize,
        width: usize,
        offset: usize,
        tag: &str,
        rank: usize,
        scaling: f32,
        dropout: f32,
        seed: u64,
    ) -> LoraAdapter {
        let std = 1.0 / (in_features.max(1) as f32).sqrt();
        LoraAdapter {
            a: Tensor::randn(&[in_features, rank], std, seed).requires_grad(),
            b: Tensor::zeros(&[rank, width]).requires_grad(),
            scaling,
            dropout,
            offset,
            tag: tag.to_string(),
            merged: Cell::new(false),
            rng: Cell::new(mix(seed ^ 0xD5A6_1266_F0C9_392C)),
        }
    }

    pub fn rank(&self) -> usize {
        self.a.shape()[1]
    }

    pub fn in_features(&self) -> usize {
        self.a.shape()[0]
    }

    pub fn width(&self) -> usize {
        self.b.shape()[1]
    }

    /// Whether `scaling · a @ b` is currently folded into the base weight.
    pub fn is_merged(&self) -> bool {
        self.merged.get()
    }

    /// Local parameter name of `a`: `lora_a`, or `lora_<tag>_a` for a column block.
    pub fn a_name(&self) -> String {
        if self.tag.is_empty() {
            "lora_a".into()
        } else {
            format!("lora_{}_a", self.tag)
        }
    }

    /// Local parameter name of `b`.
    pub fn b_name(&self) -> String {
        if self.tag.is_empty() {
            "lora_b".into()
        } else {
            format!("lora_{}_b", self.tag)
        }
    }

    /// Set the dropout mask stream.
    pub fn reseed(&self, seed: u64) {
        self.rng.set(mix(seed) | 1);
    }

    /// `scaling · a @ b` as a `[in, width]` row-major matrix.
    pub fn delta_weight(&self) -> Vec<f32> {
        let (i, r, w) = (self.in_features(), self.rank(), self.width());
        // to_vec, not data(): the adapter may live on a GPU (a host copy either way)
        let mut d = kernels::matmul(&self.a.to_vec(), &self.b.to_vec(), 1, i, r, w, false);
        d.iter_mut().for_each(|v| *v *= self.scaling);
        d
    }

    /// `scaling · dropout(x) @ a @ b` for `x [.., in]` -> `[.., width]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let input = if self.dropout > 0.0 && is_grad_enabled() {
            let keep = 1.0 / (1.0 - self.dropout);
            let mut s = self.rng.get();
            let mask: Vec<f32> = (0..x.numel())
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let u = (s >> 11) as f64 / (1u64 << 53) as f64;
                    if u < f64::from(self.dropout) {
                        0.0
                    } else {
                        keep
                    }
                })
                .collect();
            self.rng.set(s);
            x.mul(&Tensor::from_vec(mask, x.shape()).to(x.device()))
        } else {
            x.clone()
        };
        input.matmul(&self.a).matmul(&self.b).scale(self.scaling)
    }
}

/// SplitMix64 finaliser (seeds per-adapter streams).
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Whether a full parameter name belongs to a LoRA adapter (its last segment starts `lora_`).
pub fn is_lora_param(name: &str) -> bool {
    name.rsplit('.')
        .next()
        .is_some_and(|s| s.starts_with("lora_"))
}

/// The summed output of `layer`'s unmerged adapters, laid out over all its output columns, or
/// `None` when there is nothing to add.
pub(crate) fn adapter_delta(layer: &Linear, x: &Tensor) -> Option<Tensor> {
    let mut active: Vec<&LoraAdapter> = layer.lora.iter().filter(|a| !a.is_merged()).collect();
    if active.is_empty() {
        return None;
    }
    let out = layer.out_features();
    if let [a] = active.as_slice()
        && a.offset == 0
        && a.width() == out
    {
        return Some(a.forward(x));
    }
    active.sort_by_key(|a| a.offset);
    let lead = &x.shape()[..x.ndim() - 1];
    let zeros = |n: usize| {
        let mut s = lead.to_vec();
        s.push(n);
        Tensor::zeros(&s).to(x.device())
    };
    let mut pieces = Vec::with_capacity(2 * active.len() + 1);
    let mut col = 0;
    for a in active {
        if a.offset > col {
            pieces.push(zeros(a.offset - col));
        }
        pieces.push(a.forward(x));
        col = a.offset + a.width();
    }
    if col < out {
        pieces.push(zeros(out - col));
    }
    let refs: Vec<&Tensor> = pieces.iter().collect();
    Some(Tensor::concat(&refs, lead.len()))
}

impl Linear {
    /// Attach an adapter. Errors if its input size differs from the layer's, its columns fall
    /// outside the layer, it overlaps an adapter already attached, or its tag is taken. The
    /// adapter's tensors are moved to the layer weight's device (a no-op on the CPU).
    pub fn add_adapter(&mut self, adapter: LoraAdapter) -> Result<(), String> {
        if adapter.in_features() != self.in_features() {
            return Err(format!(
                "adapter takes {} inputs, the layer {}",
                adapter.in_features(),
                self.in_features()
            ));
        }
        let (lo, hi) = (adapter.offset, adapter.offset + adapter.width());
        if hi > self.out_features() || adapter.width() == 0 {
            return Err(format!(
                "adapter columns {lo}..{hi} do not fit a layer with {} outputs",
                self.out_features()
            ));
        }
        for a in &self.lora {
            if a.tag == adapter.tag {
                return Err(format!(
                    "an adapter named {:?} is already attached",
                    a.a_name()
                ));
            }
            if lo < a.offset + a.width() && a.offset < hi {
                return Err(format!(
                    "adapter columns {lo}..{hi} overlap {} ({}..{})",
                    a.a_name(),
                    a.offset,
                    a.offset + a.width()
                ));
            }
        }
        let device = self.w.device();
        for t in [&adapter.a, &adapter.b] {
            t.try_move_to(device)
                .map_err(|e| format!("adapter to {device}: {e}"))?;
        }
        self.lora.push(adapter);
        Ok(())
    }

    /// Fold every unmerged adapter into `w` (`w[:, cols] += scaling · a @ b`).
    pub fn merge_adapters(&self) {
        self.fold(1.0, false);
    }

    /// Subtract every merged adapter from `w` again.
    pub fn unmerge_adapters(&self) {
        self.fold(-1.0, true);
    }

    fn fold(&self, sign: f32, merged: bool) {
        let out = self.out_features();
        for a in self.lora.iter().filter(|a| a.is_merged() == merged) {
            let (d, w) = (a.delta_weight(), a.width());
            self.w.update_data(|wv| {
                for (i, row) in d.chunks(w).enumerate() {
                    let dst = &mut wv[i * out + a.offset..i * out + a.offset + w];
                    for (x, &dv) in dst.iter_mut().zip(row) {
                        *x += sign * dv;
                    }
                }
            });
            a.merged.set(!merged);
        }
    }
}

/// Mutable access to every Linear of a block that adapters can target, with its local name.
fn block_linears(blk: &mut crate::gpt::Block) -> Vec<(&'static str, &mut Linear)> {
    let mut v: Vec<(&'static str, &mut Linear)> = vec![
        ("attn.qkv", &mut blk.attn.qkv),
        ("attn.proj", &mut blk.attn.proj),
    ];
    match &mut blk.mlp {
        FeedForward::Gelu(m) => {
            v.push(("mlp.fc", &mut m.fc));
            v.push(("mlp.proj", &mut m.proj));
        }
        FeedForward::SwiGlu(m) => {
            v.push(("mlp.gate", &mut m.gate));
            v.push(("mlp.up", &mut m.up));
            v.push(("mlp.proj", &mut m.proj));
        }
    }
    v
}

impl Gpt {
    fn linears(&self) -> Vec<&Linear> {
        let mut v = Vec::new();
        for blk in &self.blocks {
            v.push(&blk.attn.qkv);
            v.push(&blk.attn.proj);
            match &blk.mlp {
                FeedForward::Gelu(m) => v.extend([&m.fc, &m.proj]),
                FeedForward::SwiGlu(m) => v.extend([&m.gate, &m.up, &m.proj]),
            }
        }
        v
    }

    fn adapters(&self) -> impl Iterator<Item = &LoraAdapter> {
        self.linears().into_iter().flat_map(|l| l.lora.iter())
    }

    /// Attach LoRA adapters to the targets in every block and freeze every parameter that is not
    /// an adapter. Returns the full names of the adapted layers (with the column block for `q`,
    /// `k`, `v`), e.g. `h0.attn.qkv[q]`.
    ///
    /// The model computes exactly what it did before (every `B` is zero). On `Err` (bad config,
    /// a target the architecture lacks, overlapping targets such as `qkv` with `q`) nothing is
    /// changed.
    pub fn add_lora(&mut self, cfg: &LoraConfig) -> Result<Vec<String>, String> {
        cfg.validate()?;
        let (mut targets, mlp_group) = LoraTarget::parse_list(&cfg.targets)?;
        let swiglu = matches!(
            self.blocks.first().map(|b| &b.mlp),
            Some(FeedForward::SwiGlu(_))
        );
        if mlp_group {
            if swiglu {
                targets.extend([LoraTarget::Gate, LoraTarget::Up, LoraTarget::Down]);
            } else {
                targets.extend([LoraTarget::Fc, LoraTarget::Down]);
            }
            targets.sort();
            targets.dedup();
        }
        for t in &targets {
            let ok = match t {
                LoraTarget::Fc => !swiglu,
                LoraTarget::Gate | LoraTarget::Up => swiglu,
                _ => true,
            };
            if !ok {
                return Err(format!(
                    "LoRA target {:?}: this model's MLP is {} and has no such matrix",
                    t.name(),
                    if swiglu { "SwiGLU" } else { "GELU" }
                ));
            }
        }
        if targets.contains(&LoraTarget::Qkv)
            && targets
                .iter()
                .any(|t| matches!(t, LoraTarget::Q | LoraTarget::K | LoraTarget::V))
        {
            return Err("LoRA target qkv overlaps q/k/v; use one or the other".into());
        }
        let (c, kvd) = (self.cfg.n_embd, self.cfg.kv_heads() * self.cfg.head_dim());
        let scaling = cfg.scaling();
        // (layer, tag, offset, width); None width = the whole layer
        let plan: Vec<(&str, &str, usize, Option<usize>)> = targets
            .iter()
            .map(|t| match t {
                LoraTarget::Q => ("attn.qkv", "q", 0, Some(c)),
                LoraTarget::K => ("attn.qkv", "k", c, Some(kvd)),
                LoraTarget::V => ("attn.qkv", "v", c + kvd, Some(kvd)),
                LoraTarget::Qkv => ("attn.qkv", "", 0, None),
                LoraTarget::O => ("attn.proj", "", 0, None),
                LoraTarget::Fc => ("mlp.fc", "", 0, None),
                LoraTarget::Gate => ("mlp.gate", "", 0, None),
                LoraTarget::Up => ("mlp.up", "", 0, None),
                LoraTarget::Down => ("mlp.proj", "", 0, None),
            })
            .collect();
        if self.adapters().next().is_some() {
            return Err("this model already has LoRA adapters; remove_lora first".into());
        }
        let mut seed = cfg.seed;
        let mut names = Vec::new();
        let mut failed = None;
        'blocks: for (i, blk) in self.blocks.iter_mut().enumerate() {
            for (name, lin) in block_linears(blk) {
                for (layer, tag, offset, width) in &plan {
                    if *layer != name {
                        continue;
                    }
                    let w = width.unwrap_or(lin.out_features());
                    seed = seed.wrapping_add(1);
                    let a = LoraAdapter::new(
                        lin.in_features(),
                        w,
                        *offset,
                        tag,
                        cfg.rank,
                        scaling,
                        cfg.dropout,
                        mix(seed),
                    );
                    if let Err(e) = lin.add_adapter(a) {
                        failed = Some(format!("h{i}.{name}: {e}"));
                        break 'blocks;
                    }
                    names.push(if tag.is_empty() {
                        format!("h{i}.{name}")
                    } else {
                        format!("h{i}.{name}[{tag}]")
                    });
                }
            }
        }
        if let Some(e) = failed {
            self.remove_lora(false);
            return Err(e);
        }
        self.visit_parameters(&mut |n, t| {
            if !is_lora_param(n) {
                t.set_requires_grad(false);
            }
        });
        Ok(names)
    }

    /// Whether any LoRA adapter is attached.
    pub fn has_lora(&self) -> bool {
        self.adapters().next().is_some()
    }

    /// Whether any attached adapter is currently merged into its base weight.
    pub fn lora_merged(&self) -> bool {
        self.adapters().any(LoraAdapter::is_merged)
    }

    /// The adapter tensors with their full names, in model order (what the optimizer and
    /// [`save_adapters`] take).
    pub fn lora_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_parameters()
            .into_iter()
            .filter(|(n, _)| is_lora_param(n))
            .collect()
    }

    /// Fold every adapter into its base weight (see the [module docs](self)).
    pub fn merge_lora(&self) {
        self.linears().iter().for_each(|l| l.merge_adapters());
    }

    /// Undo [`Gpt::merge_lora`].
    pub fn unmerge_lora(&self) {
        self.linears().iter().for_each(|l| l.unmerge_adapters());
    }

    /// Detach every adapter, merging it into the base weight first if `merge`. Base parameters
    /// stay frozen; call `unfreeze("")` to train them.
    pub fn remove_lora(&mut self, merge: bool) {
        if merge {
            self.merge_lora();
        } else {
            self.unmerge_lora();
        }
        for blk in &mut self.blocks {
            for (_, lin) in block_linears(blk) {
                lin.lora.clear();
            }
        }
    }

    /// Restart every adapter's dropout-mask stream from `seed` (adapter i gets its own stream).
    pub fn reseed_lora_dropout(&self, seed: u64) {
        for (i, a) in self.adapters().enumerate() {
            a.reseed(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        }
    }
}

fn bad(m: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m)
}

/// Write the adapter tensors of `model` (and, with `opt`, their AdamW moments as `opt.m.<name>`
/// / `opt.v.<name>` plus `adam_step` / `adam_param_steps` metadata) to `path`, atomically
/// (`<path>.tmp`, then rename). `opt` must have been built over [`Gpt::lora_parameters`].
pub fn save_adapters(
    path: &str,
    model: &Gpt,
    cfg: &LoraConfig,
    opt: Option<&AdamW>,
    extra: &[(&str, &str)],
) -> io::Result<()> {
    let params = model.lora_parameters();
    if params.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the model has no LoRA adapters to save",
        ));
    }
    let mut owned = params.clone();
    let mut adam = String::new();
    let mut steps = String::new();
    if let Some(opt) = opt {
        if opt.moments().len() != params.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the optimizer tracks {} tensors, the model has {} adapter tensors",
                    opt.moments().len(),
                    params.len()
                ),
            ));
        }
        let moment = |x: &Vec<f32>, p: &Tensor| {
            if x.len() == p.numel() {
                Tensor::from_vec(x.clone(), p.shape())
            } else {
                Tensor::zeros(p.shape())
            }
        };
        for ((name, p), (m, v)) in params.iter().zip(opt.moments()) {
            owned.push((format!("opt.m.{name}"), moment(m, p)));
            owned.push((format!("opt.v.{name}"), moment(v, p)));
        }
        adam = opt.steps_taken().to_string();
        steps = opt
            .param_steps()
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
    }
    let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let (lc, mc) = (cfg.describe(), model.cfg.describe());
    let mut meta: Vec<(&str, &str)> = vec![(LORA_CONFIG, &lc), (MODEL_CONFIG, &mc)];
    if opt.is_some() {
        meta.push(("adam_step", &adam));
        meta.push(("adam_param_steps", &steps));
    }
    meta.extend_from_slice(extra);
    let tmp = format!("{path}.tmp");
    safetensors::save(&tmp, &refs, &meta)?;
    std::fs::rename(&tmp, path)
}

/// Load an adapter file written by [`save_adapters`] into `model`, which must already carry the
/// same adapters (same [`LoraConfig::describe`], same base [`Config`](crate::Config)). With `opt`
/// (built over [`Gpt::lora_parameters`]) the file must hold the AdamW state too, and it is
/// restored. Everything is validated before anything is written: on `Err` the model and the
/// optimizer are unchanged. Returns the file's metadata.
pub fn load_adapters(
    path: &str,
    model: &Gpt,
    opt: Option<&mut AdamW>,
) -> io::Result<Vec<(String, String)>> {
    let st = safetensors::SafeTensors::load(path)?;
    load_adapters_from(&st, path, model, opt)
}

fn load_adapters_from(
    st: &safetensors::SafeTensors,
    path: &str,
    model: &Gpt,
    opt: Option<&mut AdamW>,
) -> io::Result<Vec<(String, String)>> {
    match st.metadata.get(MODEL_CONFIG) {
        Some(m) if *m == model.cfg.describe() => {}
        Some(m) => {
            return Err(bad(format!(
                "{path} was trained on a different base model: {m}; this model is {}",
                model.cfg.describe()
            )));
        }
        None => return Err(bad(format!("{path} has no {MODEL_CONFIG} metadata"))),
    }
    let params = model.lora_parameters();
    if params.is_empty() {
        return Err(bad(format!(
            "the model has no LoRA adapters to load {path} into (use apply_adapter_file)"
        )));
    }
    let mut problems = Vec::new();
    for k in st.tensors.keys() {
        let base = k
            .strip_prefix("opt.m.")
            .or_else(|| k.strip_prefix("opt.v."))
            .unwrap_or(k);
        if !params.iter().any(|(n, _)| n == base) {
            problems.push(format!("unexpected tensor {k}"));
        }
    }
    let check = |k: &str, p: &Tensor, problems: &mut Vec<String>| match st.tensors.get(k) {
        None => problems.push(format!("missing {k}")),
        Some((shape, v)) if shape.as_slice() != p.shape() || v.len() != p.numel() => {
            problems.push(format!("{k}: file {shape:?}, model {:?}", p.shape()))
        }
        Some(_) => {}
    };
    for (n, p) in &params {
        check(n, p, &mut problems);
        if opt.is_some() {
            check(&format!("opt.m.{n}"), p, &mut problems);
            check(&format!("opt.v.{n}"), p, &mut problems);
        }
    }
    let mut adam = None;
    if let Some(o) = &opt {
        if o.moments().len() != params.len() {
            problems.push(format!(
                "the optimizer tracks {} tensors, the model has {} adapter tensors",
                o.moments().len(),
                params.len()
            ));
        }
        let step: Option<u64> = st.metadata.get("adam_step").and_then(|s| s.parse().ok());
        let steps: Option<Vec<u64>> = st.metadata.get("adam_param_steps").and_then(|s| {
            s.split(',')
                .map(|x| x.parse().ok())
                .collect::<Option<Vec<u64>>>()
        });
        match (step, steps) {
            (Some(s), Some(v)) if v.len() == params.len() => adam = Some((s, v)),
            _ => problems.push("missing or malformed adam_step / adam_param_steps".into()),
        }
    }
    if !problems.is_empty() {
        return Err(bad(format!(
            "{path} does not fit this model's adapters: {}",
            problems.join("; ")
        )));
    }
    for (n, p) in &params {
        if let Some((_, v)) = st.tensors.get(n) {
            p.update_data(|d| d.copy_from_slice(v));
        }
    }
    if let (Some(o), Some((step, steps))) = (opt, adam) {
        let state = params
            .iter()
            .map(|(n, _)| {
                let get = |k: String| {
                    st.tensors
                        .get(&k)
                        .map(|(_, v)| v.clone())
                        .unwrap_or_default()
                };
                (get(format!("opt.m.{n}")), get(format!("opt.v.{n}")))
            })
            .collect();
        o.restore(step, state);
        o.restore_param_steps(steps);
    }
    Ok(st
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect())
}

/// Read the [`LoraConfig`] an adapter file was written with.
pub fn read_adapter_config(path: &str) -> io::Result<LoraConfig> {
    let st = safetensors::SafeTensors::load(path)?;
    let text = st
        .metadata
        .get(LORA_CONFIG)
        .ok_or_else(|| bad(format!("{path} has no {LORA_CONFIG} metadata")))?;
    LoraConfig::parse(text).map_err(|e| bad(format!("{path}: {e}")))
}

/// Add the adapters described by the file at `path` to a base `model` (which must have none) and
/// load their weights. Returns the file's [`LoraConfig`]. On `Err` the model has no adapters.
pub fn apply_adapter_file(path: &str, model: &mut Gpt) -> io::Result<LoraConfig> {
    let st = safetensors::SafeTensors::load(path)?;
    let text = st
        .metadata
        .get(LORA_CONFIG)
        .ok_or_else(|| bad(format!("{path} has no {LORA_CONFIG} metadata")))?;
    let cfg = LoraConfig::parse(text).map_err(|e| bad(format!("{path}: {e}")))?;
    model
        .add_lora(&cfg)
        .map_err(|e| bad(format!("{path}: {e}")))?;
    if let Err(e) = load_adapters_from(&st, path, model, None) {
        model.remove_lora(false);
        return Err(e);
    }
    Ok(cfg)
}
