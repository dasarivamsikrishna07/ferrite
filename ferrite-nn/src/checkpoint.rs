//! Resumable training checkpoints: weights + AdamW moments + step + data-sampler state.
//!
//! A checkpoint holds everything a run needs to continue *exactly* as if it had never stopped
//! (the `resume_is_bit_identical` test checks this). One safetensors file:
//!
//! | tensor name        | contents                                   |
//! |--------------------|--------------------------------------------|
//! | `<param>`          | the weights, same names as `Gpt::save`     |
//! | `opt.m.<param>`    | AdamW first moment                         |
//! | `opt.v.<param>`    | AdamW second moment                        |
//!
//! Metadata: `step` (next step to run), `rng` (sampler state), `adam_step`, `model_config` (the
//! model's [`Config::describe`](crate::gpt::Config::describe)), plus caller extras. Only when some
//! parameter's AdamW update count differs from `adam_step` (it was frozen, or had no gradient, on
//! some step) is `adam_param_steps` added: the counts in parameter order, comma-separated. Without
//! freezing, files are exactly what they were before that key existed.
//!
//! Moments of a parameter the optimizer never allocated (frozen since the start) are saved as
//! zeros, which is what they are.
//!
//! [`load`] refuses a checkpoint whose `model_config` differs from the model it is loaded into, so
//! a run can never resume as a different architecture variant (a RoPE model would otherwise happily
//! load a GPT-2 checkpoint and ignore its `wpe`). Checkpoints written before `model_config` existed
//! load only into the plain GPT-2 architecture, which is all that existed then.
//!
//! Files are written to `<path>.tmp` and then renamed, so a crash mid-write (the machine running
//! out of memory, a laptop lid closing) never leaves a truncated checkpoint behind.

use std::io;

use ferrite_core::{Tensor, safetensors};

use crate::gpt::Arch;
use crate::{AdamW, Gpt};

/// Metadata key of the per-parameter AdamW update counts (see the module docs).
pub const PARAM_STEPS: &str = "adam_param_steps";

pub struct Resume {
    pub step: u64,
    pub rng: u64,
    pub metadata: Vec<(String, String)>,
}

pub fn save(
    path: &str,
    model: &Gpt,
    opt: &AdamW,
    step: u64,
    rng: u64,
    extra: &[(&str, &str)],
) -> io::Result<()> {
    let params = model.parameters();
    let mut owned: Vec<(String, Tensor)> = params.clone();
    // an unallocated (never-updated frozen) moment is all zeros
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
    let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let (step_s, rng_s, adam_s, cfg_s) = (
        step.to_string(),
        rng.to_string(),
        opt.steps_taken().to_string(),
        model.cfg.describe(),
    );
    let mut meta: Vec<(&str, &str)> = vec![
        ("step", &step_s),
        ("rng", &rng_s),
        ("adam_step", &adam_s),
        ("model_config", &cfg_s),
    ];
    let per_param = opt.param_steps();
    let steps_s = per_param
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    if per_param.iter().any(|&t| t != opt.steps_taken()) {
        meta.push((PARAM_STEPS, &steps_s));
    }
    meta.extend_from_slice(extra);

    let tmp = format!("{path}.tmp");
    safetensors::save(&tmp, &refs, &meta)?;
    std::fs::rename(&tmp, path)
}

/// Load weights into `model` and moments into `opt`; returns where to continue from.
pub fn load(path: &str, model: &Gpt, opt: &mut AdamW) -> io::Result<Resume> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let st = safetensors::SafeTensors::load(path)?;
    match st.metadata.get("model_config") {
        Some(saved) if *saved != model.cfg.describe() => {
            return Err(bad(format!(
                "checkpoint {path} is for a different model: {saved}; this run is {}",
                model.cfg.describe()
            )));
        }
        None if model.cfg.arch != Arch::GPT2 => {
            return Err(bad(format!(
                "checkpoint {path} records no model_config (it predates the architecture options), \
                 so it can only resume a plain GPT-2 model, not {}",
                model.cfg.describe()
            )));
        }
        _ => {}
    }
    // Validate everything (moments, metadata) before touching the model or the optimizer, so a
    // bad checkpoint returns Err and leaves both as they were.
    let params = model.parameters();
    if opt.moments().len() != params.len() {
        return Err(bad(format!(
            "the optimizer tracks {} parameters, the model has {}",
            opt.moments().len(),
            params.len()
        )));
    }
    let mut state = Vec::with_capacity(params.len());
    for (name, p) in &params {
        let get = |k: String| -> io::Result<Vec<f32>> {
            match st.tensors.get(&k) {
                None => Err(bad(format!("checkpoint {path} is missing {k}"))),
                Some((shape, v)) if shape.as_slice() != p.shape() || v.len() != p.numel() => {
                    Err(bad(format!(
                        "{k}: shape {shape:?} in the checkpoint, the parameter is {:?}",
                        p.shape()
                    )))
                }
                Some((_, v)) => Ok(v.clone()),
            }
        };
        state.push((get(format!("opt.m.{name}"))?, get(format!("opt.v.{name}"))?));
    }
    let meta = |k: &str| -> io::Result<u64> {
        st.metadata
            .get(k)
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| bad(format!("missing metadata {k}")))
    };
    let (adam_step, step, rng) = (meta("adam_step")?, meta("step")?, meta("rng")?);
    let param_steps = match st.metadata.get(PARAM_STEPS) {
        None => None,
        Some(list) => {
            let steps: Vec<u64> = list
                .split(',')
                .map(|x| x.parse())
                .collect::<Result<_, _>>()
                .map_err(|e| bad(format!("{PARAM_STEPS} in {path}: {e}")))?;
            if steps.len() != params.len() {
                return Err(bad(format!(
                    "{PARAM_STEPS} in {path} has {} entries, the model has {} parameters",
                    steps.len(),
                    params.len()
                )));
            }
            Some(steps)
        }
    };
    // the file is parsed once and shared with the weight loader (it used to be read twice)
    model.load_weights_from(&st, path)?;
    opt.restore(adam_step, state);
    if let Some(steps) = param_steps {
        opt.restore_param_steps(steps);
    }
    let metadata = st
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Ok(Resume {
        step,
        rng,
        metadata,
    })
}
