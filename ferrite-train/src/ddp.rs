//! Data-parallel training (`devices = cuda:0,cuda:1`): one model replica per GPU, each driven by
//! its own thread, gradients all-reduced before clipping and AdamW (`ferrite_core::ddp`).
//!
//! # Design
//!
//! The thread that calls [`crate::train`] is rank 0: it owns the replica on the first device and
//! does everything a single-device run does (data, evaluation, logging, checkpoints, samples).
//! [`Replicas::start`] spawns one worker thread per further device; a worker builds the same
//! model from the same seed (or loads the same checkpoint), so every replica starts
//! bit-identical, which [`Replicas::check_in_sync`] verifies. Each optimizer step:
//!
//! 1. rank 0 splits the step's `grad_accum` micro-batches into one contiguous share per replica
//!    and sends each worker its share, the learning rate and the loss scale;
//! 2. every replica runs forward and backward over its share, each loss multiplied by
//!    `loss_scale / grad_accum` (the global micro-batch count), so the summed gradient is the
//!    gradient of the mean over the whole step, as with one device ([`crate::accumulate_share`]);
//! 3. the gradients are all-reduced (summed in rank order), so every replica holds the same
//!    gradient, bit for bit;
//! 4. every replica clips (fp16: unscales and checks for non-finite values) and steps AdamW. The
//!    replicas compute the same norm from the same gradient, so a non-finite gradient on *any*
//!    replica (it survives the sum) makes *every* replica skip the step; rank 0 checks that all
//!    replicas made the same decision with the same norm. Rank 0 owns the run's one
//!    [`LossScaler`](ferrite_nn::LossScaler) and sends its scale with each step, so the
//!    replicas cannot disagree about the scaler state.
//!
//! Evaluation and samples run on rank 0 alone (the other replicas wait); checkpoints are
//! written by rank 0 after checking that every replica's weights and AdamW state are
//! bit-identical to its own. A checkpoint holds no trace of the device count: a run resumes on
//! any number of devices (or on the CPU).
//!
//! # What is identical to a single device
//!
//! The update is the one a single device makes with gradient accumulation over the same
//! micro-batches, up to f32 summation order: replica `r`'s gradient is the sum over its share,
//! and the shares are summed in rank order, `((m₀ + m₁) + m₂) + m₃` on one device against
//! `(m₀ + m₁) + (m₂ + m₃)` on two. With one micro-batch per replica the two sums are the same
//! additions, except for a parameter whose gradient accumulates several contributions within one
//! backward pass (a tied embedding / LM head adds its two in a different order). The tests
//! measure and bound the difference.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

use ferrite_core::ddp::{Group, Replica, SyncStats, Transport};
use ferrite_core::{Device, MatmulPrecision, Tensor, set_matmul_precision};
use ferrite_nn::{AdamW, Config, Gpt, NonFiniteGrad, checkpoint, clip_grad_norm_scaled};

use crate::trainer::{accumulate_share, place};

/// One micro-batch: token ids and targets, `batch_size × ctx_len` each.
pub type Micro = (Vec<usize>, Vec<usize>);

/// How a worker builds its replica: the same model, seed and optimizer settings as rank 0's.
#[derive(Clone, Debug)]
pub struct ReplicaSpec {
    pub model: Config,
    pub seed: u64,
    pub weight_decay: f32,
    pub precision: MatmulPrecision,
    /// A checkpoint every replica loads (weights and AdamW state), as rank 0 does on resume.
    pub resume: Option<String>,
}

/// One optimizer step's settings, the same for every replica.
#[derive(Clone, Debug)]
pub struct StepArgs {
    pub batch_size: usize,
    pub ctx_len: usize,
    /// The dynamic loss scale (1 for fp32).
    pub loss_scale: f32,
    /// Clip the global gradient norm to this (`f32::INFINITY`: no clipping).
    pub max_norm: f32,
    pub lr: f32,
    /// Testing aid (`debug_nan_at`): put a NaN into rank 0's first gradient before the
    /// all-reduce, as an fp16 overflow on one replica would.
    pub poison: bool,
    /// Wait for every replica's GPU at the end of the step (for timing; the trainer does not).
    pub sync: bool,
}

/// What one replica's share of a step produced.
pub struct ShareOutcome {
    /// The sum of this share's micro-batch losses (unscaled).
    pub loss_sum: f32,
    /// The clipping outcome, the same on every replica: the true gradient norm, or why the
    /// step was skipped.
    pub clip: Result<f32, NonFiniteGrad>,
    /// The all-reduce on this replica.
    pub sync: SyncStats,
}

/// What a data-parallel step produced, as rank 0 reports it.
pub struct StepOutcome {
    /// The mean micro-batch loss over all replicas.
    pub loss: f32,
    pub clip: Result<f32, NonFiniteGrad>,
    /// Rank 0's all-reduce.
    pub sync: SyncStats,
}

/// One replica's part of a step: forward and backward over `micro` (its share of the step's
/// `total` micro-batches), all-reduce, clip, AdamW, `zero_grad`.
///
/// # Errors
/// If the all-reduce fails (another replica failed, or a CUDA error).
#[allow(clippy::too_many_arguments)]
pub fn replica_step(
    model: &Gpt,
    params: &[Tensor],
    opt: &mut AdamW,
    replica: &mut Replica,
    micro: &[Micro],
    total: usize,
    args: &StepArgs,
    poison: bool,
) -> Result<ShareOutcome, String> {
    let (b, t) = (args.batch_size, args.ctx_len);
    let loss_sum = accumulate_share(model, micro, b, t, args.loss_scale, total);
    if poison && let Some(mut g) = params[0].grad() {
        g[0] = f32::NAN;
        params[0].set_grad(g);
    }
    let sync = replica
        .all_reduce_grads(params)
        .map_err(|e| e.to_string())?;
    let clip = clip_grad_norm_scaled(params, args.max_norm, args.loss_scale);
    if clip.is_ok() {
        opt.step(params, args.lr);
    }
    params.iter().for_each(Tensor::zero_grad);
    if args.sync
        && let Device::Cuda(i) = replica.device()
    {
        ferrite_core::cuda_synchronize(i).map_err(|e| e.to_string())?;
    }
    Ok(ShareOutcome {
        loss_sum,
        clip,
        sync,
    })
}

/// A 64-bit fingerprint of a replica's training state: every weight, both AdamW moments, the
/// per-parameter step counts and the step counter, bit for bit. Equal fingerprints mean the
/// replicas would write the same checkpoint.
pub fn fingerprint(params: &[Tensor], opt: &AdamW) -> u64 {
    let mut h = Hash::new();
    for p in params {
        h.floats(&p.to_vec());
    }
    for (m, v) in opt.moments() {
        h.floats(&m);
        h.floats(&v);
    }
    for &s in opt.param_steps() {
        h.word(s);
    }
    h.word(opt.steps_taken());
    h.0
}

/// A fast 64-bit mixing hash (not cryptographic): enough to tell bit-identical states apart
/// from different ones.
struct Hash(u64);

impl Hash {
    fn new() -> Hash {
        Hash(0x9E37_79B9_7F4A_7C15)
    }

    fn word(&mut self, w: u64) {
        let x = (self.0 ^ w).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        self.0 = (x ^ (x >> 31)).wrapping_mul(0x94D0_49BB_1331_11EB);
    }

    fn floats(&mut self, v: &[f32]) {
        self.word(v.len() as u64);
        let mut pairs = v.chunks_exact(2);
        for p in &mut pairs {
            self.word(u64::from(p[0].to_bits()) | (u64::from(p[1].to_bits()) << 32));
        }
        for x in pairs.remainder() {
            self.word(u64::from(x.to_bits()));
        }
    }
}

enum Cmd {
    Step(StepArgs, Vec<Micro>, usize),
    Fingerprint,
    Memory,
    Stop,
}

enum Reply {
    Ready,
    Step {
        loss_sum: f32,
        clip: Result<f32, NonFiniteGrad>,
    },
    Fingerprint(u64),
    Memory(Option<(usize, usize)>),
}

struct Worker {
    rank: usize,
    device: Device,
    tx: Sender<Cmd>,
    rx: Receiver<Result<Reply, String>>,
    handle: Option<JoinHandle<()>>,
}

impl Worker {
    fn recv(&self) -> Result<Reply, String> {
        self.rx.recv().map_err(|_| {
            format!(
                "replica {} ({}) exited without replying",
                self.rank, self.device
            )
        })?
    }
}

/// The replicas of a data-parallel run, seen from rank 0 (the calling thread, which owns the
/// replica on the first device; see the [module docs](crate::ddp)).
pub struct Replicas {
    group: Group,
    replica: Replica,
    workers: Vec<Worker>,
}

impl Replicas {
    /// Spawn a worker thread for each device after the first; each builds its replica from
    /// `spec` and waits for steps. Rank 0's replica (on `devices[0]`) is the caller's.
    ///
    /// # Errors
    /// An invalid device list, or a worker that cannot build its replica (no such GPU, out of
    /// memory, the checkpoint cannot be read).
    pub fn start(devices: &[Device], spec: &ReplicaSpec) -> Result<Replicas, String> {
        let group = Group::new(devices).map_err(|e| e.to_string())?;
        let replica = group.join(0).map_err(|e| e.to_string())?;
        let mut me = Replicas {
            group: group.clone(),
            replica,
            workers: Vec::new(),
        };
        for (rank, &device) in devices.iter().enumerate().skip(1) {
            let (tx, crx) = channel();
            let (rtx, rx) = channel();
            let (g, s) = (group.clone(), spec.clone());
            let handle = std::thread::Builder::new()
                .name(format!("ferrite-replica-{rank}"))
                .spawn(move || worker(g, rank, device, s, crx, rtx))
                .map_err(|e| format!("starting the replica thread for {device}: {e}"))?;
            me.workers.push(Worker {
                rank,
                device,
                tx,
                rx,
                handle: Some(handle),
            });
        }
        for w in &me.workers {
            match w.recv()? {
                Reply::Ready => {}
                _ => return Err(format!("replica {}: unexpected reply", w.rank)),
            }
        }
        Ok(me)
    }

    /// Number of replicas (rank 0 included).
    pub fn size(&self) -> usize {
        self.workers.len() + 1
    }

    /// How the gradients travel (known after the first step).
    pub fn transport(&self) -> Option<Transport> {
        self.replica.transport()
    }

    /// One data-parallel optimizer step over `micro` (the step's micro-batches; their number
    /// must be a multiple of [`Replicas::size`]), rank 0 running its share on `model`.
    ///
    /// # Errors
    /// If any replica fails (its message), or the replicas disagree about the clipping step
    /// (they have diverged).
    pub fn step(
        &mut self,
        model: &Gpt,
        params: &[Tensor],
        opt: &mut AdamW,
        micro: &[Micro],
        args: &StepArgs,
    ) -> Result<StepOutcome, String> {
        let n = self.size();
        if micro.is_empty() || !micro.len().is_multiple_of(n) {
            return Err(format!(
                "{} micro-batches cannot be split evenly over {n} replicas",
                micro.len()
            ));
        }
        let k = micro.len() / n;
        let mut sent = vec![false; self.workers.len()];
        for (i, (w, share)) in self.workers.iter().zip(micro.chunks(k).skip(1)).enumerate() {
            let mut a = args.clone();
            a.poison = false;
            sent[i] = w.tx.send(Cmd::Step(a, share.to_vec(), micro.len())).is_ok();
        }
        if let Some(i) = sent.iter().position(|s| !s) {
            self.group.abort("a replica thread is gone");
            let w = &self.workers[i];
            return Err(format!("replica {} ({}) is not running", w.rank, w.device));
        }
        let own = replica_step(
            model,
            params,
            opt,
            &mut self.replica,
            &micro[..k],
            micro.len(),
            args,
            args.poison,
        );
        // every worker replies to every step, so collect all replies before judging
        let replies: Vec<Result<Reply, String>> = self.workers.iter().map(Worker::recv).collect();
        let errors: Vec<String> = replies
            .iter()
            .filter_map(|r| r.as_ref().err().cloned())
            .collect();
        let own = match own {
            Ok(o) => o,
            Err(e) => {
                // the first failure is the cause; an aborted group's message names it
                let mut all = errors;
                all.push(format!("replica 0 ({}): {e}", self.replica.device()));
                return Err(all.join("; "));
            }
        };
        if !errors.is_empty() {
            return Err(errors.join("; "));
        }
        let mut sum = own.loss_sum;
        for (w, r) in self.workers.iter().zip(replies) {
            let Ok(Reply::Step { loss_sum, clip }) = r else {
                return Err(format!("replica {}: unexpected reply to a step", w.rank));
            };
            if !same_outcome(&own.clip, &clip) {
                return Err(format!(
                    "the replicas diverged: replica 0 clipped to {:?}, replica {} ({}) to \
                     {clip:?}; their gradients differ after the all-reduce",
                    own.clip, w.rank, w.device
                ));
            }
            sum += loss_sum;
        }
        Ok(StepOutcome {
            loss: sum / micro.len() as f32,
            clip: own.clip,
            sync: own.sync,
        })
    }

    /// Every replica's [`fingerprint`], in rank order (rank 0's from `params` and `opt`).
    ///
    /// # Errors
    /// If a worker has failed.
    pub fn fingerprints(&self, params: &[Tensor], opt: &AdamW) -> Result<Vec<u64>, String> {
        for w in &self.workers {
            w.tx.send(Cmd::Fingerprint)
                .map_err(|_| format!("replica {} is not running", w.rank))?;
        }
        let mut all = vec![fingerprint(params, opt)];
        for w in &self.workers {
            match w.recv()? {
                Reply::Fingerprint(f) => all.push(f),
                _ => return Err(format!("replica {}: unexpected reply", w.rank)),
            }
        }
        Ok(all)
    }

    /// Check that every replica's weights and AdamW state are bit-identical to rank 0's;
    /// returns the common fingerprint.
    ///
    /// # Errors
    /// Naming the replicas that differ, or a failed worker.
    pub fn check_in_sync(&self, params: &[Tensor], opt: &AdamW) -> Result<u64, String> {
        let all = self.fingerprints(params, opt)?;
        let bad: Vec<String> = all
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, f)| **f != all[0])
            .map(|(r, _)| format!("{r} ({})", self.workers[r - 1].device))
            .collect();
        if bad.is_empty() {
            Ok(all[0])
        } else {
            Err(format!(
                "replica(s) {} are not bit-identical to replica 0 ({}): weights or optimizer \
                 state diverged",
                bad.join(", "),
                self.replica.device()
            ))
        }
    }

    /// `(free, total)` device memory per replica, in rank order (`None` on the CPU).
    ///
    /// # Errors
    /// If a worker has failed.
    pub fn memory(&self) -> Result<Vec<Option<(usize, usize)>>, String> {
        for w in &self.workers {
            w.tx.send(Cmd::Memory)
                .map_err(|_| format!("replica {} is not running", w.rank))?;
        }
        let mut all = vec![memory_of(self.replica.device())];
        for w in &self.workers {
            match w.recv()? {
                Reply::Memory(m) => all.push(m),
                _ => return Err(format!("replica {}: unexpected reply", w.rank)),
            }
        }
        Ok(all)
    }
}

impl Drop for Replicas {
    fn drop(&mut self) {
        for w in &self.workers {
            let _ = w.tx.send(Cmd::Stop);
        }
        // wake any worker still waiting at a barrier (only after a failed step)
        self.group.abort("replica 0 stopped");
        for w in &mut self.workers {
            if let Some(h) = w.handle.take() {
                let _ = h.join();
            }
        }
    }
}

fn memory_of(device: Device) -> Option<(usize, usize)> {
    match device {
        Device::Cuda(i) => ferrite_core::cuda_memory_info(i).ok(),
        Device::Cpu => None,
    }
}

/// The same clipping decision: the same norm (bit for bit), or both skipped for the same
/// parameters.
fn same_outcome(a: &Result<f32, NonFiniteGrad>, b: &Result<f32, NonFiniteGrad>) -> bool {
    match (a, b) {
        (Ok(x), Ok(y)) => x.to_bits() == y.to_bits(),
        (Err(x), Err(y)) => x.params == y.params,
        _ => false,
    }
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "(no message)".into()
    }
}

/// A worker thread: build the replica, then serve commands until `Stop` (or rank 0 is gone).
/// A panic (a CUDA failure inside an op panics) aborts the group and is reported to rank 0.
fn worker(
    group: Group,
    rank: usize,
    device: Device,
    spec: ReplicaSpec,
    rx: Receiver<Cmd>,
    tx: Sender<Result<Reply, String>>,
) {
    let run = AssertUnwindSafe(|| serve(&group, rank, device, &spec, &rx, &tx));
    if let Err(p) = catch_unwind(run) {
        let msg = format!("replica {rank} ({device}) panicked: {}", panic_text(&*p));
        group.abort(&msg);
        let _ = tx.send(Err(msg));
    }
}

fn serve(
    group: &Group,
    rank: usize,
    device: Device,
    spec: &ReplicaSpec,
    rx: &Receiver<Cmd>,
    tx: &Sender<Result<Reply, String>>,
) {
    // the matmul precision is per thread
    set_matmul_precision(spec.precision);
    let built = (|| -> Result<_, String> {
        let replica = group.join(rank).map_err(|e| e.to_string())?;
        let model = Gpt::new(spec.model, spec.seed);
        place(&model, device)?;
        let params: Vec<Tensor> = model.parameters().into_iter().map(|(_, p)| p).collect();
        let mut opt = AdamW::new(&params, spec.weight_decay);
        if let Some(path) = &spec.resume {
            checkpoint::load(path, &model, &mut opt)
                .map_err(|e| format!("replica {rank} ({device}) loading {path}: {e}"))?;
        }
        Ok((replica, model, params, opt))
    })();
    let (mut replica, model, params, mut opt) = match built {
        Ok(b) => b,
        Err(e) => {
            let e = format!("replica {rank} ({device}): {e}");
            group.abort(&e);
            let _ = tx.send(Err(e));
            return;
        }
    };
    if tx.send(Ok(Reply::Ready)).is_err() {
        return;
    }
    while let Ok(cmd) = rx.recv() {
        let reply = match cmd {
            Cmd::Stop => break,
            Cmd::Step(args, micro, total) => replica_step(
                &model,
                &params,
                &mut opt,
                &mut replica,
                &micro,
                total,
                &args,
                false,
            )
            .map(|o| Reply::Step {
                loss_sum: o.loss_sum,
                clip: o.clip,
            })
            .map_err(|e| format!("replica {rank} ({device}): {e}")),
            Cmd::Fingerprint => Ok(Reply::Fingerprint(fingerprint(&params, &opt))),
            Cmd::Memory => Ok(Reply::Memory(memory_of(device))),
        };
        if tx.send(reply).is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Hash, fingerprint, same_outcome};
    use ferrite_core::Tensor;
    use ferrite_nn::{AdamW, NonFiniteGrad};

    #[test]
    fn fingerprint_sees_every_bit() {
        let p = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]).requires_grad();
        let mut opt = AdamW::new(std::slice::from_ref(&p), 0.0);
        let f0 = fingerprint(std::slice::from_ref(&p), &opt);
        assert_eq!(f0, fingerprint(std::slice::from_ref(&p), &opt));
        p.update_data(|w| w[2] = f32::from_bits(3.0f32.to_bits() ^ 1));
        let f1 = fingerprint(std::slice::from_ref(&p), &opt);
        assert_ne!(f0, f1, "one flipped bit of a weight");
        p.set_grad(vec![0.5, 0.5, 0.5]);
        opt.step(std::slice::from_ref(&p), 0.0); // lr 0: the weights stay, the moments change
        assert_ne!(f1, fingerprint(std::slice::from_ref(&p), &opt), "moments");
        let (mut a, mut b) = (Hash::new(), Hash::new());
        a.floats(&[1.0]);
        b.floats(&[1.0, 0.0]);
        assert_ne!(a.0, b.0, "lengths are hashed");
    }

    #[test]
    fn clipping_outcomes_compare_bitwise() {
        let skip = |p: Vec<usize>| {
            Err(NonFiniteGrad {
                norm: f32::NAN,
                params: p,
            })
        };
        assert!(same_outcome(&Ok(1.5), &Ok(1.5)));
        assert!(!same_outcome(
            &Ok(1.5),
            &Ok(f32::from_bits(1.5f32.to_bits() + 1))
        ));
        assert!(same_outcome(&skip(vec![0]), &skip(vec![0])));
        assert!(!same_outcome(&skip(vec![0]), &skip(vec![1])));
        assert!(!same_outcome(&Ok(1.0), &skip(vec![0])));
    }
}
