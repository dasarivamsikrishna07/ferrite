//! Synchronous data parallelism: one replica of a model per device, each driven by its own
//! thread, whose gradients are summed across the replicas (an all-reduce) before the optimizer
//! step, so that every replica takes the same step from the same gradient.
//!
//! # Why one thread per device
//!
//! [`Tensor`] is `Rc`-based and its CUDA runtime is per thread, so a replica (its parameters,
//! gradients and optimizer state) belongs to the thread that built it. A [`Group`] is the only
//! shared object: it is `Send + Sync`, each thread [`Group::join`]s it with its rank and gets a
//! [`Replica`] (not `Send`). Driving all devices from one thread would serialise the host-side
//! work of every replica's forward and backward pass (graph building, launches, the host-side
//! grouping of the embedding backward) and stall on the driver's launch queue once one device
//! falls behind; with a thread each, the replicas' host work runs in parallel.
//!
//! # The all-reduce
//!
//! [`Replica::all_reduce_grads`] replaces each tracked parameter's gradient by the sum of that
//! gradient over all replicas. Every replica must call it with the same parameter list (same
//! order and sizes; checked). A parameter without a gradient counts as zeros; a parameter that
//! has no gradient on *any* replica is left without one, as a single-device step would leave it.
//!
//! - **Sum order.** Element `i` of the result is `((g₀[i] + g₁[i]) + g₂[i]) + …` in rank
//!   order, in f32, on every replica (one replica computes each element and the others copy
//!   it), so the replicas end bit-identical. With two replicas this is `g₀ + g₁`, which is
//!   exactly what accumulating replica 1's micro-batch into replica 0's gradient computes, so
//!   two replicas with one micro-batch each produce the gradient of one device with gradient
//!   accumulation over the same two micro-batches, up to the order in which a parameter used
//!   twice in the graph (a tied embedding) accumulates its two contributions.
//! - **CUDA** (`cuda` feature, every replica on its own GPU): each replica packs its gradients
//!   into a flat buffer split into one chunk per replica. Reduce-scatter: replica `r` copies
//!   chunk `r` of every other replica's buffer to its own GPU and sums them (Ferrite's
//!   `add_inplace` kernel). All-gather: replica `r` copies every other replica's summed chunk.
//!   Copies between GPUs use `cuMemcpyPeerAsync`: direct when the GPUs support peer access (it
//!   is enabled at the first call unless `FERRITE_DDP_P2P=0`), staged through host memory by
//!   the driver otherwise ([`Transport`]). Barriers between the phases order the replicas'
//!   streams. Per call and replica: two copies of half the parameters' gradient bytes in, and
//!   one stream synchronisation per phase.
//! - **CPU** (every replica on [`Device::Cpu`]): the replicas exchange host copies and each sums
//!   all of them in rank order. This exists so the multi-replica code paths (the trainer's
//!   included) can be tested without GPUs; the replicas share the same cores, so it is not a
//!   speed-up.
//!
//! # Failure
//!
//! A replica whose collective call fails [`Group::abort`]s the group (as does a replica thread
//! that panics while holding its [`Replica`]); every other replica's pending and later
//! collective calls then return [`DeviceError::DataParallel`] instead of waiting for it forever.
//!
//! Default builds have no `cuda` feature: [`Group::new`] then refuses CUDA devices with
//! [`DeviceError::NotCompiled`], and CPU groups work as above.

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

use crate::device::{Device, Storage};
use crate::error::DeviceError;
use crate::tensor::Tensor;

/// How gradients travel between replicas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    /// CPU replicas: host copies.
    Host,
    /// GPUs with peer access enabled: direct device-to-device copies.
    PeerToPeer,
    /// GPUs without peer access: `cuMemcpyPeerAsync` staged through host memory by the driver
    /// (between two replicas sharing one GPU it is a plain device copy).
    Staged,
}

impl std::fmt::Display for Transport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Transport::Host => "host",
            Transport::PeerToPeer => "p2p",
            Transport::Staged => "staged",
        })
    }
}

/// What one [`Replica::all_reduce_grads`] call did on this replica, wall-clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyncStats {
    /// Gradient values summed (the tracked parameters' total element count).
    pub elements: usize,
    /// Packing this replica's gradients (until its GPU finished it).
    pub pack_s: f64,
    /// Waiting for the other replicas to arrive with theirs (their backward was slower).
    pub wait_s: f64,
    /// The exchange itself: reduce-scatter and all-gather, including their barriers (CPU: the
    /// sum).
    pub exchange_s: f64,
    /// The whole call.
    pub total_s: f64,
    /// How the gradients travelled.
    pub transport: Transport,
}

/// A data-parallel group: the devices of its replicas, in rank order. Cheap to clone and
/// `Send + Sync`; give a clone to each replica's thread, which then calls [`Group::join`].
#[derive(Clone)]
pub struct Group {
    shared: Arc<Shared>,
}

struct Shared {
    devices: Vec<Device>,
    state: Mutex<State>,
    cv: Condvar,
}

struct State {
    arrived: usize,
    generation: u64,
    aborted: Option<String>,
    joined: Vec<bool>,
    posts: Vec<Post>,
}

/// One replica's contribution to an exchange.
#[derive(Clone, Default)]
pub(crate) struct Post {
    pub(crate) word: u64,
    pub(crate) mask: Vec<bool>,
    pub(crate) host: Option<Arc<Vec<f32>>>,
    #[cfg(feature = "cuda")]
    pub(crate) chunks: Vec<ferrite_cuda::PeerView<f32>>,
}

fn group_error(message: impl Into<String>) -> DeviceError {
    DeviceError::DataParallel {
        message: message.into(),
    }
}

impl Group {
    /// A group with one replica per entry of `devices` (rank = position).
    ///
    /// A device may repeat: its replicas then share it (and its cores or GPU), which is no
    /// speed-up but lets tests run more replicas than there are GPUs, or several on the CPU.
    /// Callers that want one replica per GPU check that themselves (`ferrite-train` does).
    ///
    /// # Errors
    /// [`DeviceError::DataParallel`] for an empty list or a list mixing the CPU and GPUs;
    /// [`DeviceError::NotCompiled`] for a GPU in a build without the `cuda` feature.
    pub fn new(devices: &[Device]) -> Result<Group, DeviceError> {
        if devices.is_empty() {
            return Err(group_error("no devices"));
        }
        let cuda = devices.iter().filter(|d| d.is_cuda()).count();
        if cuda != 0 && cuda != devices.len() {
            return Err(group_error(format!(
                "devices {}: replicas must be all on the CPU or all on GPUs",
                list(devices)
            )));
        }
        #[cfg(not(feature = "cuda"))]
        if let Some(&device) = devices.iter().find(|d| d.is_cuda()) {
            return Err(DeviceError::NotCompiled { device });
        }
        let n = devices.len();
        Ok(Group {
            shared: Arc::new(Shared {
                devices: devices.to_vec(),
                state: Mutex::new(State {
                    arrived: 0,
                    generation: 0,
                    aborted: None,
                    joined: vec![false; n],
                    posts: vec![Post::default(); n],
                }),
                cv: Condvar::new(),
            }),
        })
    }

    /// Number of replicas.
    pub fn size(&self) -> usize {
        self.shared.devices.len()
    }

    /// The replicas' devices, in rank order.
    pub fn devices(&self) -> &[Device] {
        &self.shared.devices
    }

    /// Take part in the group as replica `rank`, on this thread. Each rank joins once.
    ///
    /// # Errors
    /// [`DeviceError::DataParallel`] if `rank` is out of range or already joined.
    pub fn join(&self, rank: usize) -> Result<Replica, DeviceError> {
        let n = self.size();
        if rank >= n {
            return Err(group_error(format!("rank {rank} in a group of {n}")));
        }
        let mut s = self.lock();
        if s.joined[rank] {
            return Err(group_error(format!("rank {rank} joined twice")));
        }
        s.joined[rank] = true;
        drop(s);
        Ok(Replica {
            group: self.clone(),
            rank,
            #[cfg(feature = "cuda")]
            cuda: None,
        })
    }

    /// Stop the group: every replica's pending and later collective calls fail with `why`
    /// (only the first reason is kept). Used when a replica fails, so that the others do not
    /// wait for it.
    pub fn abort(&self, why: &str) {
        let mut s = self.lock();
        if s.aborted.is_none() {
            s.aborted = Some(why.to_string());
        }
        drop(s);
        self.shared.cv.notify_all();
    }

    /// The reason the group was aborted, if it was.
    pub fn aborted(&self) -> Option<String> {
        self.lock().aborted.clone()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // a replica that panicked while holding the lock left the state consistent (every
        // update is a single assignment), so a poisoned lock is still usable
        self.shared
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn barrier(&self, rank: usize) -> Result<(), DeviceError> {
        let n = self.size();
        let mut s = self.lock();
        if let Some(why) = &s.aborted {
            return Err(group_error(format!(
                "rank {rank}: the group was aborted: {why}"
            )));
        }
        let generation = s.generation;
        s.arrived += 1;
        if s.arrived == n {
            s.arrived = 0;
            s.generation += 1;
            drop(s);
            self.shared.cv.notify_all();
            return Ok(());
        }
        while s.generation == generation && s.aborted.is_none() {
            s = self
                .shared
                .cv
                .wait(s)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if s.generation != generation {
            return Ok(());
        }
        let why = s.aborted.clone().unwrap_or_default();
        Err(group_error(format!(
            "rank {rank}: the group was aborted: {why}"
        )))
    }

    /// Publish `post` as `rank`'s, wait for every replica's, return all of them in rank order.
    pub(crate) fn exchange(&self, rank: usize, post: Post) -> Result<Vec<Post>, DeviceError> {
        self.lock().posts[rank] = post;
        self.barrier(rank)?;
        let all = self.lock().posts.clone();
        // nobody may overwrite a post before every replica has read it
        self.barrier(rank)?;
        Ok(all)
    }
}

fn list(devices: &[Device]) -> String {
    devices
        .iter()
        .map(Device::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// One replica's handle on its [`Group`], owned by the thread that drives the replica.
pub struct Replica {
    group: Group,
    rank: usize,
    #[cfg(feature = "cuda")]
    cuda: Option<crate::cuda::ddp::CudaState>,
}

/// Where each tracked parameter's gradient goes in the flat buffer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Layout {
    /// (index into the parameter list, offset, element count), tracked parameters only.
    pub(crate) entries: Vec<(usize, usize, usize)>,
    pub(crate) total: usize,
    /// A fingerprint of the sizes, compared across replicas.
    pub(crate) hash: u64,
}

impl Layout {
    fn of(params: &[Tensor]) -> Layout {
        let mut entries = Vec::new();
        let mut total = 0usize;
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for (i, p) in params.iter().enumerate() {
            if !p.is_tracked() {
                continue;
            }
            let n = p.numel();
            entries.push((i, total, n));
            total += n;
            for w in [i as u64, n as u64] {
                hash = (hash ^ w).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        Layout {
            entries,
            total,
            hash,
        }
    }
}

impl Replica {
    /// This replica's rank (its position in the group's device list).
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The device this replica's parameters must be on.
    pub fn device(&self) -> Device {
        self.group.shared.devices[self.rank]
    }

    /// The group.
    pub fn group(&self) -> &Group {
        &self.group
    }

    /// Wait until every replica has called `barrier`.
    ///
    /// # Errors
    /// [`DeviceError::DataParallel`] if the group was aborted.
    pub fn barrier(&self) -> Result<(), DeviceError> {
        self.group.barrier(self.rank)
    }

    /// Every replica's `x`, in rank order (for consistency checks: loss bits, weight hashes).
    ///
    /// # Errors
    /// [`DeviceError::DataParallel`] if the group was aborted.
    pub fn all_gather_u64(&self, x: u64) -> Result<Vec<u64>, DeviceError> {
        let posts = self.collective(|g| {
            g.exchange(
                self.rank,
                Post {
                    word: x,
                    ..Post::default()
                },
            )
        })?;
        Ok(posts.iter().map(|p| p.word).collect())
    }

    /// Replace the gradient of every tracked parameter in `params` by its sum over all
    /// replicas (see the [module docs](crate::ddp) for the order of the sum, and for parameters
    /// without a gradient). Every replica must call this with the same parameter list, on
    /// its own device.
    ///
    /// # Errors
    /// [`DeviceError::DataParallel`] if a parameter is not on this replica's device, the
    /// replicas' parameter lists differ, or the group was aborted; [`DeviceError::Cuda`] for
    /// a CUDA failure. Either way the group is aborted, so the other replicas fail too instead
    /// of waiting, and the gradients are unspecified.
    pub fn all_reduce_grads(&mut self, params: &[Tensor]) -> Result<SyncStats, DeviceError> {
        let r = self.all_reduce_inner(params);
        if let Err(e) = &r {
            self.group.abort(&e.to_string());
        }
        r
    }

    /// Run a collective call, aborting the group if it fails.
    fn collective<T>(
        &self,
        f: impl FnOnce(&Group) -> Result<T, DeviceError>,
    ) -> Result<T, DeviceError> {
        let r = f(&self.group);
        if let Err(e) = &r {
            self.group.abort(&e.to_string());
        }
        r
    }

    fn all_reduce_inner(&mut self, params: &[Tensor]) -> Result<SyncStats, DeviceError> {
        let device = self.device();
        for (i, p) in params.iter().enumerate() {
            if p.is_tracked() && p.device() != device {
                return Err(group_error(format!(
                    "rank {}: parameter {i} is on {}, the replica on {device}",
                    self.rank,
                    p.device()
                )));
            }
        }
        let layout = Layout::of(params);
        match device {
            Device::Cpu => self.all_reduce_host(params, &layout),
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => self.all_reduce_cuda(params, layout),
            #[cfg(not(feature = "cuda"))]
            Device::Cuda(_) => Err(DeviceError::NotCompiled { device }),
        }
    }

    /// CPU replicas: exchange host copies, every replica sums all of them in rank order.
    fn all_reduce_host(
        &mut self,
        params: &[Tensor],
        layout: &Layout,
    ) -> Result<SyncStats, DeviceError> {
        let t0 = Instant::now();
        let mut flat = vec![0.0f32; layout.total];
        let mut mask = vec![false; layout.entries.len()];
        for (k, &(i, off, n)) in layout.entries.iter().enumerate() {
            if let Some(g) = params[i].0.grad.borrow().as_ref() {
                flat[off..off + n].copy_from_slice(g.host());
                mask[k] = true;
            }
        }
        let pack_s = t0.elapsed().as_secs_f64();
        let posts = self.group.exchange(
            self.rank,
            Post {
                word: layout.hash,
                mask,
                host: Some(Arc::new(flat)),
                #[cfg(feature = "cuda")]
                chunks: Vec::new(),
            },
        )?;
        let t1 = Instant::now();
        let mask = agree(self.rank, layout.hash, &posts)?;
        let mut sum: Vec<f32> = posts[0]
            .host
            .as_deref()
            .cloned()
            .ok_or_else(|| group_error("rank 0 posted no gradients"))?;
        for (q, post) in posts.iter().enumerate().skip(1) {
            let g = post
                .host
                .as_deref()
                .ok_or_else(|| group_error(format!("rank {q} posted no gradients")))?;
            for (a, b) in sum.iter_mut().zip(g) {
                *a += b;
            }
        }
        for (k, &(i, off, n)) in layout.entries.iter().enumerate() {
            if mask[k] {
                *params[i].0.grad.borrow_mut() = Some(Storage::Cpu(sum[off..off + n].to_vec()));
            }
        }
        let exchange_s = t1.elapsed().as_secs_f64();
        Ok(SyncStats {
            elements: layout.total,
            pack_s,
            wait_s: (t1 - t0).as_secs_f64() - pack_s,
            exchange_s,
            total_s: t0.elapsed().as_secs_f64(),
            transport: Transport::Host,
        })
    }

    #[cfg(feature = "cuda")]
    fn all_reduce_cuda(
        &mut self,
        params: &[Tensor],
        layout: Layout,
    ) -> Result<SyncStats, DeviceError> {
        use crate::cuda::ddp::CudaState;
        let t0 = Instant::now();
        let Device::Cuda(ordinal) = self.device() else {
            return Err(group_error("internal: CUDA all-reduce on a CPU replica"));
        };
        let n = self.group.size();
        // (re)allocate the flat buffers and learn the other replicas' at the first call, or
        // when the parameter list changed (every replica sees the same change)
        if self.cuda.as_ref().is_none_or(|c| c.layout() != &layout) {
            self.cuda = None;
            let state = CudaState::new(ordinal, self.rank, n, layout.clone())?;
            let posts = self.group.exchange(
                self.rank,
                Post {
                    word: layout.hash,
                    chunks: state.views(),
                    ..Post::default()
                },
            )?;
            agree(self.rank, layout.hash, &posts)?;
            let views: Vec<_> = posts.into_iter().map(|p| p.chunks).collect();
            self.cuda = Some(state.connect(views)?);
        }
        let Some(state) = self.cuda.as_mut() else {
            return Err(group_error("internal: no CUDA all-reduce state"));
        };
        let mask = state.pack(params)?;
        let pack_s = t0.elapsed().as_secs_f64();
        let posts = self.group.exchange(
            self.rank,
            Post {
                word: layout.hash,
                mask,
                ..Post::default()
            },
        )?;
        let t1 = Instant::now();
        let mask = agree(self.rank, layout.hash, &posts)?;
        state.reduce_scatter()?;
        self.group.barrier(self.rank)?;
        state.all_gather()?;
        self.group.barrier(self.rank)?;
        let exchange_s = t1.elapsed().as_secs_f64();
        state.unpack(params, &mask)?;
        Ok(SyncStats {
            elements: layout.total,
            pack_s,
            wait_s: (t1 - t0).as_secs_f64() - pack_s,
            exchange_s,
            total_s: t0.elapsed().as_secs_f64(),
            transport: state.transport(),
        })
    }

    /// How this replica's gradients travel, once [`Replica::all_reduce_grads`] has run (CPU
    /// replicas: always [`Transport::Host`]).
    pub fn transport(&self) -> Option<Transport> {
        match self.device() {
            Device::Cpu => Some(Transport::Host),
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => self.cuda.as_ref().map(|c| c.transport()),
            #[cfg(not(feature = "cuda"))]
            Device::Cuda(_) => None,
        }
    }
}

impl Drop for Replica {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.group.abort(&format!("rank {} panicked", self.rank));
        }
    }
}

/// Check that every replica posted the same layout; the union of their gradient masks.
fn agree(rank: usize, hash: u64, posts: &[Post]) -> Result<Vec<bool>, DeviceError> {
    if let Some(q) = posts.iter().position(|p| p.word != hash) {
        return Err(group_error(format!(
            "rank {rank}: the replicas' parameter lists differ (rank {q} has other parameter \
             sizes): every replica must pass the same parameters in the same order"
        )));
    }
    let len = posts.iter().map(|p| p.mask.len()).max().unwrap_or(0);
    Ok((0..len)
        .map(|k| {
            posts
                .iter()
                .any(|p| p.mask.get(k).copied().unwrap_or(false))
        })
        .collect())
}
