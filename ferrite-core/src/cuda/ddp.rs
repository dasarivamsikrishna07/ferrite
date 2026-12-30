//! The CUDA side of the data-parallel all-reduce ([`crate::ddp`]): one replica's flat gradient
//! buffer (one chunk per replica), the other replicas' chunks as [`PeerView`]s, and the
//! reduce-scatter / all-gather copies between GPUs.
//!
//! Every function here runs on the replica's own thread and queues work on its own stream; the
//! callers in `crate::ddp` put a barrier between the phases, after each phase's stream
//! synchronisation, which is what makes reading another replica's chunk sound: its owner has
//! finished writing it, and does not touch it again until every replica has passed the next
//! barrier.

use std::rc::Rc;

use ferrite_cuda::{Context, PeerView};

use super::{CudaBuf, Runtime, device_error, runtime};
use crate::ddp::{Layout, Transport};
use crate::device::Storage;
use crate::error::DeviceError;
use crate::tensor::Tensor;

/// One replica's all-reduce buffers and its view of the others'.
pub(crate) struct CudaState {
    rt: Rc<Runtime>,
    rank: usize,
    layout: Layout,
    /// Chunk boundaries in the flat buffer: chunk `c` is `bounds[c] .. bounds[c + 1]`.
    bounds: Vec<usize>,
    /// This replica's flat buffer, one allocation per chunk.
    chunks: Vec<CudaBuf>,
    /// The running sum of this replica's chunk (ranks > 0 start it from rank 0's chunk).
    acc: CudaBuf,
    /// Another replica's chunk, copied in to be added (three replicas or more).
    incoming: Option<CudaBuf>,
    /// Per rank: its device's primary context (retained by this thread) and its chunks; `None`
    /// for this rank.
    peers: Vec<Option<Peer>>,
    transport: Transport,
}

/// Another replica, seen from this one: its device's primary context (retained by this thread)
/// and its chunks.
type Peer = (Rc<Context>, Vec<PeerView<f32>>);

/// `total` split into `n` chunks whose sizes differ by at most one.
fn chunk_bounds(total: usize, n: usize) -> Vec<usize> {
    let (q, r) = (total / n, total % n);
    (0..=n).map(|c| c * q + c.min(r)).collect()
}

fn cuda(e: ferrite_cuda::CudaError) -> DeviceError {
    device_error(e)
}

fn internal(what: &str) -> DeviceError {
    DeviceError::DataParallel {
        message: format!("internal: {what}"),
    }
}

impl CudaState {
    /// Allocate rank `rank`'s buffers for `layout` on CUDA device `ordinal`, in a group of `n`.
    pub(crate) fn new(
        ordinal: usize,
        rank: usize,
        n: usize,
        layout: Layout,
    ) -> Result<CudaState, DeviceError> {
        let rt = runtime(ordinal).map_err(cuda)?;
        let bounds = chunk_bounds(layout.total, n);
        let chunks = (0..n)
            .map(|c| rt.alloc(bounds[c + 1] - bounds[c]))
            .collect::<Result<Vec<_>, _>>()
            .map_err(cuda)?;
        let own = bounds[rank + 1] - bounds[rank];
        let acc = rt.alloc(own).map_err(cuda)?;
        let incoming = if n > 2 {
            Some(rt.alloc(own).map_err(cuda)?)
        } else {
            None
        };
        Ok(CudaState {
            rt,
            rank,
            layout,
            bounds,
            chunks,
            acc,
            incoming,
            peers: Vec::new(),
            transport: Transport::Staged,
        })
    }

    pub(crate) fn layout(&self) -> &Layout {
        &self.layout
    }

    pub(crate) fn transport(&self) -> Transport {
        self.transport
    }

    /// This replica's chunks, to publish to the others.
    pub(crate) fn views(&self) -> Vec<PeerView<f32>> {
        self.chunks.iter().map(|c| c.buf().peer_view()).collect()
    }

    /// Take every replica's chunk views (rank order), retain the other devices' contexts and
    /// enable peer access to them where the hardware allows (unless `FERRITE_DDP_P2P=0`).
    pub(crate) fn connect(
        mut self,
        views: Vec<Vec<PeerView<f32>>>,
    ) -> Result<CudaState, DeviceError> {
        let n = self.chunks.len();
        if views.len() != n || views.iter().any(|v| v.len() != n) {
            return Err(internal("chunk views of the wrong shape"));
        }
        let want_p2p = !matches!(std::env::var("FERRITE_DDP_P2P").as_deref(), Ok("0"));
        let mut all_p2p = n > 1;
        let own_ctx = Rc::clone(&self.rt.ctx);
        self.peers = Vec::with_capacity(n);
        for (q, v) in views.into_iter().enumerate() {
            if q == self.rank {
                self.peers.push(None);
                continue;
            }
            let ordinal = v.first().map_or(0, PeerView::ordinal);
            if v.iter().any(|c| c.ordinal() != ordinal) {
                return Err(internal("a replica's chunks are on different devices"));
            }
            let ctx = Context::new(ordinal).map_err(cuda)?;
            let p2p = want_p2p
                && own_ctx.can_access_peer(&ctx).map_err(cuda)?
                && own_ctx.enable_peer_access(&ctx).is_ok();
            all_p2p &= p2p;
            self.peers.push(Some((ctx, v)));
        }
        // the contexts' constructors made themselves current; later calls bind their own
        own_ctx.bind().map_err(cuda)?;
        self.transport = if all_p2p {
            Transport::PeerToPeer
        } else {
            Transport::Staged
        };
        Ok(self)
    }

    /// Copy every tracked parameter's gradient into the flat buffer (zeros where there is
    /// none), wait for it, and return which parameters had one.
    pub(crate) fn pack(&mut self, params: &[Tensor]) -> Result<Vec<bool>, DeviceError> {
        let s = &self.rt.stream;
        let mut mask = Vec::with_capacity(self.layout.entries.len());
        for &(i, off, n) in &self.layout.entries {
            let grad = params[i].0.grad.borrow();
            let g = match grad.as_ref() {
                None => None,
                Some(Storage::Cuda(b)) => Some(b),
                Some(Storage::Cpu(_)) => return Err(internal("a CPU gradient on a GPU replica")),
            };
            mask.push(g.is_some());
            for (c, lo, hi) in pieces(&self.bounds, off, off + n) {
                let dst = lo - self.bounds[c];
                let chunk = self.chunks[c].buf_mut();
                let r = match g {
                    Some(b) => chunk.copy_range_from_device(dst, b.buf(), lo - off, hi - lo, s),
                    None => chunk.fill_zero_range(dst, hi - lo, s),
                };
                r.map_err(cuda)?;
            }
        }
        self.sync()?;
        Ok(mask)
    }

    /// Sum chunk `rank` over all replicas, in rank order, into this replica's chunk `rank`,
    /// and wait for it. The other replicas' buffers must be packed (a barrier after their
    /// [`CudaState::pack`]).
    pub(crate) fn reduce_scatter(&mut self) -> Result<(), DeviceError> {
        let n = self.chunks.len();
        let r = self.rank;
        // the scratch buffers hold all of chunk r, copied from offset 0 of each replica's
        let (lo, len) = (0, self.bounds[r + 1] - self.bounds[r]);
        let rt = Rc::clone(&self.rt);
        let s = &rt.stream;
        if r == 0 {
            // chunk 0 already holds g0: add g1, g2, ... in order
            for q in 1..n {
                self.copy_in(q, ScratchSlot::Acc, lo, len)?;
                let (chunk, acc) = (&mut self.chunks[0], &self.acc);
                rt.kernels
                    .add_inplace(s, chunk.buf_mut(), acc.buf())
                    .map_err(cuda)?;
            }
        } else {
            // acc = g0, then + g1, + g2, ... (this replica's own chunk at its turn)
            self.copy_in(0, ScratchSlot::Acc, lo, len)?;
            for q in 1..n {
                if q == r {
                    let (acc, own) = (&mut self.acc, &self.chunks[r]);
                    rt.kernels
                        .add_inplace(s, acc.buf_mut(), own.buf())
                        .map_err(cuda)?;
                } else {
                    self.copy_in(q, ScratchSlot::Incoming, lo, len)?;
                    let Some(inc) = self.incoming.as_ref() else {
                        return Err(internal("no incoming buffer with more than two replicas"));
                    };
                    rt.kernels
                        .add_inplace(s, self.acc.buf_mut(), inc.buf())
                        .map_err(cuda)?;
                }
            }
            let (chunk, acc) = (&mut self.chunks[r], &self.acc);
            chunk
                .buf_mut()
                .copy_range_from_device(0, acc.buf(), 0, len, s)
                .map_err(cuda)?;
        }
        self.sync()
    }

    /// Copy every other replica's summed chunk into this replica's buffer, and wait for it.
    /// Every replica must have finished [`CudaState::reduce_scatter`] (a barrier).
    pub(crate) fn all_gather(&mut self) -> Result<(), DeviceError> {
        for q in 0..self.chunks.len() {
            if q == self.rank {
                continue;
            }
            let len = self.bounds[q + 1] - self.bounds[q];
            let Some((ctx, views)) = self.peers[q].as_ref() else {
                return Err(internal("no peer views"));
            };
            // SAFETY: rank q finished writing its chunk q before the barrier this call follows,
            // and does not write it again until every replica has passed the barrier after this
            // call, which waits for this stream (the sync below).
            let r = unsafe {
                self.chunks[q]
                    .buf_mut()
                    .copy_from_peer(0, &views[q], 0, len, ctx, &self.rt.stream)
            };
            r.map_err(cuda)?;
        }
        self.sync()
    }

    /// Copy the summed flat buffer back into the gradients of the parameters `mask` marks (one
    /// is allocated for a parameter that had none). Queued, not waited for.
    pub(crate) fn unpack(&mut self, params: &[Tensor], mask: &[bool]) -> Result<(), DeviceError> {
        let rt = Rc::clone(&self.rt);
        for (k, &(i, off, n)) in self.layout.entries.iter().enumerate() {
            if !mask.get(k).copied().unwrap_or(false) {
                continue;
            }
            let mut slot = params[i].0.grad.borrow_mut();
            if slot.is_none() {
                *slot = Some(Storage::Cuda(rt.alloc(n).map_err(cuda)?));
            }
            let Some(Storage::Cuda(g)) = slot.as_mut() else {
                return Err(internal("a CPU gradient on a GPU replica"));
            };
            for (c, lo, hi) in pieces(&self.bounds, off, off + n) {
                g.buf_mut()
                    .copy_range_from_device(
                        lo - off,
                        self.chunks[c].buf(),
                        lo - self.bounds[c],
                        hi - lo,
                        &rt.stream,
                    )
                    .map_err(cuda)?;
            }
        }
        Ok(())
    }

    /// Copy elements `lo .. lo + len` of rank `q`'s chunk `self.rank` into a scratch buffer.
    fn copy_in(
        &mut self,
        q: usize,
        slot: ScratchSlot,
        lo: usize,
        len: usize,
    ) -> Result<(), DeviceError> {
        let Some((ctx, views)) = self.peers[q].as_ref() else {
            return Err(internal("no peer views"));
        };
        let dst = match slot {
            ScratchSlot::Acc => &mut self.acc,
            ScratchSlot::Incoming => self
                .incoming
                .as_mut()
                .ok_or_else(|| internal("no incoming buffer"))?,
        };
        // SAFETY: rank q packed (and synchronised) its buffer before the barrier this call
        // follows, and does not write chunk `self.rank` of it again until every replica has
        // passed the barrier after the reduce-scatter, which waits for this stream.
        let r = unsafe {
            dst.buf_mut()
                .copy_from_peer(0, &views[self.rank], lo, len, ctx, &self.rt.stream)
        };
        r.map_err(cuda)
    }

    fn sync(&self) -> Result<(), DeviceError> {
        self.rt.stream.synchronize().map_err(cuda)?;
        self.rt.synchronized();
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum ScratchSlot {
    Acc,
    Incoming,
}

/// The parts of the flat range `lo .. hi` that fall in each chunk: `(chunk, start, end)` in flat
/// coordinates, non-empty, in order.
fn pieces(bounds: &[usize], lo: usize, hi: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    bounds.windows(2).enumerate().filter_map(move |(c, w)| {
        let (a, b) = (lo.max(w[0]), hi.min(w[1]));
        (a < b).then_some((c, a, b))
    })
}

#[cfg(test)]
mod tests {
    use super::{chunk_bounds, pieces};

    #[test]
    fn chunks_cover_the_buffer_evenly() {
        assert_eq!(chunk_bounds(10, 2), vec![0, 5, 10]);
        assert_eq!(chunk_bounds(11, 2), vec![0, 6, 11]);
        assert_eq!(chunk_bounds(10, 3), vec![0, 4, 7, 10]);
        assert_eq!(chunk_bounds(1, 3), vec![0, 1, 1, 1]);
        assert_eq!(chunk_bounds(0, 2), vec![0, 0, 0]);
        let b = chunk_bounds(11, 2);
        assert_eq!(pieces(&b, 0, 4).collect::<Vec<_>>(), vec![(0, 0, 4)]);
        assert_eq!(
            pieces(&b, 4, 9).collect::<Vec<_>>(),
            vec![(0, 4, 6), (1, 6, 9)]
        );
        assert_eq!(pieces(&b, 6, 11).collect::<Vec<_>>(), vec![(1, 6, 11)]);
        assert_eq!(pieces(&b, 3, 3).count(), 0);
    }
}
