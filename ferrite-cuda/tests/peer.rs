//! The device-memory primitives of the data-parallel all-reduce (ferrite-core's `ddp`): ranged
//! device copies and fills on one GPU, and copies between GPUs through a [`PeerView`], with and
//! without peer access, from a thread that does not own the source. Needs a CUDA GPU; the
//! two-GPU tests print `SKIP` and return on a machine with one.
#![cfg(feature = "cuda")]

mod common;

use std::sync::{Arc, Barrier, mpsc};

use common::randn;
use ferrite_cuda::{Context, DeviceBuffer, PeerView, Stream, device_count};

fn stream(ordinal: usize) -> Stream {
    let ctx =
        Context::new(ordinal).unwrap_or_else(|e| panic!("the cuda feature needs a CUDA GPU: {e}"));
    Stream::new(&ctx).unwrap()
}

fn two_gpus(test: &str) -> bool {
    let n = device_count().unwrap();
    if n < 2 {
        println!("SKIP {test}: needs 2 CUDA devices, found {n}");
    }
    n >= 2
}

#[test]
fn ranged_copies_and_fills_on_one_device() {
    let s = stream(0);
    let src: Vec<f32> = randn(1001, 0.0, 1.0, 7);
    let ds = DeviceBuffer::from_host(&s, &src).unwrap();
    let mut dst = DeviceBuffer::from_host(&s, &vec![5.0f32; 600]).unwrap();
    dst.copy_range_from_device(10, &ds, 400, 500, &s).unwrap();
    dst.fill_zero_range(550, 30, &s).unwrap();
    let got = dst.to_host(&s).unwrap();
    for (i, &g) in got.iter().enumerate() {
        let want = match i {
            550..580 => 0.0,
            10..510 => src[i - 10 + 400],
            _ => 5.0,
        };
        assert_eq!(g.to_bits(), want.to_bits(), "element {i}");
    }
    // zero-length ranges are no-ops, even at the end
    dst.copy_range_from_device(600, &ds, 1001, 0, &s).unwrap();
    dst.fill_zero_range(600, 0, &s).unwrap();
    // out of bounds on either side is an error, not a launch
    for e in [
        dst.copy_range_from_device(101, &ds, 0, 500, &s)
            .unwrap_err(),
        dst.copy_range_from_device(0, &ds, 502, 500, &s)
            .unwrap_err(),
        dst.fill_zero_range(599, 2, &s).unwrap_err(),
        dst.fill_zero_range(usize::MAX, 2, &s).unwrap_err(),
    ] {
        assert!(e.to_string().contains("outside a buffer"), "{e}");
    }
    assert_eq!(dst.to_host(&s).unwrap(), got);
    // the peer copy also works within one device (source context = own context)
    let view = ds.peer_view();
    assert_eq!((view.len(), view.ordinal()), (1001, 0));
    let mut d2 = DeviceBuffer::<f32>::zeros(&s, 1001).unwrap();
    // SAFETY: `ds` is alive, owned by this thread and not written until the stream syncs below.
    let r = unsafe { d2.copy_from_peer(0, &view, 0, 1001, s.context(), &s) };
    r.unwrap();
    assert_eq!(d2.to_host(&s).unwrap(), src);
}

/// Reports whether the two GPUs can access each other (`PEER` line, read by the Kaggle run),
/// then copies between them with peer access off and, where supported, on.
#[test]
fn copies_between_two_gpus_are_exact() {
    if !two_gpus("copies_between_two_gpus_are_exact") {
        return;
    }
    let (s0, s1) = (stream(0), stream(1));
    let (c0, c1) = (s0.context().clone(), s1.context().clone());
    let can01 = c0.can_access_peer(&c1).unwrap();
    let can10 = c1.can_access_peer(&c0).unwrap();
    assert!(
        !c0.can_access_peer(&c0).unwrap(),
        "a device is not its own peer"
    );
    println!(
        "PEER {} / {}: cuda:0 -> cuda:1 {can01}, cuda:1 -> cuda:0 {can10}",
        c0.name(),
        c1.name()
    );
    let n = 1 << 20;
    let a = randn(n + 3, 0.0, 1.0, 11);
    let da = DeviceBuffer::from_host(&s0, &a).unwrap();
    let check = |label: &str| {
        let mut db = DeviceBuffer::<f32>::zeros(&s1, n).unwrap();
        // SAFETY: `da` is alive, its upload finished (s0 is synchronised before the first call)
        // and nothing writes it.
        let r = unsafe { db.copy_from_peer(0, &da.peer_view(), 3, n, &c0, &s1) };
        r.unwrap();
        let got = db.to_host(&s1).unwrap();
        assert!(
            got.iter()
                .zip(&a[3..])
                .all(|(g, w)| g.to_bits() == w.to_bits()),
            "{label}: peer copy differs"
        );
    };
    s0.synchronize().unwrap();
    check("peer access off");
    if can10 {
        c1.enable_peer_access(&c0).unwrap();
        c1.enable_peer_access(&c0).unwrap(); // twice is fine
        check("peer access on");
    } else {
        assert!(c1.enable_peer_access(&c0).is_err());
    }
    // the source context must be the source's device
    let mut db = DeviceBuffer::<f32>::zeros(&s1, 4).unwrap();
    // SAFETY: rejected before any copy is queued.
    let e = unsafe { db.copy_from_peer(0, &da.peer_view(), 0, 4, &c1, &s1) }.unwrap_err();
    assert!(e.to_string().contains("context given is cuda:1"), "{e}");
}

/// The all-reduce's pattern: each thread owns one device's buffer, publishes a [`PeerView`],
/// and after a barrier copies from the other's. Both sides end with the other's values.
#[test]
fn threads_exchange_buffers_through_peer_views() {
    if !two_gpus("threads_exchange_buffers_through_peer_views") {
        return;
    }
    let n = 300_007;
    let barrier = Arc::new(Barrier::new(2));
    let (tx, rx) = mpsc::channel::<(usize, PeerView<f32>)>();
    let (tx0, rx0) = mpsc::channel::<PeerView<f32>>();
    let (tx1, rx1) = mpsc::channel::<PeerView<f32>>();
    let peers = [tx0, tx1];
    let routes = std::thread::spawn(move || {
        // forward each rank's view to the other rank
        for _ in 0..2 {
            let (rank, v) = rx.recv().unwrap();
            peers[1 - rank].send(v).unwrap();
        }
    });
    let run = |rank: usize, inbox: mpsc::Receiver<PeerView<f32>>, tx: mpsc::Sender<_>| {
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            let s = stream(rank);
            let own = randn(n, rank as f32, 1.0, 100 + rank as u64);
            let mine = DeviceBuffer::from_host(&s, &own).unwrap();
            s.synchronize().unwrap();
            tx.send((rank, mine.peer_view())).unwrap();
            let theirs = inbox.recv().unwrap();
            let peer_ctx = Context::new(1 - rank).unwrap();
            let mut got = DeviceBuffer::<f32>::zeros(&s, n).unwrap();
            barrier.wait(); // both buffers written
            // SAFETY: the owner keeps `mine` alive and unwritten until the second barrier.
            let r = unsafe { got.copy_from_peer(0, &theirs, 0, n, &peer_ctx, &s) };
            r.unwrap();
            s.synchronize().unwrap();
            barrier.wait(); // both copies done: the buffers may go
            drop(mine);
            (own, got.to_host(&s).unwrap())
        })
    };
    let h0 = run(0, rx0, tx.clone());
    let h1 = run(1, rx1, tx);
    let (own0, got0) = h0.join().unwrap();
    let (own1, got1) = h1.join().unwrap();
    routes.join().unwrap();
    assert_eq!(got0, own1);
    assert_eq!(got1, own0);
}
