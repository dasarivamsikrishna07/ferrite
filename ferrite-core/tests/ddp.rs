//! Data-parallel groups (`ferrite_core::ddp`): the all-reduce sums every replica's gradients in
//! rank order, bit for bit, on every replica; parameters without a gradient; invalid groups and
//! mismatched replicas are errors; a failed or panicking replica stops the others instead of
//! leaving them waiting. CPU replicas run in every build; with the `cuda` feature the same
//! checks run on GPU replicas (two GPUs, three replicas on two GPUs, two replicas on one).

use std::thread;

use ferrite_core::ddp::{Group, Replica, Transport};
use ferrite_core::{Device, DeviceError, Tensor};

/// Parameter sizes: odd, tiny and ones that straddle the chunk boundaries.
const SIZES: [usize; 7] = [3, 1000, 7, 4097, 1, 50_001, 2];
/// Not tracked (frozen): never gets a gradient.
const FROZEN: usize = 2;
/// Tracked, but no replica gives it a gradient: must stay without one.
const NO_GRAD: usize = 4;
/// Only rank 0 gives it a gradient (the others count as zeros).
const RANK0_ONLY: usize = 1;

fn grad_of(rank: usize, i: usize, round: u64) -> Vec<f32> {
    Tensor::randn(
        &[SIZES[i]],
        1.0 + rank as f32,
        1000 * round + 10 * i as u64 + rank as u64,
    )
    .to_vec()
}

fn has_grad(rank: usize, i: usize) -> bool {
    i != FROZEN && i != NO_GRAD && (i != RANK0_ONLY || rank == 0)
}

/// What every replica must end with: Σ_r g_r in rank order, f32, zeros for missing gradients.
fn expected(n: usize, round: u64) -> Vec<Option<Vec<f32>>> {
    (0..SIZES.len())
        .map(|i| {
            if i == FROZEN || i == NO_GRAD {
                return None;
            }
            let mut acc = vec![0.0f32; SIZES[i]];
            for r in 0..n {
                if has_grad(r, i) {
                    let g = grad_of(r, i, round);
                    if r == 0 {
                        acc = g;
                    } else {
                        acc.iter_mut().zip(&g).for_each(|(a, b)| *a += b);
                    }
                }
            }
            Some(acc)
        })
        .collect()
}

/// The parameters of one replica, on its device.
fn params(device: Device) -> Vec<Tensor> {
    SIZES
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let p = Tensor::zeros(&[n]).requires_grad();
            if i == FROZEN {
                p.set_requires_grad(false);
            }
            p.try_move_to(device)
                .unwrap_or_else(|e| panic!("moving a parameter to {device}: {e}"));
            p
        })
        .collect()
}

/// Run `f(replica)` on one thread per device; results in rank order.
fn on_replicas<R: Send>(devices: &[Device], f: impl Fn(Replica) -> R + Sync) -> Vec<R> {
    let group = Group::new(devices).unwrap();
    thread::scope(|s| {
        let hs: Vec<_> = (0..devices.len())
            .map(|rank| {
                let (g, f) = (group.clone(), &f);
                s.spawn(move || f(g.join(rank).unwrap()))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

/// Two rounds of all-reduce on `devices` (the second reuses the buffers); every replica's
/// gradients must equal [`expected`] bit for bit. Returns the transport.
fn all_reduce_is_exact(devices: &[Device]) -> Transport {
    let n = devices.len();
    let out = on_replicas(devices, |mut rep| {
        let rank = rep.rank();
        let ps = params(rep.device());
        let mut got = Vec::new();
        let mut transport = None;
        for round in 0..2 {
            ps.iter().for_each(Tensor::zero_grad);
            for (i, p) in ps.iter().enumerate() {
                if has_grad(rank, i) {
                    p.set_grad(grad_of(rank, i, round));
                }
            }
            let st = rep.all_reduce_grads(&ps).unwrap();
            assert_eq!(st.elements, SIZES.iter().sum::<usize>() - SIZES[FROZEN]);
            assert!(
                st.total_s >= st.exchange_s && st.exchange_s >= 0.0,
                "{st:?}"
            );
            transport = Some(st.transport);
            got.push(ps.iter().map(Tensor::grad).collect::<Vec<_>>());
        }
        assert_eq!(rep.transport(), transport);
        (got, transport.unwrap())
    });
    for (rank, (got, _)) in out.iter().enumerate() {
        for (round, g) in got.iter().enumerate() {
            let want = expected(n, round as u64);
            for (i, (a, b)) in g.iter().zip(&want).enumerate() {
                match (a, b) {
                    (None, None) => {}
                    (Some(a), Some(b)) => assert!(
                        a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{devices:?} rank {rank} round {round} parameter {i}: not the rank-order sum"
                    ),
                    _ => panic!(
                        "{devices:?} rank {rank} round {round} parameter {i}: gradient {} \
                         expected {}",
                        a.is_some(),
                        b.is_some()
                    ),
                }
            }
        }
    }
    out[0].1
}

#[test]
fn cpu_replicas_sum_gradients_in_rank_order() {
    assert_eq!(all_reduce_is_exact(&[Device::Cpu]), Transport::Host);
    assert_eq!(
        all_reduce_is_exact(&[Device::Cpu, Device::Cpu]),
        Transport::Host
    );
    all_reduce_is_exact(&[Device::Cpu; 3]);
}

#[test]
fn invalid_groups_are_errors() {
    let e = Group::new(&[]).err().unwrap();
    assert!(e.to_string().contains("no devices"), "{e}");
    let e = Group::new(&[Device::Cpu, Device::Cuda(0)]).err().unwrap();
    assert!(
        e.to_string().contains("all on the CPU or all on GPUs"),
        "{e}"
    );
    #[cfg(not(feature = "cuda"))]
    assert_eq!(
        Group::new(&[Device::Cuda(0), Device::Cuda(1)]).err(),
        Some(DeviceError::NotCompiled {
            device: Device::Cuda(0)
        })
    );
    let g = Group::new(&[Device::Cpu, Device::Cpu]).unwrap();
    assert_eq!(
        (g.size(), g.devices()),
        (2, &[Device::Cpu, Device::Cpu][..])
    );
    let e = g.join(2).err().unwrap();
    assert!(e.to_string().contains("rank 2 in a group of 2"), "{e}");
    let _r0 = g.join(0).unwrap();
    let e = g.join(0).err().unwrap();
    assert!(e.to_string().contains("joined twice"), "{e}");
}

#[test]
fn mismatched_replicas_fail_everywhere_instead_of_hanging() {
    let out = on_replicas(&[Device::Cpu, Device::Cpu], |mut rep| {
        let n = if rep.rank() == 0 { 10 } else { 11 };
        let p = Tensor::zeros(&[n]).requires_grad();
        p.set_grad(vec![1.0; n]);
        rep.all_reduce_grads(&[p]).unwrap_err()
    });
    for e in out {
        assert!(matches!(e, DeviceError::DataParallel { .. }), "{e:?}");
        assert!(e.to_string().contains("parameter lists differ"), "{e}");
    }
    // a parameter on another device than the replica's is refused
    #[cfg(feature = "cuda")]
    {
        let out = on_replicas(&[Device::Cuda(0)], |mut rep| {
            let p = Tensor::zeros(&[4]).requires_grad();
            rep.all_reduce_grads(&[p]).unwrap_err()
        });
        assert!(
            out[0]
                .to_string()
                .contains("is on cpu, the replica on cuda:0")
        );
    }
}

#[test]
fn a_failed_or_panicking_replica_stops_the_others() {
    // rank 1 gives up: rank 0's all-reduce returns its reason instead of waiting forever
    let out = on_replicas(&[Device::Cpu, Device::Cpu], |mut rep| {
        if rep.rank() == 1 {
            rep.group().abort("rank 1 ran out of data");
            return None;
        }
        let p = Tensor::zeros(&[3]).requires_grad();
        p.set_grad(vec![1.0; 3]);
        Some(rep.all_reduce_grads(&[p]).unwrap_err())
    });
    let e = out[0].as_ref().unwrap().to_string();
    assert!(
        e.contains("aborted") && e.contains("rank 1 ran out of data"),
        "{e}"
    );

    // rank 1 panics while holding its replica: rank 0 learns about it at the next barrier
    let group = Group::new(&[Device::Cpu, Device::Cpu]).unwrap();
    let (g0, g1) = (group.clone(), group.clone());
    let h1 = thread::spawn(move || {
        let _rep = g1.join(1).unwrap();
        panic!("simulated failure in rank 1");
    });
    let h0 = thread::spawn(move || g0.join(0).unwrap().barrier().unwrap_err());
    assert!(h1.join().is_err());
    let e = h0.join().unwrap().to_string();
    assert!(e.contains("rank 1 panicked"), "{e}");
    assert_eq!(group.aborted().as_deref(), Some("rank 1 panicked"));
}

#[test]
fn all_gather_returns_every_rank_in_order() {
    let out = on_replicas(&[Device::Cpu; 3], |rep| {
        let a = rep.all_gather_u64(100 + rep.rank() as u64).unwrap();
        rep.barrier().unwrap();
        let b = rep.all_gather_u64(7).unwrap();
        (a, b)
    });
    for (a, b) in out {
        assert_eq!(a, vec![100, 101, 102]);
        assert_eq!(b, vec![7, 7, 7]);
    }
}

#[cfg(feature = "cuda")]
fn gpus() -> usize {
    (0..16)
        .take_while(|&i| ferrite_core::cuda_memory_info(i).is_ok())
        .count()
}

/// GPU replicas: two replicas on one GPU (any CUDA machine), one replica per GPU on two GPUs
/// (`DDP transport` line: whether peer access was used), and three replicas on two GPUs (the
/// general rank-order sum with a forwarded chunk).
#[cfg(feature = "cuda")]
#[test]
fn gpu_replicas_sum_gradients_in_rank_order() {
    let (g0, g1) = (Device::Cuda(0), Device::Cuda(1));
    // one replica has no peer to enable access to
    assert_eq!(all_reduce_is_exact(&[g0]), Transport::Staged);
    assert_eq!(all_reduce_is_exact(&[g0, g0]), Transport::Staged);
    if gpus() < 2 {
        println!("SKIP gpu_replicas_sum_gradients_in_rank_order on two GPUs: one GPU found");
        return;
    }
    let t = all_reduce_is_exact(&[g0, g1]);
    println!("DDP transport cuda:0,cuda:1: {t}");
    all_reduce_is_exact(&[g0, g1, g0]);
    all_reduce_is_exact(&[g1, g0]);
}
