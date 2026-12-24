//! Finite-difference gradient checks: for each op, compare the analytic gradient from backward()
//! with (L(x+h) − L(x−h)) / 2h for every input element. Independent of PyTorch.
//!
//! L = Σ f(inputs) ⊙ R with a fixed random R, so every output element contributes a different weight
//! (a plain sum would hide bugs such as softmax gradients that are wrong but sum to zero).

use ferrite_core::{Tensor, no_grad};

type F = dyn Fn(&[Tensor]) -> Tensor;

fn check(name: &str, shapes: &[&[usize]], f: &F) {
    let inputs: Vec<Tensor> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| Tensor::randn(s, 1.0, 100 + i as u64).requires_grad())
        .collect();
    check_inputs(name, inputs, f);
}

/// [`check`] with explicitly chosen inputs (tracked leaves), for ops with a restricted domain
/// (log, sqrt, div) or a kink (relu, max) that a random input could land within `h` of.
fn check_inputs(name: &str, inputs: Vec<Tensor>, f: &F) {
    let out_shape = no_grad(|| f(&inputs)).shape().to_vec();
    let r = Tensor::randn(&out_shape, 1.0, 7);

    let loss = f(&inputs).mul(&r).sum();
    loss.backward();

    let h = 1e-2f32;
    for (i, x) in inputs.iter().enumerate() {
        let analytic = x
            .grad()
            .unwrap_or_else(|| panic!("{name}: no grad for input {i}"));
        let base = x.to_vec();
        let mut worst = 0.0f32;
        for j in 0..base.len() {
            let eval = |delta: f32| {
                x.update_data(|d| d[j] = base[j] + delta);
                let v = no_grad(|| f(&inputs).mul(&r).sum().item());
                x.update_data(|d| d[j] = base[j]);
                v
            };
            let numeric = (eval(h) - eval(-h)) / (2.0 * h);
            let err = (numeric - analytic[j]).abs() / (1.0 + numeric.abs());
            worst = worst.max(err);
            assert!(
                err < 2e-2,
                "{name}: input {i}[{j}] analytic {} vs numeric {numeric} (rel err {err})",
                analytic[j]
            );
        }
        eprintln!("{name:>16} input {i}: worst rel err {worst:.2e}");
    }
}

#[test]
fn elementwise() {
    check("add", &[&[3, 4], &[3, 4]], &|t| t[0].add(&t[1]));
    check("add_broadcast", &[&[2, 3, 4], &[4]], &|t| t[0].add(&t[1]));
    check("mul", &[&[3, 4], &[3, 4]], &|t| t[0].mul(&t[1]));
    check("mul_broadcast", &[&[2, 3, 4], &[3, 4]], &|t| {
        t[0].mul(&t[1])
    });
    check("mul_self", &[&[5]], &|t| t[0].mul(&t[0])); // same tensor twice: grads must add up
    check("scale", &[&[6]], &|t| t[0].scale(-2.5));
    check("gelu", &[&[3, 5]], &|t| t[0].gelu());
}

#[test]
fn matmul() {
    check("matmul_2d", &[&[3, 4], &[4, 5]], &|t| t[0].matmul(&t[1]));
    check("matmul_shared_w", &[&[2, 3, 4], &[4, 5]], &|t| {
        t[0].matmul(&t[1])
    });
    check("matmul_batched", &[&[2, 3, 4], &[2, 4, 5]], &|t| {
        t[0].matmul(&t[1])
    });
    check("matmul_4d", &[&[2, 2, 3, 4], &[2, 2, 4, 3]], &|t| {
        t[0].matmul(&t[1])
    });
}

#[test]
fn layout() {
    check("transpose", &[&[2, 3, 4]], &|t| t[0].transpose(1, 2));
    check("permute", &[&[2, 3, 4, 5]], &|t| {
        t[0].permute(&[2, 0, 3, 1])
    });
    check("reshape", &[&[2, 6]], &|t| t[0].reshape(&[3, 4]));
    check("narrow", &[&[2, 6, 3]], &|t| t[0].narrow(1, 2, 3));
}

#[test]
fn reductions_and_norms() {
    check("sum", &[&[3, 4]], &|t| t[0].sum());
    check("mean", &[&[3, 4]], &|t| t[0].mean());
    check("softmax", &[&[3, 6]], &|t| t[0].softmax());
    check("causal_softmax", &[&[2, 4, 4]], &|t| {
        t[0].causal_softmax(0.5)
    });
    check("layernorm", &[&[4, 6], &[6], &[6]], &|t| {
        t[0].layernorm(&t[1], &t[2], 1e-5)
    });
}

#[test]
fn embedding_and_loss() {
    // ids include a repeat (3) so scatter-add accumulation is exercised
    check("embedding", &[&[7, 4]], &|t| {
        t[0].embedding(&[3, 0, 3, 6, 1, 2], &[2, 3])
    });
    check("cross_entropy", &[&[5, 7]], &|t| {
        t[0].cross_entropy(&[0, 6, 3, 3, 1])
    });
    // rows 1 and 3 ignored: their analytic gradient is 0 and so is the numeric one
    check("ce_masked", &[&[5, 7]], &|t| {
        t[0].cross_entropy_masked(&[0, usize::MAX, 3, usize::MAX, 1], usize::MAX)
    });
    check("ce_masked_one", &[&[4, 3]], &|t| {
        t[0].cross_entropy_masked(&[9, 9, 2, 9], 9)
    });
}

#[test]
fn attention_composed() {
    // q, k, v: [B=1, H=2, T=4, D=3]; softmax(q kᵀ / √D, causal) v
    check(
        "attention",
        &[&[1, 2, 4, 3], &[1, 2, 4, 3], &[1, 2, 4, 3]],
        &|t| {
            let att = t[0]
                .matmul(&t[1].transpose(2, 3))
                .causal_softmax(1.0 / 3f32.sqrt());
            att.matmul(&t[2])
        },
    );
}

#[test]
fn modern_ops() {
    check("rmsnorm", &[&[4, 6], &[6]], &|t| t[0].rmsnorm(&t[1], 1e-5));
    check("silu", &[&[3, 5]], &|t| t[0].silu());
    // [B=1, H=2, T=3, D=4], positions 0..3 and (as in a KV-cache decode) 5..8
    check("rope", &[&[1, 2, 3, 4]], &|t| t[0].rope(10000.0, 0));
    check("rope_pos0", &[&[2, 3, 6]], &|t| t[0].rope(100.0, 5));
    check("repeat_kv", &[&[2, 2, 3, 4]], &|t| {
        t[0].repeat_interleave(1, 3)
    });
    check("repeat_last", &[&[3, 2]], &|t| t[0].repeat_interleave(1, 2));
    // SwiGLU: W2(silu(x W1) ⊙ x W3)
    check("swiglu", &[&[3, 4], &[4, 6], &[4, 6], &[6, 4]], &|t| {
        t[0].matmul(&t[1])
            .silu()
            .mul(&t[0].matmul(&t[2]))
            .matmul(&t[3])
    });
}

#[test]
fn gqa_rope_attention_composed() {
    // q [1, 4, 3, 4] (4 heads), k/v [1, 2, 3, 4] (2 shared kv heads): RoPE on q and k, repeat kv
    check(
        "gqa_attention",
        &[&[1, 4, 3, 4], &[1, 2, 3, 4], &[1, 2, 3, 4]],
        &|t| {
            let q = t[0].rope(10000.0, 0);
            let k = t[1].rope(10000.0, 0).repeat_interleave(1, 2);
            let v = t[2].repeat_interleave(1, 2);
            q.matmul(&k.transpose(2, 3)).causal_softmax(0.5).matmul(&v)
        },
    );
}

#[test]
fn rope_is_a_rotation() {
    // norms of every head vector are preserved, position 0 is the identity, and the relative
    // property holds: <rope(q, m), rope(k, n)> depends only on m − n
    let x = Tensor::randn(&[1, 1, 5, 8], 1.0, 9);
    let y = x.rope(10000.0, 0);
    let (xv, yv) = (x.to_vec(), y.to_vec());
    assert_eq!(&xv[..8], &yv[..8], "position 0 must be unrotated");
    for (a, b) in xv.chunks(8).zip(yv.chunks(8)) {
        let (na, nb): (f32, f32) = (a.iter().map(|v| v * v).sum(), b.iter().map(|v| v * v).sum());
        assert!((na - nb).abs() < 1e-4 * na.max(1.0));
    }
    let q = Tensor::randn(&[1, 8], 1.0, 1).reshape(&[1, 1, 8]);
    let k = Tensor::randn(&[1, 8], 1.0, 2).reshape(&[1, 1, 8]);
    let dot = |m: usize, n: usize| -> f32 {
        let (a, b) = (q.rope(10000.0, m).to_vec(), k.rope(10000.0, n).to_vec());
        a.iter().zip(&b).map(|(x, y)| x * y).sum()
    };
    assert!((dot(3, 1) - dot(10, 8)).abs() < 1e-4);
    assert!((dot(7, 7) - dot(0, 0)).abs() < 1e-4);
}

#[test]
fn causal_mask_blocks_the_future() {
    let x = Tensor::randn(&[1, 3, 3], 1.0, 1);
    let s = x.causal_softmax(1.0).to_vec();
    assert_eq!(&s[1..3], &[0.0, 0.0]); // row 0 sees only position 0
    assert_eq!(s[5], 0.0); // row 1 cannot see position 2
    for row in s.chunks(3) {
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}

#[test]
fn softmax_is_stable_for_large_logits() {
    let x = Tensor::from_vec(vec![1000.0, 1001.0, 1002.0], &[1, 3]);
    let s = x.softmax().to_vec();
    assert!(s.iter().all(|v| v.is_finite()));
    let l = x.cross_entropy(&[2]).item();
    assert!(l.is_finite() && (l - 0.407_606).abs() < 1e-4, "loss {l}");
}

#[test]
fn no_grad_records_nothing() {
    let w = Tensor::randn(&[2, 2], 1.0, 3).requires_grad();
    let y = no_grad(|| w.matmul(&w));
    assert!(!y.is_tracked());
}

#[test]
fn deep_graph_does_not_overflow_the_stack() {
    let x = Tensor::ones(&[4]).requires_grad();
    let mut y = x.clone();
    for _ in 0..20_000 {
        y = y.scale(1.0);
    }
    y.sum().backward();
    assert_eq!(x.grad().unwrap(), vec![1.0; 4]);
}

// ---- tensor engine (M2) -------------------------------------------------------------------------

/// A random leaf whose values are at least `gap` away from 0 (for kinks and poles at 0).
fn away_from_zero(shape: &[usize], seed: u64, gap: f32) -> Tensor {
    let v = Tensor::randn(shape, 1.0, seed)
        .to_vec()
        .into_iter()
        .map(|x| x.signum() * (x.abs() + gap))
        .collect();
    Tensor::from_vec(v, shape).requires_grad()
}

/// Distinct values 0.1 apart in a scrambled order: no two within the finite-difference step, so
/// the argmax of every slice is stable under ±h.
fn distinct(shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    let v = (0..n)
        .map(|i| ((i * 37 + 11) % n) as f32 * 0.1 - 1.0)
        .collect();
    Tensor::from_vec(v, shape).requires_grad()
}

#[test]
fn broadcasting_binary_ops() {
    let pairs: [(&[usize], &[usize]); 6] = [
        (&[3, 4], &[3, 1]),
        (&[3, 4], &[1, 4]),
        (&[2, 1, 4], &[3, 1]),
        (&[4], &[2, 3, 4]),
        (&[2, 3, 4], &[2, 1, 4]),
        (&[3, 5], &[1]),
    ];
    for (sa, sb) in pairs {
        check(&format!("add {sa:?}{sb:?}"), &[sa, sb], &|t| {
            t[0].add(&t[1])
        });
        check(&format!("sub {sa:?}{sb:?}"), &[sa, sb], &|t| {
            t[0].sub(&t[1])
        });
        check(&format!("mul {sa:?}{sb:?}"), &[sa, sb], &|t| {
            t[0].mul(&t[1])
        });
        let inputs = vec![
            Tensor::randn(sa, 1.0, 1).requires_grad(),
            away_from_zero(sb, 2, 0.5),
        ];
        check_inputs(&format!("div {sa:?}{sb:?}"), inputs, &|t| t[0].div(&t[1]));
    }
    check("sub_self", &[&[4]], &|t| t[0].sub(&t[0])); // the two gradients cancel exactly
    check_inputs("div_self", vec![away_from_zero(&[4], 3, 0.5)], &|t| {
        t[0].div(&t[0])
    });
}

#[test]
fn axis_reductions() {
    for dim in 0..3 {
        for keep in [false, true] {
            check(&format!("sum_dim {dim} {keep}"), &[&[3, 4, 5]], &move |t| {
                t[0].sum_dim(dim, keep)
            });
            check(
                &format!("mean_dim {dim} {keep}"),
                &[&[3, 4, 5]],
                &move |t| t[0].mean_dim(dim, keep),
            );
            check_inputs(
                &format!("max_dim {dim} {keep}"),
                vec![distinct(&[3, 4, 5])],
                &move |t| t[0].max_dim(dim, keep),
            );
        }
    }
    // reductions composed: a row-wise log-softmax written from the M2 primitives
    check("log_softmax_composed", &[&[3, 5]], &|t| {
        let m = t[0].max_dim(1, true);
        let z = t[0].sub(&m);
        z.sub(&z.exp().sum_dim(1, true).log())
    });
}

#[test]
fn unary_ops() {
    check("exp", &[&[3, 5]], &|t| t[0].exp());
    check("sigmoid", &[&[3, 5]], &|t| t[0].sigmoid());
    check("tanh", &[&[3, 5]], &|t| t[0].tanh());
    check("neg", &[&[3, 5]], &|t| t[0].neg());
    check_inputs("relu", vec![away_from_zero(&[3, 5], 4, 0.05)], &|t| {
        t[0].relu()
    });
    let positive = || {
        let v = Tensor::randn(&[3, 5], 1.0, 5)
            .to_vec()
            .into_iter()
            .map(|x| x.abs() + 0.5)
            .collect();
        Tensor::from_vec(v, &[3, 5]).requires_grad()
    };
    check_inputs("log", vec![positive()], &|t| t[0].log());
    check_inputs("sqrt", vec![positive()], &|t| t[0].sqrt());
}

#[test]
fn concat_index_select_gather() {
    check("concat_d1", &[&[2, 3, 4], &[2, 1, 4], &[2, 2, 4]], &|t| {
        Tensor::concat(&[&t[0], &t[1], &t[2]], 1)
    });
    check("concat_last", &[&[3, 2], &[3, 4]], &|t| {
        Tensor::concat(&[&t[0], &t[1]], 1)
    });
    check("concat_same_twice", &[&[2, 3]], &|t| {
        Tensor::concat(&[&t[0], &t[0]], 0) // one tensor twice: both slices' gradients add up
    });
    // repeated indices: the gradient must accumulate (index_add / scatter_add)
    check("index_select_d0", &[&[5, 3]], &|t| {
        t[0].index_select(0, &[4, 0, 4, 2, 4])
    });
    check("index_select_d1", &[&[2, 6, 3]], &|t| {
        t[0].index_select(1, &[5, 1, 1])
    });
    check("gather_d1", &[&[3, 4]], &|t| {
        t[0].gather(1, &[3, 3, 0, 1, 2, 2, 0, 0, 1, 3, 3, 3], &[3, 4])
    });
    check("gather_d0_smaller", &[&[4, 3]], &|t| {
        t[0].gather(0, &[3, 0, 3, 1, 1, 2], &[3, 2])
    });
}

#[test]
fn matmul_t_matches_finite_differences() {
    check("matmul_t_2d", &[&[3, 5], &[4, 5]], &|t| {
        t[0].matmul_t(&t[1])
    });
    check("matmul_t_batched", &[&[2, 3, 4], &[6, 4]], &|t| {
        t[0].matmul_t(&t[1])
    });
    // more than one 64-column tile, and a row count that is not a multiple of 4
    check("matmul_t_tiles", &[&[5, 3], &[70, 3]], &|t| {
        t[0].matmul_t(&t[1])
    });
}
