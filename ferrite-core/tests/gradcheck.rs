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
