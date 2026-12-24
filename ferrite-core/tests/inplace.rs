//! In-place safety (audit D1, backlog P1-1): `update_data` bumps a version counter, ops record the
//! versions of what their backward reads, and backward refuses to use values that changed.

use ferrite_core::{AutogradError, Tensor, no_grad};

/// The audit probe: before the fix this silently gave dx = [0, 0] (computed from the zeroed w)
/// instead of the correct [3, 4] for the forward that ran.
#[test]
fn audit_probe_update_between_forward_and_backward_errors() {
    let x = Tensor::from_vec(vec![1.0, 1.0], &[1, 2]).requires_grad();
    let w = Tensor::from_vec(vec![3.0, 4.0], &[2, 1]).requires_grad();
    let y = x.matmul(&w).sum();
    w.update_data(|d| d.fill(0.0)); // e.g. an optimizer step before backward
    let err = y.try_backward().unwrap_err();
    assert_eq!(
        err,
        AutogradError::ModifiedInPlace {
            op: "matmul",
            input: 1,
            tensor_id: w.id(),
            saved_version: 0,
            current_version: 1,
        }
    );
    let msg = err.to_string();
    assert!(
        msg.contains("`matmul`") && msg.contains("in-place"),
        "{msg}"
    );
    // the graph is validated before anything runs: no gradient was written
    assert!(x.grad().is_none() && w.grad().is_none());
}

#[test]
#[should_panic(expected = "input 1 of `matmul`")]
fn backward_panics_with_the_same_message() {
    let x = Tensor::from_vec(vec![1.0, 1.0], &[1, 2]).requires_grad();
    let w = Tensor::from_vec(vec![3.0, 4.0], &[2, 1]).requires_grad();
    let y = x.matmul(&w).sum();
    w.update_data(|d| d.fill(0.0));
    y.backward();
}

#[test]
fn unmodified_graph_still_gives_the_right_gradient() {
    let x = Tensor::from_vec(vec![1.0, 1.0], &[1, 2]).requires_grad();
    let w = Tensor::from_vec(vec![3.0, 4.0], &[2, 1]).requires_grad();
    x.matmul(&w).sum().try_backward().unwrap();
    assert_eq!(x.grad().unwrap(), vec![3.0, 4.0]);
    assert_eq!(w.grad().unwrap(), vec![1.0, 1.0]);
}

/// The training loop: forward, backward, optimizer update (in place), next forward, backward.
/// The update comes after backward and the next graph records the new version, so no error.
#[test]
fn optimizer_step_after_backward_is_fine() {
    let w = Tensor::randn(&[3, 2], 1.0, 1).requires_grad();
    let x = Tensor::randn(&[4, 3], 1.0, 2);
    for step in 0..3 {
        let loss = x.matmul(&w).gelu().sum();
        loss.try_backward()
            .unwrap_or_else(|e| panic!("step {step}: {e}"));
        let g = w.grad().unwrap();
        no_grad(|| w.update_data(|d| d.iter_mut().zip(&g).for_each(|(p, g)| *p -= 0.1 * g)));
        w.zero_grad();
        assert_eq!(w.version(), step + 1);
    }
}

#[test]
fn version_counts_in_place_writes_and_is_shared_by_clones() {
    let t = Tensor::zeros(&[2]);
    assert_eq!(t.version(), 0);
    let alias = t.clone();
    t.update_data(|d| d[0] = 1.0);
    alias.update_data(|d| d[1] = 2.0);
    assert_eq!(t.version(), 2);
    assert_eq!(alias.version(), 2);
    // set_grad / zero_grad do not touch the data, so they do not count
    let p = Tensor::zeros(&[2]).requires_grad();
    p.set_grad(vec![1.0, 1.0]);
    p.zero_grad();
    assert_eq!(p.version(), 0);
    // detach() is a copy with its own counter
    assert_eq!(t.detach().version(), 0);
}

/// Only values that backward actually reads are protected. `add` never reads its inputs in
/// backward, so updating one in place is harmless (PyTorch behaves the same way).
#[test]
fn inputs_backward_does_not_read_may_change() {
    let a = Tensor::randn(&[2, 3], 1.0, 3).requires_grad();
    let b = Tensor::randn(&[3], 1.0, 4).requires_grad();
    let y = a.add(&b).sum();
    b.update_data(|d| d.fill(9.0));
    y.try_backward().unwrap();
    assert_eq!(b.grad().unwrap(), vec![2.0; 3]);
    // mul with only `a` tracked reads b (for da) but not a
    let a = Tensor::randn(&[3], 1.0, 5).requires_grad();
    let c = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]);
    let y = a.mul(&c).sum();
    a.update_data(|d| d.fill(0.0)); // a's own value is not needed for d(a*c)/da
    y.try_backward().unwrap();
    assert_eq!(a.grad().unwrap(), vec![1.0, 2.0, 3.0]);
    let y = a.mul(&c).sum();
    c.update_data(|d| d.fill(0.0)); // but c is
    assert!(matches!(
        y.try_backward(),
        Err(AutogradError::ModifiedInPlace {
            op: "mul",
            input: 1,
            ..
        })
    ));
}

#[test]
fn every_op_that_reads_its_input_is_protected() {
    type MakeLoss = fn(&Tensor, &Tensor) -> Tensor;
    let cases: [(&str, usize, MakeLoss); 5] = [
        ("gelu", 0, |x, _| x.gelu().sum()),
        ("silu", 0, |x, _| x.silu().sum()),
        ("rmsnorm", 1, |x, w| x.rmsnorm(w, 1e-5).sum()),
        ("layernorm", 0, |x, w| x.layernorm(w, w, 1e-5).sum()),
        ("matmul", 0, |x, w| x.matmul(&w.reshape(&[4, 1])).sum()),
    ];
    for (op, which, f) in cases {
        let x = Tensor::randn(&[3, 4], 1.0, 6).requires_grad();
        let w = Tensor::randn(&[4], 1.0, 7).requires_grad();
        let loss = f(&x, &w);
        // modify the input the op reads: `which` is its argument index (0 = x, 1 = w)
        let target = if which == 0 { &x } else { &w };
        target.update_data(|d| d[0] += 1.0);
        match loss.try_backward() {
            Err(AutogradError::ModifiedInPlace { op: got, input, .. }) => {
                assert_eq!((got, input), (op, which), "{op}");
            }
            other => panic!("{op}: expected ModifiedInPlace, got {other:?}"),
        }
        assert!(x.grad().is_none() && w.grad().is_none(), "{op}");
    }
}

#[test]
fn modification_before_the_op_ran_is_fine() {
    let x = Tensor::randn(&[2, 2], 1.0, 8).requires_grad();
    x.update_data(|d| d[0] = 5.0);
    let y = x.gelu().sum();
    y.try_backward().unwrap();
    assert!(x.grad().is_some());
}

#[test]
fn other_backward_errors() {
    let x = Tensor::randn(&[2, 2], 1.0, 9).requires_grad();
    let y = x.scale(2.0);
    assert_eq!(
        y.try_backward(),
        Err(AutogradError::NotScalar { shape: vec![2, 2] })
    );
    assert_eq!(
        y.try_backward_with(&[1.0]),
        Err(AutogradError::GradLength {
            expected: 4,
            got: 1
        })
    );
    assert!(x.grad().is_none());
}
