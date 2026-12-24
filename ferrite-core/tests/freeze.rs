//! `Tensor::set_requires_grad`: freezing a leaf in place.

use ferrite_core::Tensor;

#[test]
fn frozen_leaf_gets_no_gradient_and_others_are_unchanged() {
    let x = Tensor::randn(&[3, 4], 1.0, 1).requires_grad();
    let w = Tensor::randn(&[4, 5], 1.0, 2).requires_grad();
    let b = Tensor::randn(&[5], 1.0, 3).requires_grad();
    let run = || {
        x.matmul(&w).add(&b).gelu().sum().backward();
        let g = (x.grad(), w.grad(), b.grad());
        x.zero_grad();
        w.zero_grad();
        b.zero_grad();
        g
    };
    let (gx, gw, gb) = run();
    w.set_requires_grad(false);
    assert!(!w.is_tracked());
    let (fx, fw, fb) = run();
    assert_eq!(fw, None, "a frozen leaf must not receive a gradient");
    assert_eq!(fx, gx, "the other gradients are bit-identical");
    assert_eq!(fb, gb);
    // the switch is shared by every handle
    let alias = w.clone();
    alias.set_requires_grad(true);
    assert!(w.is_tracked());
    let (_, w2, _) = run();
    assert_eq!(w2, gw);
}

#[test]
fn op_over_only_frozen_leaves_records_nothing() {
    let a = Tensor::randn(&[2, 3], 1.0, 4).requires_grad();
    a.set_requires_grad(false);
    let y = a.scale(2.0).sum();
    assert!(!y.is_tracked());
    // backward of an untracked scalar is a no-op, not an error
    y.backward();
    assert_eq!(a.grad(), None);
}

#[test]
fn stale_gradient_is_kept_until_zeroed() {
    let a = Tensor::randn(&[4], 1.0, 5).requires_grad();
    a.mul(&a).sum().backward();
    let g = a.grad();
    assert!(g.is_some());
    a.set_requires_grad(false);
    assert_eq!(a.grad(), g, "freezing does not drop an existing gradient");
    a.zero_grad();
    assert_eq!(a.grad(), None);
}

#[test]
fn set_requires_grad_true_makes_a_plain_leaf_a_parameter() {
    let a = Tensor::from_vec(vec![1.0, 2.0], &[2]);
    assert!(!a.is_tracked());
    a.set_requires_grad(true);
    a.mul(&a).sum().backward();
    assert_eq!(a.grad(), Some(vec![2.0, 4.0]));
}

#[test]
#[should_panic(expected = "only for leaf tensors")]
fn set_requires_grad_on_an_op_output_panics() {
    let a = Tensor::randn(&[2], 1.0, 6).requires_grad();
    a.scale(3.0).set_requires_grad(false);
}
