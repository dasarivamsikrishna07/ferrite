//! `cross_entropy_masked` (backlog P0-2) beyond the golden files: exact equivalences and the
//! all-ignored edge case. PyTorch comparisons are in reference/golden/cross_entropy_masked_*.

use ferrite_core::Tensor;

const IGNORE: usize = usize::MAX;

#[test]
fn no_ignored_rows_is_bit_identical_to_cross_entropy() {
    let targets = [0, 6, 3, 3, 1, 2];
    let x1 = Tensor::randn(&[6, 7], 3.0, 1).requires_grad();
    let x2 = Tensor::randn(&[6, 7], 3.0, 1).requires_grad();
    let l1 = x1.cross_entropy(&targets);
    let l2 = x2.cross_entropy_masked(&targets, IGNORE);
    assert_eq!(l1.item().to_bits(), l2.item().to_bits());
    l1.backward();
    l2.backward();
    let (g1, g2) = (x1.grad().unwrap(), x2.grad().unwrap());
    assert!(g1.iter().zip(&g2).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn equals_cross_entropy_on_the_kept_rows() {
    // masking rows 1 and 4 must equal plain cross_entropy over the remaining rows
    let v = 5;
    let x = Tensor::randn(&[6, v], 2.0, 2).requires_grad();
    let targets = [4, IGNORE, 0, 2, IGNORE, 1];
    let l = x.cross_entropy_masked(&targets, IGNORE);
    l.backward();
    let g = x.grad().unwrap();

    let xv = x.to_vec();
    let keep = [0usize, 2, 3, 5];
    let kept: Vec<f32> = keep
        .iter()
        .flat_map(|&r| xv[r * v..(r + 1) * v].to_vec())
        .collect();
    let xk = Tensor::from_vec(kept, &[keep.len(), v]).requires_grad();
    let lk = xk.cross_entropy(&keep.map(|r| targets[r]));
    lk.backward();
    let gk = xk.grad().unwrap();

    assert!((l.item() - lk.item()).abs() <= 1e-6 * lk.item().abs());
    for (i, &r) in keep.iter().enumerate() {
        for j in 0..v {
            let (a, b) = (g[r * v + j], gk[i * v + j]);
            assert!((a - b).abs() <= 1e-7, "row {r} col {j}: {a} vs {b}");
        }
    }
    for r in [1, 4] {
        assert!(g[r * v..(r + 1) * v].iter().all(|&x| x == 0.0), "row {r}");
    }
}

#[test]
fn all_ignored_gives_nan_loss_and_zero_grad_like_pytorch() {
    // torch 2.x: F.cross_entropy(x, full(-100), ignore_index=-100) is nan (0/0) and its
    // gradient is all zeros
    let x = Tensor::randn(&[3, 4], 1.0, 3).requires_grad();
    let l = x.cross_entropy_masked(&[IGNORE; 3], IGNORE);
    assert!(l.item().is_nan());
    l.backward();
    assert_eq!(x.grad().unwrap(), vec![0.0; 12]);
}

#[test]
fn ignored_rows_are_not_read() {
    // a NaN in an ignored row does not reach the loss or the other rows' gradients
    let x = Tensor::from_vec(vec![f32::NAN, 1.0, 0.5, 2.0, -1.0, 0.0], &[2, 3]).requires_grad();
    let l = x.cross_entropy_masked(&[IGNORE, 1], IGNORE);
    assert!(l.item().is_finite());
    l.backward();
    let g = x.grad().unwrap();
    assert_eq!(&g[..3], &[0.0; 3]);
    assert!(g[3..].iter().all(|v| v.is_finite()));
}

#[test]
fn large_logits_are_stable() {
    let x = Tensor::from_vec(vec![1000.0, 1001.0, 1002.0, 0.0, 0.0, 0.0], &[2, 3]);
    let l = x.cross_entropy_masked(&[2, IGNORE], IGNORE).item();
    assert!(l.is_finite() && (l - 0.407_606).abs() < 1e-4, "loss {l}");
}

#[test]
#[should_panic(expected = "target 7 out of range for vocab 3")]
fn non_ignored_targets_are_range_checked() {
    let x = Tensor::zeros(&[2, 3]);
    let _ = x.cross_entropy_masked(&[7, IGNORE], IGNORE);
}
