//! Zero-size tensors and element-count overflow (audit D2, D3; backlog P1-5), and NaN propagation
//! through the matmul weight gradient (audit D6; backlog P1-9). Expected values follow PyTorch.

use ferrite_core::{ShapeError, Tensor, checked_numel};

// ---- D3: checked element counts ----------------------------------------------------------------

#[test]
fn overflowing_shape_is_an_error_not_a_bogus_tensor() {
    // [2^32, 2^32] has 2^64 elements: the unchecked product wrapped to 0 and produced a tensor
    // whose shape and data disagreed
    let shape = [1usize << 32, 1usize << 32];
    let want = ShapeError::Overflow {
        shape: shape.to_vec(),
    };
    assert_eq!(checked_numel(&shape), Err(want.clone()));
    assert_eq!(Tensor::try_zeros(&shape).err(), Some(want.clone()));
    assert_eq!(Tensor::try_ones(&shape).err(), Some(want.clone()));
    assert_eq!(Tensor::try_from_vec(vec![], &shape).err(), Some(want));
    // a product that wraps to a non-zero value is caught too
    assert!(checked_numel(&[usize::MAX, 2]).is_err());
}

#[test]
#[should_panic(expected = "element count overflows usize")]
fn zeros_panics_on_overflow() {
    let _ = Tensor::zeros(&[1usize << 32, 1usize << 32]);
}

#[test]
fn data_length_mismatch_is_an_error() {
    assert_eq!(
        Tensor::try_from_vec(vec![1.0; 5], &[2, 3]).err(),
        Some(ShapeError::DataLength {
            len: 5,
            shape: vec![2, 3]
        })
    );
    assert!(Tensor::try_from_vec(vec![1.0; 6], &[2, 3]).is_ok());
    assert_eq!(checked_numel(&[]), Ok(1)); // a 0-d tensor has one element
    assert_eq!(checked_numel(&[3, 0, 5]), Ok(0));
}

#[test]
#[should_panic(expected = "data length 5 does not match shape [2, 3]")]
fn from_vec_keeps_its_panic_message() {
    let _ = Tensor::from_vec(vec![1.0; 5], &[2, 3]);
}

#[test]
#[should_panic(expected = "overflows usize")]
fn matmul_with_an_unrepresentable_output_panics_before_allocating() {
    // [2^33, 0] @ [0, 2^33]: both operands are empty, the output would have 2^66 elements
    let a = Tensor::zeros(&[1 << 33, 0]);
    let b = Tensor::zeros(&[0, 1 << 33]);
    let _ = a.matmul(&b);
}

// ---- D2: zero-size dimensions -------------------------------------------------------------------

fn grads_after(out: &Tensor) {
    out.backward_with(&vec![1.0; out.numel()]);
}

#[test]
fn matmul_with_empty_m_or_n_is_empty() {
    for (sa, sb, want) in [
        (vec![0, 3], vec![3, 4], vec![0, 4]),
        (vec![2, 3], vec![3, 0], vec![2, 0]),
        (vec![0, 3], vec![3, 0], vec![0, 0]),
        (vec![2, 0, 3], vec![3, 4], vec![2, 0, 4]),
        (vec![0, 2, 3], vec![0, 3, 4], vec![0, 2, 4]), // empty batch, batched w
    ] {
        let a = Tensor::zeros(&sa).requires_grad();
        let b = Tensor::ones(&sb).requires_grad();
        let y = a.matmul(&b);
        assert_eq!(y.shape(), want, "{sa:?} @ {sb:?}");
        assert!(y.to_vec().is_empty());
        grads_after(&y);
        // gradients have the input shapes; with nothing flowing back they are all zero
        assert_eq!(a.grad().unwrap(), vec![0.0; a.numel()], "{sa:?} @ {sb:?}");
        assert_eq!(b.grad().unwrap(), vec![0.0; b.numel()], "{sa:?} @ {sb:?}");
    }
}

#[test]
fn matmul_with_empty_k_is_zeros() {
    // [2, 0] @ [0, 4]: a sum over nothing, so every output is 0 (torch gives zeros too)
    let a = Tensor::zeros(&[2, 0]).requires_grad();
    let b = Tensor::zeros(&[0, 4]).requires_grad();
    let y = a.matmul(&b);
    assert_eq!(y.shape(), [2, 4]);
    assert_eq!(y.to_vec(), vec![0.0; 8]);
    grads_after(&y);
    assert_eq!(a.grad().unwrap(), Vec::<f32>::new());
    assert_eq!(b.grad().unwrap(), Vec::<f32>::new());
}

#[test]
fn softmax_of_an_empty_last_dim_is_empty() {
    let x = Tensor::zeros(&[2, 0]).requires_grad();
    let y = x.softmax();
    assert_eq!(y.shape(), [2, 0]);
    grads_after(&y);
    assert_eq!(x.grad().unwrap(), Vec::<f32>::new());
    // zero rows, non-empty last dim
    let x = Tensor::zeros(&[0, 5]).requires_grad();
    let y = x.softmax();
    assert_eq!(y.shape(), [0, 5]);
    grads_after(&y);
    assert_eq!(x.grad().unwrap(), Vec::<f32>::new());
    // causal softmax over [.., 0, 0]
    let x = Tensor::zeros(&[2, 0, 0]);
    assert_eq!(x.causal_softmax(1.0).shape(), [2, 0, 0]);
}

#[test]
fn norms_over_an_empty_last_dim_are_empty() {
    // F.layer_norm(torch.zeros(2, 0), (0,)) and F.rms_norm likewise return an empty [2, 0]
    let x = Tensor::zeros(&[2, 0]).requires_grad();
    let w = Tensor::zeros(&[0]).requires_grad();
    let b = Tensor::zeros(&[0]).requires_grad();
    let y = x.layernorm(&w, &b, 1e-5);
    assert_eq!(y.shape(), [2, 0]);
    grads_after(&y);
    for t in [&x, &w, &b] {
        assert_eq!(t.grad().unwrap(), Vec::<f32>::new());
    }
    let x = Tensor::zeros(&[2, 0]).requires_grad();
    let w = Tensor::zeros(&[0]).requires_grad();
    let y = x.rmsnorm(&w, 1e-5);
    assert_eq!(y.shape(), [2, 0]);
    grads_after(&y);
    assert_eq!(w.grad().unwrap(), Vec::<f32>::new());
    // zero rows with C > 0: empty output, the weight gradients are zeros of shape [C]
    let x = Tensor::zeros(&[0, 4]).requires_grad();
    let w = Tensor::ones(&[4]).requires_grad();
    let b = Tensor::zeros(&[4]).requires_grad();
    let y = x.layernorm(&w, &b, 1e-5);
    assert_eq!(y.shape(), [0, 4]);
    grads_after(&y);
    assert_eq!(w.grad().unwrap(), vec![0.0; 4]);
    assert_eq!(b.grad().unwrap(), vec![0.0; 4]);
}

#[test]
fn reductions_of_empty_tensors_match_pytorch() {
    // torch: zeros(0).sum() = 0, zeros(0).mean() = nan; both gradients are empty
    let x = Tensor::zeros(&[0]).requires_grad();
    let s = x.sum();
    assert_eq!(s.item(), 0.0);
    s.backward();
    assert_eq!(x.grad().unwrap(), Vec::<f32>::new());
    let x = Tensor::zeros(&[3, 0]).requires_grad();
    let m = x.mean();
    assert!(m.item().is_nan());
    m.backward();
    assert_eq!(x.grad().unwrap(), Vec::<f32>::new());
}

#[test]
fn other_ops_accept_empty_tensors() {
    let x = Tensor::zeros(&[2, 0, 3]).requires_grad();
    let b = Tensor::zeros(&[3]).requires_grad();
    let y = x.add(&b).mul(&b).gelu().silu().scale(2.0);
    assert_eq!(y.shape(), [2, 0, 3]);
    let y = y.transpose(0, 1).reshape(&[0, 6]).narrow(1, 1, 2);
    assert_eq!(y.shape(), [0, 2]);
    grads_after(&y);
    assert_eq!(x.grad().unwrap(), Vec::<f32>::new());
    assert_eq!(b.grad().unwrap(), vec![0.0; 3]);
    // empty broadcast operand
    let a = Tensor::zeros(&[4, 0]).requires_grad();
    let e = Tensor::zeros(&[0]).requires_grad();
    let y = a.add(&e);
    grads_after(&y);
    assert_eq!(e.grad().unwrap(), Vec::<f32>::new());
    // rope / repeat_interleave / embedding with zero positions or zero ids
    let q = Tensor::zeros(&[1, 2, 0, 4]);
    assert_eq!(q.rope(10000.0, 3).shape(), [1, 2, 0, 4]);
    assert_eq!(q.repeat_interleave(1, 2).shape(), [1, 4, 0, 4]);
    let table = Tensor::ones(&[5, 3]).requires_grad();
    let y = table.embedding(&[], &[0]);
    assert_eq!(y.shape(), [0, 3]);
    grads_after(&y);
    assert_eq!(table.grad().unwrap(), vec![0.0; 15]);
}

#[test]
fn cross_entropy_of_zero_rows_is_nan_like_pytorch() {
    // torch.nn.functional.cross_entropy(torch.zeros(0, 5), torch.zeros(0, dtype=long)) = nan
    let x = Tensor::zeros(&[0, 5]).requires_grad();
    let l = x.cross_entropy(&[]);
    assert!(l.item().is_nan());
    l.backward();
    assert_eq!(x.grad().unwrap(), Vec::<f32>::new());
}

// ---- deep graphs --------------------------------------------------------------------------------

#[test]
fn dropping_a_very_deep_graph_does_not_overflow_the_stack() {
    // dropping the last handle used to recurse once per node; 200k nodes is far past the default
    // thread stack for that recursion
    let x = Tensor::ones(&[1]).requires_grad();
    let mut y = x.clone();
    for _ in 0..200_000 {
        y = y.scale(1.0);
    }
    y.sum().backward();
    assert_eq!(x.grad().unwrap(), vec![1.0]);
    drop(y);
}

// ---- D6: NaN / inf in the upstream gradient -----------------------------------------------------

#[test]
fn nan_upstream_grad_reaches_dw_through_a_zero_activation() {
    // the audit probe: a = [0, 1]ᵀ, w = [[1]], dy = [NaN, 0].
    // dW = aᵀ dy = 0·NaN + 1·0 = NaN in IEEE arithmetic and in PyTorch; it used to be 0.0
    let a = Tensor::from_vec(vec![0.0, 1.0], &[2, 1]).requires_grad();
    let w = Tensor::from_vec(vec![1.0], &[1, 1]).requires_grad();
    let y = a.matmul(&w);
    y.backward_with(&[f32::NAN, 0.0]);
    assert!(w.grad().unwrap()[0].is_nan(), "dW = {:?}", w.grad());
    let da = a.grad().unwrap();
    assert!(da[0].is_nan() && da[1] == 0.0, "dA = {da:?}");
}

#[test]
fn inf_upstream_grad_with_zero_activation_gives_nan_dw() {
    // 0 · inf = NaN, also on the parallel path (a size above the kernels' PAR_THRESHOLD)
    let (m, k, n) = (64, 32, 32);
    let mut av = vec![1.0f32; m * k];
    av[..k].fill(0.0); // row 0 of a is all zero
    let a = Tensor::from_vec(av, &[m, k]).requires_grad();
    let w = Tensor::ones(&[k, n]).requires_grad();
    let y = a.matmul(&w);
    let mut g = vec![0.0f32; m * n];
    g[0] = f32::INFINITY; // dy[0, 0], which only meets row 0 of a (all zeros)
    y.backward_with(&g);
    let dw = w.grad().unwrap();
    for kk in 0..k {
        assert!(dw[kk * n].is_nan(), "dW[{kk}, 0] = {}", dw[kk * n]);
        assert_eq!(dw[kk * n + 1], 0.0);
    }
}

/// Without the `cuda` feature the device queries are errors, not panics.
#[cfg(not(feature = "cuda"))]
#[test]
fn cuda_queries_without_the_feature() {
    use ferrite_core::{Device, DeviceError, cuda_memory_info, cuda_synchronize};
    let want = DeviceError::NotCompiled {
        device: Device::Cuda(0),
    };
    assert_eq!(cuda_synchronize(0), Err(want.clone()));
    assert_eq!(cuda_memory_info(0), Err(want));
}

/// The optimizer primitives on the CPU are the ferrite-nn AdamW / clipping arithmetic.
#[test]
fn optimizer_primitives_on_the_cpu() {
    use ferrite_core::{AdamWHyper, Tensor, grad_squared_norms};
    let w = Tensor::from_vec(vec![0.5, -1.0, 2.0], &[3]);
    let (m, v) = (Tensor::zeros(&[3]), Tensor::zeros(&[3]));
    assert!(!w.has_grad());
    assert_eq!(grad_squared_norms(&[&w]), vec![None]);
    w.set_grad(vec![0.1, -0.2, 0.3]);
    assert!(w.has_grad());
    let sq = grad_squared_norms(&[&w])[0].unwrap();
    let want: f64 = [0.1f32, -0.2, 0.3]
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum();
    assert_eq!(sq, want);
    let h = AdamWHyper {
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.1,
        bc1: 0.1,
        bc2: 1.0 - 0.95,
    };
    let v0 = w.version();
    w.adamw_update(&m, &v, &h);
    assert_eq!(w.version(), v0 + 1);
    let mut want_w = vec![0.5f32, -1.0, 2.0];
    for (i, g) in [0.1f32, -0.2, 0.3].iter().enumerate() {
        // the moments start at zero: β·0 + x is x exactly
        let mi = (1.0 - 0.9) * g;
        let vi = (1.0 - 0.95) * g * g;
        want_w[i] -= 0.01 * ((mi / 0.1) / ((vi / (1.0 - 0.95)).sqrt() + 1e-8) + 0.1 * want_w[i]);
        assert_eq!(m.to_vec()[i], mi);
        assert_eq!(v.to_vec()[i], vi);
    }
    assert_eq!(w.to_vec(), want_w);
    w.scale_grad(0.5);
    assert_eq!(w.grad().unwrap(), vec![0.1 * 0.5, -0.2 * 0.5, 0.3 * 0.5]);
}
