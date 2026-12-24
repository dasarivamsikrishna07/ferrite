//! Milestone 2 tensor-engine ops: broadcasting, axis reductions, unary ops, concat,
//! index_select/gather and `matmul_t`. Edge cases (empty dims, NaN/inf, ties, −0.0) are checked
//! against values printed by PyTorch 2.16 (CPU); the torch call that produced each expectation is
//! quoted next to it. Also: in-place-safety coverage for every new op, and bit-identity of the
//! paths that must not change numerics (the old broadcast layout, the tied head, embedding).

use ferrite_core::{AutogradError, Tensor};

const NAN: f32 = f32::NAN;
const INF: f32 = f32::INFINITY;

/// Equal as PyTorch prints them: NaN matches NaN, infinities and the sign of zero must match
/// exactly, finite values to a relative 1e-6.
fn assert_torch_eq(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let ok = if w.is_nan() {
            g.is_nan()
        } else if w.is_infinite() || w == 0.0 {
            g.to_bits() == w.to_bits()
        } else {
            (g - w).abs() <= 1e-6 * w.abs()
        };
        assert!(ok, "{what}[{i}]: got {g:?}, torch {w:?}");
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ---- broadcasting --------------------------------------------------------------------------------

#[test]
fn broadcast_shapes_and_values() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3, 1]);
    let b = Tensor::from_vec(vec![10.0, 20.0], &[1, 2]);
    let y = a.add(&b);
    assert_eq!(y.shape(), [3, 2]);
    assert_eq!(y.to_vec(), [11.0, 21.0, 12.0, 22.0, 13.0, 23.0]);
    assert_eq!(a.sub(&b).to_vec(), [-9.0, -19.0, -8.0, -18.0, -7.0, -17.0]);
    assert_eq!(b.mul(&a).shape(), [3, 2]);
    assert_eq!(a.div(&b).to_vec()[5], 3.0 / 20.0);
    // the smaller operand first, and a 0-d operand
    let c = Tensor::from_vec(vec![1.0, 2.0], &[2]);
    let d = Tensor::ones(&[2, 3, 2]);
    assert_eq!(c.add(&d).shape(), [2, 3, 2]);
    let s = Tensor::from_vec(vec![5.0], &[]);
    assert_eq!(d.mul(&s).to_vec(), vec![5.0; 12]);
}

#[test]
fn broadcast_gradients_sum_over_the_broadcast_dims() {
    let a = Tensor::randn(&[2, 1, 4], 1.0, 1).requires_grad();
    let b = Tensor::randn(&[3, 1], 1.0, 2).requires_grad();
    a.mul(&b).sum().backward();
    // d/da = Σ over the 3 broadcast rows of b; d/db = Σ over the 2·4 values of a
    let (av, bv) = (a.to_vec(), b.to_vec());
    let bsum: f32 = bv.iter().sum();
    let asum: f32 = av.iter().sum();
    for g in a.grad().unwrap() {
        assert!((g - bsum).abs() < 1e-5);
    }
    for g in b.grad().unwrap() {
        assert!((g - asum).abs() < 1e-5);
    }
}

#[test]
fn zero_size_broadcasts() {
    // torch: (zeros(1, 3) + zeros(0, 1)).shape == [0, 3]
    let a = Tensor::zeros(&[1, 3]).requires_grad();
    let b = Tensor::zeros(&[0, 1]).requires_grad();
    let y = a.add(&b);
    assert_eq!(y.shape(), [0, 3]);
    y.sum().backward();
    // a was broadcast along an empty dim: its gradient is a sum over nothing, 0
    assert_eq!(a.grad().unwrap(), vec![0.0; 3]);
    assert_eq!(b.grad().unwrap(), Vec::<f32>::new());
    assert_eq!(
        Tensor::zeros(&[0, 3]).mul(&Tensor::zeros(&[3])).shape(),
        [0, 3]
    );
}

#[test]
#[should_panic(expected = "cannot be broadcast together")]
fn incompatible_shapes_panic() {
    // torch: "The size of tensor a (2) must match the size of tensor b (0) at non-singleton dimension 0"
    let _ = Tensor::zeros(&[2, 3]).add(&Tensor::zeros(&[0, 3]));
}

#[test]
#[should_panic(expected = "cannot be broadcast together")]
fn trailing_mismatch_panics() {
    let _ = Tensor::zeros(&[3, 4]).sub(&Tensor::zeros(&[3]));
}

#[test]
fn nan_and_division_by_zero_follow_ieee_like_torch() {
    // torch: a = [1, -1, 0, nan], b = [0, 0, 0, 1]; o = a / b; o.backward(ones(4))
    //   o = [inf, -inf, nan, nan], a.grad = [inf, inf, inf, 1], b.grad = [-inf, inf, nan, nan]
    let a = Tensor::from_vec(vec![1.0, -1.0, 0.0, NAN], &[4]).requires_grad();
    let b = Tensor::from_vec(vec![0.0, 0.0, 0.0, 1.0], &[4]).requires_grad();
    let o = a.div(&b);
    assert_torch_eq("div", &o.to_vec(), &[INF, -INF, NAN, NAN]);
    o.backward_with(&[1.0; 4]);
    assert_torch_eq("div da", &a.grad().unwrap(), &[INF, INF, INF, 1.0]);
    assert_torch_eq("div db", &b.grad().unwrap(), &[-INF, INF, NAN, NAN]);
    // a NaN in a broadcast operand reaches every output that read it
    let x = Tensor::ones(&[3, 2]);
    let y = x.add(&Tensor::from_vec(vec![NAN, 0.0], &[1, 2])).to_vec();
    assert!(y[0].is_nan() && y[2].is_nan() && y[4].is_nan());
    assert_eq!((y[1], y[3], y[5]), (1.0, 1.0, 1.0));
}

#[test]
fn old_broadcast_layout_is_bit_identical_to_the_general_path() {
    // [2,3,4] + [4] runs the original suffix loop; [2,3,4] + [1,1,4] (the same data) is the same
    // layout and must give the same bits, and so must the general odometer path, reached here by
    // putting the smaller operand first: [1,4] + [2,3,4] broadcasts a, not b.
    let a = Tensor::randn(&[2, 3, 4], 1.0, 1).requires_grad();
    let b = Tensor::randn(&[4], 1.0, 2).requires_grad();
    let b3 = b.reshape(&[1, 1, 4]);
    let y1 = a.mul(&b).to_vec();
    let y2 = a.mul(&b3).to_vec();
    let y3 = b.reshape(&[1, 4]).mul(&a).to_vec();
    assert_eq!(bits(&y1), bits(&y2));
    assert_eq!(bits(&y1), bits(&y3));
    // and the expected values are literally a[i] * b[i % 4]
    let (av, bv) = (a.to_vec(), b.to_vec());
    let manual: Vec<f32> = av.iter().enumerate().map(|(i, x)| x * bv[i % 4]).collect();
    assert_eq!(bits(&y1), bits(&manual));
}

// ---- axis reductions -----------------------------------------------------------------------------

#[test]
fn reduction_shapes() {
    let x = Tensor::randn(&[2, 3, 4], 1.0, 1);
    assert_eq!(x.sum_dim(1, false).shape(), [2, 4]);
    assert_eq!(x.sum_dim(1, true).shape(), [2, 1, 4]);
    assert_eq!(x.mean_dim(2, false).shape(), [2, 3]);
    assert_eq!(x.max_dim(0, true).shape(), [1, 3, 4]);
    // reducing the only dim of a 1-D tensor gives a 0-d tensor, as torch
    let v = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]);
    let s = v.sum_dim(0, false);
    assert_eq!(s.shape(), [] as [usize; 0]);
    assert_eq!(s.item(), 6.0);
    assert_eq!(v.mean_dim(0, true).shape(), [1]);
    assert_eq!(v.max_dim(0, false).item(), 3.0);
}

#[test]
fn reductions_over_empty_dims_follow_torch() {
    // torch: zeros(3, 0).sum(1) == [0, 0, 0]; .mean(1) == [nan, nan, nan]
    let e = Tensor::zeros(&[3, 0]).requires_grad();
    assert_eq!(e.sum_dim(1, false).to_vec(), vec![0.0; 3]);
    assert!(e.mean_dim(1, false).to_vec().iter().all(|x| x.is_nan()));
    e.sum_dim(1, false).sum().backward();
    assert_eq!(e.grad().unwrap(), Vec::<f32>::new());
    // torch: zeros(0, 3).max(1).values.shape == [0] (no slices to reduce, so no error)
    assert_eq!(Tensor::zeros(&[0, 3]).max_dim(1, false).shape(), [0]);
    // torch: sum over a dim of size 3 with an empty other dim: [0, 3].sum(1).shape == [0]
    assert_eq!(Tensor::zeros(&[0, 3]).sum_dim(1, false).shape(), [0]);
}

#[test]
#[should_panic(expected = "has size 0")]
fn max_over_an_empty_dim_panics_like_torch() {
    // torch: zeros(3, 0).max(1) -> "max(): Expected reduction dim 1 to have non-zero size."
    let _ = Tensor::zeros(&[3, 0]).max_dim(1, false);
}

#[test]
#[should_panic(expected = "out of range")]
fn reduction_dim_out_of_range_panics() {
    let _ = Tensor::zeros(&[2, 3]).sum_dim(2, false);
}

#[test]
fn max_ties_nan_and_signed_zero_match_torch() {
    // torch: x = [[1,3,3,2],[5,5,5,5],[1,nan,4,nan],[-0.,0.,-1,-2]]; v, i = x.max(dim=1)
    //   v = [3, 5, nan, -0.0], i = [1, 0, 1, 0]; v.backward(ones(4)) puts 1.0 at exactly (r, i[r])
    let x = Tensor::from_vec(
        vec![
            1.0, 3.0, 3.0, 2.0, 5.0, 5.0, 5.0, 5.0, 1.0, NAN, 4.0, NAN, -0.0, 0.0, -1.0, -2.0,
        ],
        &[4, 4],
    )
    .requires_grad();
    let v = x.max_dim(1, false);
    assert_torch_eq("max values", &v.to_vec(), &[3.0, 5.0, NAN, -0.0]);
    assert_eq!(x.argmax_dim(1), vec![1, 0, 1, 0]);
    v.backward_with(&[1.0; 4]);
    let mut want = vec![0.0f32; 16];
    for (r, c) in [(0, 1), (1, 0), (2, 1), (3, 0)] {
        want[r * 4 + c] = 1.0;
    }
    assert_eq!(x.grad().unwrap(), want);
    // torch: zeros(64, 3).max(dim=0) -> indices [0, 0, 0] (first of 64 equal values)
    assert_eq!(Tensor::zeros(&[64, 3]).argmax_dim(0), vec![0, 0, 0]);
}

#[test]
fn sum_propagates_nan() {
    // torch: tensor([[1., nan], [2., 3.]]).sum(1) == [nan, 5]
    let x = Tensor::from_vec(vec![1.0, NAN, 2.0, 3.0], &[2, 2]);
    assert_torch_eq("sum_dim", &x.sum_dim(1, false).to_vec(), &[NAN, 5.0]);
}

// ---- unary ops -------------------------------------------------------------------------------------

/// Inputs [nan, -1, 0, -0, 2, inf, -inf] and, for each op, torch's output and gradient for
/// `f(t).backward(ones_like(t))` (printed by torch 2.16).
#[test]
fn unary_special_values_match_torch() {
    let input = [NAN, -1.0, 0.0, -0.0, 2.0, INF, -INF];
    type Case = (&'static str, fn(&Tensor) -> Tensor, [f32; 7], [f32; 7]);
    let cases: [Case; 7] = [
        (
            "exp",
            Tensor::exp,
            [NAN, 0.367_879_45, 1.0, 1.0, 7.389_056, INF, 0.0],
            [NAN, 0.367_879_45, 1.0, 1.0, 7.389_056, INF, 0.0],
        ),
        (
            "log",
            Tensor::log,
            [NAN, NAN, -INF, -INF, std::f32::consts::LN_2, INF, NAN], // torch: 0.6931471824645996
            [NAN, -1.0, INF, -INF, 0.5, 0.0, -0.0],
        ),
        (
            "relu",
            Tensor::relu,
            [NAN, 0.0, 0.0, -0.0, 2.0, INF, 0.0],
            [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        ),
        (
            "sigmoid",
            Tensor::sigmoid,
            [NAN, 0.268_941_43, 0.5, 0.5, 0.880_797, 1.0, 0.0],
            [NAN, 0.196_611_94, 0.25, 0.25, 0.104_993_63, 0.0, 0.0],
        ),
        (
            "tanh",
            Tensor::tanh,
            [NAN, -0.761_594_2, 0.0, -0.0, 0.964_027_6, 1.0, -1.0],
            [NAN, 0.419_974_33, 1.0, 1.0, 0.070_650_816, 0.0, 0.0],
        ),
        (
            "neg",
            Tensor::neg,
            [NAN, 1.0, -0.0, 0.0, -2.0, -INF, INF],
            [-1.0; 7],
        ),
        (
            "sqrt",
            Tensor::sqrt,
            [NAN, NAN, 0.0, -0.0, std::f32::consts::SQRT_2, INF, NAN], // torch: 1.4142135381698608
            [NAN, NAN, INF, -INF, 0.353_553_38, 0.0, NAN],
        ),
    ];
    for (name, f, want_out, want_grad) in cases {
        let x = Tensor::from_vec(input.to_vec(), &[7]).requires_grad();
        let y = f(&x);
        assert_torch_eq(name, &y.to_vec(), &want_out);
        y.backward_with(&[1.0; 7]);
        assert_torch_eq(&format!("{name} grad"), &x.grad().unwrap(), &want_grad);
    }
}

#[test]
fn unary_ops_on_empty_tensors() {
    let e = Tensor::zeros(&[2, 0]).requires_grad();
    let y = e.exp().log().relu().sigmoid().tanh().neg().sqrt();
    assert_eq!(y.shape(), [2, 0]);
    y.sum().backward();
    assert_eq!(e.grad().unwrap(), Vec::<f32>::new());
}

// ---- concat, index_select, gather -----------------------------------------------------------------

#[test]
fn concat_values_and_empty_pieces() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).requires_grad();
    let b = Tensor::from_vec(vec![5.0, 6.0], &[2, 1]).requires_grad();
    let e = Tensor::zeros(&[2, 0]).requires_grad(); // torch.cat accepts [2, 0] pieces
    let y = Tensor::concat(&[&a, &e, &b], 1);
    assert_eq!(y.shape(), [2, 3]);
    assert_eq!(y.to_vec(), [1.0, 2.0, 5.0, 3.0, 4.0, 6.0]);
    y.backward_with(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(a.grad().unwrap(), [1.0, 2.0, 4.0, 5.0]);
    assert_eq!(b.grad().unwrap(), [3.0, 6.0]);
    assert_eq!(e.grad().unwrap(), Vec::<f32>::new());
    let z = Tensor::concat(&[&a, &a], 0);
    assert_eq!(z.shape(), [4, 2]);
}

#[test]
#[should_panic(expected = "does not match")]
fn concat_shape_mismatch_panics() {
    let _ = Tensor::concat(&[&Tensor::zeros(&[2, 3]), &Tensor::zeros(&[3, 3])], 1);
}

#[test]
fn index_select_matches_torch() {
    // torch: w = arange(6.).reshape(2, 3); o = w.index_select(1, [2, 0, 2]); o.backward(ones)
    //   w.grad == [[1, 0, 2], [1, 0, 2]]
    let w = Tensor::from_vec((0..6).map(|x| x as f32).collect(), &[2, 3]).requires_grad();
    let o = w.index_select(1, &[2, 0, 2]);
    assert_eq!(o.to_vec(), [2.0, 0.0, 2.0, 5.0, 3.0, 5.0]);
    o.backward_with(&[1.0; 6]);
    assert_eq!(w.grad().unwrap(), [1.0, 0.0, 2.0, 1.0, 0.0, 2.0]);
    // torch: zeros(2, 3).index_select(1, []).shape == [2, 0]
    let w = Tensor::zeros(&[2, 3]).requires_grad();
    let o = w.index_select(1, &[]);
    assert_eq!(o.shape(), [2, 0]);
    o.sum().backward();
    assert_eq!(w.grad().unwrap(), vec![0.0; 6]);
}

#[test]
#[should_panic(expected = "out of range")]
fn index_select_out_of_range_panics() {
    let _ = Tensor::zeros(&[2, 3]).index_select(1, &[3]);
}

#[test]
fn gather_picks_and_scatters_back() {
    // torch.gather(x, 1, [[2, 0], [1, 1]]) for x = [[1, 2, 3], [4, 5, 6]] == [[3, 1], [5, 5]]
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).requires_grad();
    let y = x.gather(1, &[2, 0, 1, 1], &[2, 2]);
    assert_eq!(y.to_vec(), [3.0, 1.0, 5.0, 5.0]);
    y.backward_with(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(x.grad().unwrap(), [2.0, 0.0, 1.0, 0.0, 7.0, 0.0]);
    // an index smaller than the input outside `dim`, and an empty index
    let x = Tensor::randn(&[4, 5], 1.0, 3);
    assert_eq!(x.gather(0, &[3, 1, 0], &[1, 3]).to_vec()[2], x.to_vec()[2]);
    assert_eq!(x.gather(1, &[], &[4, 0]).shape(), [4, 0]);
}

#[test]
#[should_panic(expected = "larger than")]
fn gather_index_larger_than_input_panics() {
    let _ = Tensor::zeros(&[2, 3]).gather(1, &[0; 9], &[3, 3]);
}

// ---- in-place safety -------------------------------------------------------------------------------

#[test]
fn ops_that_read_their_inputs_record_versions() {
    // (op, argument index of the input that is then modified, loss). In every loss the modified
    // tensor is passed to the op directly, so the error must name exactly that argument.
    type MakeLoss = fn(&Tensor, &Tensor) -> Tensor;
    let x_cases: [(&str, usize, MakeLoss); 9] = [
        ("mul", 0, |x, w| x.mul(w).sum()),
        ("div", 0, |x, w| x.div(w).sum()), // modifying the dividend matters once b is tracked
        ("div", 1, |x, w| w.div(x).sum()), // the divisor: read by both gradients
        ("matmul_t", 0, |x, w| x.matmul_t(&w.reshape(&[1, 4])).sum()),
        ("exp", 0, |x, _| x.exp().sum()),
        ("log", 0, |x, _| x.log().sum()),
        ("relu", 0, |x, _| x.relu().sum()),
        ("sigmoid", 0, |x, _| x.sigmoid().sum()),
        ("tanh", 0, |x, _| x.tanh().sum()),
    ];
    let mut cases: Vec<(&str, usize, MakeLoss)> = x_cases.to_vec();
    cases.push(("sqrt", 0, |x, _| x.sqrt().sum()));
    cases.push(("mul", 1, |x, w| w.mul(x).sum()));
    cases.push(("matmul_t", 1, |x, w| w.reshape(&[1, 4]).matmul_t(x).sum()));
    for (op, which, f) in cases {
        // x is always the tensor modified; `which` says where the loss passes it to the op
        let x = Tensor::from_vec((1..=8).map(|v| v as f32).collect(), &[2, 4]).requires_grad();
        let w = Tensor::from_vec(vec![0.5, 1.5, 2.5, 3.5], &[4]).requires_grad();
        let loss = f(&x, &w);
        x.update_data(|d| d[0] += 1.0);
        match loss.try_backward() {
            Err(AutogradError::ModifiedInPlace { op: got, input, .. }) => {
                assert_eq!((got, input), (op, which), "{op}/{which}");
            }
            other => panic!("{op}/{which}: expected ModifiedInPlace, got {other:?}"),
        }
        assert!(
            x.grad().is_none() && w.grad().is_none(),
            "{op}: no gradient written"
        );
    }
}

#[test]
fn ops_whose_backward_reads_no_values_allow_updates() {
    type MakeLoss = fn(&Tensor, &Tensor) -> Tensor;
    let cases: [(&str, MakeLoss); 9] = [
        ("add", |x, w| x.add(w).sum()),
        ("sub", |x, w| x.sub(w).sum()),
        ("neg", |x, _| x.neg().sum()),
        ("sum_dim", |x, _| x.sum_dim(1, false).sum()),
        ("mean_dim", |x, _| x.mean_dim(0, true).sum()),
        ("max_dim", |x, _| x.max_dim(1, false).sum()),
        ("concat", |x, _| Tensor::concat(&[x, x], 0).sum()),
        ("index_select", |x, _| x.index_select(1, &[0, 3]).sum()),
        ("gather", |x, _| x.gather(1, &[0, 1, 2, 3], &[2, 2]).sum()),
    ];
    for (op, f) in cases {
        let x = Tensor::randn(&[2, 4], 1.0, 1).requires_grad();
        let w = Tensor::randn(&[4], 1.0, 2).requires_grad();
        let loss = f(&x, &w);
        x.update_data(|d| d.fill(7.0));
        w.update_data(|d| d.fill(7.0));
        loss.try_backward()
            .unwrap_or_else(|e| panic!("{op}: backward reads no values but failed: {e}"));
    }
}

// ---- matmul_t and the embedding gradient: unchanged numerics --------------------------------------

/// `x.matmul_t(w)` must equal `x.matmul(&w.transpose(0, 1))` bit for bit, in the forward and in
/// both gradients, on shapes that reach every code path of the kernel (serial, parallel over rows,
/// parallel over column tiles, partial tiles, row remainders, k = 0, empty).
#[test]
fn matmul_t_is_bit_identical_to_matmul_of_the_transpose() {
    for (i, &(lead, k, n)) in [
        (&[5usize][..], 3usize, 70usize),
        (&[64], 32, 300),
        (&[6], 64, 1000),
        (&[1], 96, 2051),
        (&[2, 3], 5, 7),
        (&[2, 30], 16, 130),
        (&[3], 0, 5),
        (&[0], 4, 5),
    ]
    .iter()
    .enumerate()
    {
        let mut sa = lead.to_vec();
        sa.push(k);
        let x1 = Tensor::randn(&sa, 1.0, 10 + i as u64).requires_grad();
        let w1 = Tensor::randn(&[n, k], 1.0, 20 + i as u64).requires_grad();
        let (x2, w2) = (x1.detach().requires_grad(), w1.detach().requires_grad());
        let y1 = x1.matmul_t(&w1);
        let y2 = x2.matmul(&w2.transpose(0, 1));
        assert_eq!(y1.shape(), y2.shape(), "case {i}");
        assert_eq!(bits(&y1.to_vec()), bits(&y2.to_vec()), "case {i}: forward");
        let g = Tensor::randn(y1.shape(), 1.0, 30 + i as u64).to_vec();
        y1.backward_with(&g);
        y2.backward_with(&g);
        assert_eq!(
            bits(&x1.grad().unwrap()),
            bits(&x2.grad().unwrap()),
            "case {i}: dx"
        );
        assert_eq!(
            bits(&w1.grad().unwrap()),
            bits(&w2.grad().unwrap()),
            "case {i}: dw"
        );
    }
}

#[test]
#[should_panic(expected = "inner dims differ")]
fn matmul_t_inner_mismatch_panics() {
    let _ = Tensor::zeros(&[2, 3]).matmul_t(&Tensor::zeros(&[4, 2]));
}

/// The old embedding backward built a dense `[V, C]` temporary `gt` (zeros, scatter-added in id
/// order) and added it to the gradient. The new one adds only touched rows; the values must be
/// the same bits, whether the embedding's gradient arrives first or after the tied head's.
#[test]
fn embedding_gradient_is_bit_identical_to_the_dense_version() {
    let (v, c) = (11usize, 6usize);
    let ids = [3usize, 0, 3, 7, 3, 10, 0];
    for head_first in [false, true] {
        let table = Tensor::randn(&[v, c], 1.0, 1).requires_grad();
        let x = Tensor::randn(&[4, c], 1.0, 2);
        let ge = Tensor::randn(&[ids.len(), c], 1.0, 3).to_vec();
        let gh = Tensor::randn(&[4, v], 1.0, 4).to_vec();
        // the old dense scatter
        let mut gt = vec![0.0f32; v * c];
        for (i, &id) in ids.iter().enumerate() {
            for j in 0..c {
                gt[id * c + j] += ge[i * c + j];
            }
        }
        let head = x.matmul_t(&table);
        let emb = table.embedding(&ids, &[ids.len()]);
        if head_first {
            head.backward_with(&gh);
            let h = table.grad().unwrap();
            emb.backward_with(&ge);
            let want: Vec<f32> = h.iter().zip(&gt).map(|(a, b)| a + b).collect();
            assert_eq!(bits(&table.grad().unwrap()), bits(&want), "head first");
        } else {
            emb.backward_with(&ge);
            assert_eq!(bits(&table.grad().unwrap()), bits(&gt), "embedding first");
            head.backward_with(&gh);
        }
    }
}
