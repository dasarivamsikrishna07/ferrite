//! The matmul kernels against the defining loops, bit for bit: each output element is the sum over
//! the reduction index in order, from 0.0, each step the kernels' multiply-add (fused on CPUs with
//! FMA, see `kernels::fused_multiply_add`, else multiply then add). Matching that
//! exactly (not within a tolerance) is what makes a row's result independent of how many rows are
//! computed with it, of its position in the matrix, of the thread count and of the code path (full
//! or edge tile, AVX or portable micro-kernel), which the KV-cache, batched-generation and
//! checkpoint-resume tests rely on.

use ferrite_core::kernels::{
    axpy, dot, dot_rows, fused_multiply_add, matmul, matmul_bt, matmul_bt_grad_w, matmul_grad_a,
    matmul_grad_w,
};

/// One step of the defining loop: `mul_add` (a correctly rounded library call in this test) when
/// the kernels fuse, else multiply then add.
fn madd(s: f32, a: f32, b: f32) -> f32 {
    if fused_multiply_add() {
        a.mul_add(b, s)
    } else {
        s + a * b
    }
}

fn data(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(7);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// out[b,i,j] = Σ_kk a[b,i,kk] · w[b?,kk,j]
fn ref_matmul(
    a: &[f32],
    w: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    wb: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * m * n];
    for b in 0..batch {
        let wo = if wb { b * k * n } else { 0 };
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for kk in 0..k {
                    s = madd(s, a[(b * m + i) * k + kk], w[wo + kk * n + j]);
                }
                out[(b * m + i) * n + j] = s;
            }
        }
    }
    out
}

/// da[b,i,kk] = Σ_j g[b,i,j] · w[b?,kk,j]
fn ref_grad_a(
    g: &[f32],
    w: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    wb: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * m * k];
    for b in 0..batch {
        let wo = if wb { b * k * n } else { 0 };
        for i in 0..m {
            for kk in 0..k {
                let mut s = 0.0f32;
                for j in 0..n {
                    s = madd(s, g[(b * m + i) * n + j], w[wo + kk * n + j]);
                }
                out[(b * m + i) * k + kk] = s;
            }
        }
    }
    out
}

/// dw[b?,kk,j] = Σ_{(b,i) in order} a[b,i,kk] · g[b,i,j]
fn ref_grad_w(
    a: &[f32],
    g: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    wb: bool,
) -> Vec<f32> {
    let (mats, rows) = if wb { (batch, m) } else { (1, batch * m) };
    let mut out = vec![0.0f32; mats * k * n];
    for w in 0..mats {
        for kk in 0..k {
            for j in 0..n {
                let mut s = 0.0f32;
                for r in w * rows..(w + 1) * rows {
                    s = madd(s, a[r * k + kk], g[r * n + j]);
                }
                out[w * k * n + kk * n + j] = s;
            }
        }
    }
    out
}

/// out[i,j] = Σ_kk a[i,kk] · w[j,kk]
fn ref_bt(a: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for kk in 0..k {
                s = madd(s, a[i * k + kk], w[j * k + kk]);
            }
            out[i * n + j] = s;
        }
    }
    out
}

/// dw[j,kk] = Σ_r g[r,j] · a[r,kk]
fn ref_bt_grad_w(a: &[f32], g: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * k];
    for j in 0..n {
        for kk in 0..k {
            let mut s = 0.0f32;
            for r in 0..m {
                s = madd(s, g[r * n + j], a[r * k + kk]);
            }
            out[j * k + kk] = s;
        }
    }
    out
}

/// Every kernel equals its defining loop on (m, k, n), plain and batched.
fn check_all(m: usize, k: usize, n: usize, seed: u64) {
    let (a, w) = (data(m * k, seed), data(k * n, seed + 1));
    let g = data(m * n, seed + 2);
    let tag = format!("{m}x{k}x{n}");
    assert_eq!(
        bits(&matmul(&a, &w, 1, m, k, n, false)),
        bits(&ref_matmul(&a, &w, 1, m, k, n, false)),
        "matmul {tag}"
    );
    assert_eq!(
        bits(&matmul_grad_a(&g, &w, 1, m, k, n, false)),
        bits(&ref_grad_a(&g, &w, 1, m, k, n, false)),
        "grad_a {tag}"
    );
    assert_eq!(
        bits(&matmul_grad_w(&a, &g, 1, m, k, n, false)),
        bits(&ref_grad_w(&a, &g, 1, m, k, n, false)),
        "grad_w {tag}"
    );
    // bt: w is [n, k]
    let wt = data(n * k, seed + 3);
    assert_eq!(
        bits(&matmul_bt(&a, &wt, m, k, n)),
        bits(&ref_bt(&a, &wt, m, k, n)),
        "bt {tag}"
    );
    assert_eq!(
        bits(&matmul_bt_grad_w(&a, &g, m, k, n)),
        bits(&ref_bt_grad_w(&a, &g, m, k, n)),
        "bt_grad_w {tag}"
    );
    // batch of 3, shared and batched weights
    let batch = 3;
    let (a3, g3) = (data(batch * m * k, seed + 4), data(batch * m * n, seed + 5));
    let w3 = data(batch * k * n, seed + 6);
    for wb in [false, true] {
        let wv = if wb { &w3[..] } else { &w };
        assert_eq!(
            bits(&matmul(&a3, wv, batch, m, k, n, wb)),
            bits(&ref_matmul(&a3, wv, batch, m, k, n, wb)),
            "matmul b3 wb={wb} {tag}"
        );
        assert_eq!(
            bits(&matmul_grad_a(&g3, wv, batch, m, k, n, wb)),
            bits(&ref_grad_a(&g3, wv, batch, m, k, n, wb)),
            "grad_a b3 wb={wb} {tag}"
        );
        assert_eq!(
            bits(&matmul_grad_w(&a3, &g3, batch, m, k, n, wb)),
            bits(&ref_grad_w(&a3, &g3, batch, m, k, n, wb)),
            "grad_w b3 wb={wb} {tag}"
        );
    }
}

#[test]
fn odd_shapes_match_the_defining_loops_bit_for_bit() {
    let dims = [1, 2, 7, 17, 65];
    let mut seed = 0;
    for &m in &dims {
        for &k in &dims {
            for &n in &dims {
                seed += 10;
                check_all(m, k, n, seed);
            }
        }
    }
}

#[test]
fn large_and_non_tile_multiple_shapes_match_bit_for_bit() {
    // past one k block (256), several row blocks (96), edge tiles in both directions, k = 1
    for &(m, k, n) in &[
        (257, 257, 257),
        (100, 513, 33),
        (6, 300, 16),
        (97, 1, 130),
        (1, 600, 257),
        (300, 40, 1),
    ] {
        check_all(m, k, n, (m * k * n) as u64);
    }
}

#[test]
fn wide_output_spanning_several_column_panels() {
    // more columns than one packed B panel (4096)
    check_all(5, 33, 4113, 99);
}

#[test]
fn empty_shapes_give_empty_or_zero_outputs() {
    assert!(matmul(&[], &[0.0; 6], 1, 0, 2, 3, false).is_empty());
    assert_eq!(matmul(&[], &[], 1, 2, 0, 3, false), vec![0.0; 6]);
    assert!(matmul(&[0.0; 4], &[], 1, 2, 2, 0, false).is_empty());
    assert!(matmul(&[], &[], 0, 2, 2, 3, true).is_empty());
    assert_eq!(matmul_grad_a(&[], &[], 1, 2, 3, 0, false), vec![0.0; 6]);
    assert_eq!(matmul_grad_w(&[], &[], 1, 0, 2, 3, false), vec![0.0; 6]);
    assert!(matmul_grad_w(&[], &[], 1, 4, 0, 3, false).is_empty());
    assert_eq!(matmul_bt(&[], &[], 2, 0, 3), vec![0.0; 6]);
    assert!(matmul_bt(&[], &[0.0; 6], 0, 2, 3).is_empty());
    assert_eq!(matmul_bt_grad_w(&[], &[], 0, 2, 3), vec![0.0; 6]);
}

/// Row r of a big product equals the same row computed alone (m = 1) and in a small block, for
/// every row position (so every offset inside a register tile and row block).
#[test]
fn a_row_alone_equals_that_row_inside_a_big_matrix() {
    let (m, k, n) = (203, 300, 77);
    let a = data(m * k, 1);
    let w = data(k * n, 2);
    let wt = data(n * k, 3);
    let g = data(m * n, 4);
    let full = matmul(&a, &w, 1, m, k, n, false);
    let full_bt = matmul_bt(&a, &wt, m, k, n);
    let full_ga = matmul_grad_a(&g, &w, 1, m, k, n, false);
    for r in 0..m {
        let ar = &a[r * k..(r + 1) * k];
        assert_eq!(
            bits(&matmul(ar, &w, 1, 1, k, n, false)),
            bits(&full[r * n..(r + 1) * n]),
            "matmul row {r}"
        );
        assert_eq!(
            bits(&matmul_bt(ar, &wt, 1, k, n)),
            bits(&full_bt[r * n..(r + 1) * n]),
            "bt row {r}"
        );
        let gr = &g[r * n..(r + 1) * n];
        assert_eq!(
            bits(&matmul_grad_a(gr, &w, 1, 1, k, n, false)),
            bits(&full_ga[r * k..(r + 1) * k]),
            "grad_a row {r}"
        );
    }
    // a block of 5 rows starting anywhere
    for r0 in [0, 1, 5, 6, 95, 96, 97, 198] {
        let blk = &a[r0 * k..(r0 + 5) * k];
        assert_eq!(
            bits(&matmul(blk, &w, 1, 5, k, n, false)),
            bits(&full[r0 * n..(r0 + 5) * n]),
            "matmul rows {r0}..+5"
        );
        assert_eq!(
            bits(&matmul_bt(blk, &wt, 5, k, n)),
            bits(&full_bt[r0 * n..(r0 + 5) * n]),
            "bt rows {r0}..+5"
        );
    }
    // batched: the same rows split into a batch of sequences give the same rows
    let b = 7;
    let per = 29; // 7 · 29 = 203
    assert_eq!(
        bits(&matmul(&a, &w, b, per, k, n, false)),
        bits(&full),
        "shared-w batch"
    );
}

/// 1, 2, 3 and 4 threads give the same bits (sizes large enough to take the parallel paths).
#[test]
fn results_do_not_depend_on_the_thread_count() {
    let (m, k, n) = (190, 530, 270);
    let a = data(m * k, 11);
    let w = data(k * n, 12);
    let wt = data(n * k, 13);
    let g = data(m * n, 14);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                [
                    matmul(&a, &w, 1, m, k, n, false),
                    matmul(&a, &w, 2, m / 2, k, n, false),
                    matmul(&a, &data(2 * k * n, 15), 2, m / 2, k, n, true),
                    matmul_grad_a(&g, &w, 1, m, k, n, false),
                    matmul_grad_w(&a, &g, 1, m, k, n, false),
                    matmul_grad_w(&a, &g, 10, m / 10, k, n, true),
                    matmul_bt(&a, &wt, m, k, n),
                    matmul_bt_grad_w(&a, &g, m, k, n),
                    // few rows: the column-split parallel path
                    matmul(&a[..3 * k], &w, 1, 3, k, n, false),
                    matmul_bt(&a[..k], &wt, 1, k, n),
                ]
                .map(|v| bits(&v))
            })
    };
    let one = run(1);
    for t in [2, 3, 4] {
        assert_eq!(run(t), one, "{t} threads");
    }
    assert_eq!(one[0], bits(&ref_matmul(&a, &w, 1, m, k, n, false)));
}

/// 0 · NaN is NaN: a non-finite gradient reaches dw even where the activation is exactly zero, and
/// a NaN in one row of A only poisons that row of the product.
#[test]
fn nan_propagates_through_zero_activations_and_stays_in_its_row() {
    let (m, k, n) = (9, 20, 18);
    let mut a = data(m * k, 21);
    a[3 * k..4 * k].fill(0.0);
    let mut g = data(m * n, 22);
    g[3 * n + 5] = f32::NAN;
    let dw = matmul_grad_w(&a, &g, 1, m, k, n, false);
    for kk in 0..k {
        assert!(dw[kk * n + 5].is_nan(), "dw[{kk}, 5] should be NaN");
        assert!(dw[kk * n + 4].is_finite());
    }
    let mut a2 = data(m * k, 23);
    a2[7 * k + 2] = f32::NAN;
    let w = data(k * n, 24);
    let out = matmul(&a2, &w, 1, m, k, n, false);
    for i in 0..m {
        for j in 0..n {
            assert_eq!(out[i * n + j].is_nan(), i == 7, "out[{i}, {j}]");
        }
    }
}

/// The decoder's helpers apply the same per-step arithmetic as the matmul kernels.
#[test]
fn dot_axpy_and_dot_rows_equal_matmul_rows() {
    for &(k, n) in &[(1, 1), (7, 17), (65, 9), (257, 33)] {
        let x = data(k, k as u64);
        let w = data(k * n, n as u64); // [k, n]
        let wt = data(n * k, 3); // [n, k]
        let row = matmul(&x, &w, 1, 1, k, n, false);
        let mut y = vec![0.0f32; n];
        for (kk, &xv) in x.iter().enumerate() {
            axpy(&mut y, xv, &w[kk * n..(kk + 1) * n]);
        }
        assert_eq!(bits(&y), bits(&row), "axpy {k}x{n}");
        let row_bt = matmul_bt(&x, &wt, 1, k, n);
        let mut out = vec![0.0f32; n];
        dot_rows(&x, &wt, &mut out);
        assert_eq!(bits(&out), bits(&row_bt), "dot_rows {k}x{n}");
        let dots: Vec<f32> = (0..n).map(|j| dot(&x, &wt[j * k..(j + 1) * k])).collect();
        assert_eq!(bits(&dots), bits(&row_bt), "dot {k}x{n}");
    }
}
