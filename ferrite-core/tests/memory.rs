//! Allocation regression test for the two memory fixes of milestone 2 (audit P2-2, P2-6):
//! the tied LM head without a transposed copy of the embedding table (`matmul_t`), and the
//! embedding backward without a dense `[V, C]` temporary.
//!
//! A counting global allocator records bytes allocated and the peak of live bytes. Everything is
//! in one `#[test]` because the counters are process-wide and tests run on parallel threads.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ferrite_core::Tensor;

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static TOTAL: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every call to the system allocator unchanged and only updates counters.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: same contract as the caller's (a valid, non-zero-size layout).
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let now = LIVE.fetch_add(l.size(), Relaxed) + l.size();
            PEAK.fetch_max(now, Relaxed);
            TOTAL.fetch_add(l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` was returned by `alloc` above with this layout.
        unsafe { System.dealloc(p, l) };
        LIVE.fetch_sub(l.size(), Relaxed);
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// (bytes allocated, peak live bytes above the starting point) while running `f`.
fn measure(f: impl FnOnce()) -> (usize, usize) {
    let base = LIVE.load(Relaxed);
    PEAK.store(base, Relaxed);
    let t0 = TOTAL.load(Relaxed);
    f();
    (TOTAL.load(Relaxed) - t0, PEAK.load(Relaxed) - base)
}

#[test]
fn tied_head_and_embedding_backward_do_not_copy_the_table() {
    let (v, c, rows) = (8192usize, 64usize, 32usize);
    let table_bytes = v * c * 4; // 2 MiB
    let logits_bytes = rows * v * 4; // 1 MiB

    // ---- tied head: logits = x @ tableᵀ ----
    let table = Tensor::randn(&[v, c], 0.02, 1).requires_grad();
    let x = Tensor::randn(&[rows, c], 1.0, 2).requires_grad();
    let mut logits = None;
    let (old_alloc, _) = measure(|| logits = Some(x.matmul(&table.transpose(0, 1))));
    drop(logits.take());
    let (fwd_alloc, fwd_peak) = measure(|| logits = Some(x.matmul_t(&table)));
    eprintln!(
        "head forward: transpose path allocated {old_alloc} B, matmul_t {fwd_alloc} B (peak {fwd_peak} B)"
    );
    // matmul_t: the logits, plus at most one logits-sized block buffer and small tile scratch
    assert!(
        fwd_alloc < 2 * logits_bytes + (1 << 20),
        "matmul_t forward allocated {fwd_alloc} B"
    );
    assert!(old_alloc >= table_bytes + logits_bytes); // the transposed copy, for reference
    let logits = logits.unwrap();
    let g = vec![1.0f32; rows * v];
    let (bwd_alloc, bwd_peak) = measure(|| logits.backward_with(&g));
    eprintln!("head backward: matmul_t allocated {bwd_alloc} B (peak {bwd_peak} B)");
    // backward_with copies the seed gradient (logits-sized), then dW (the table's gradient
    // itself, which must exist) + dx; no [K, N] or [N, K] temporary. The GEMM adds packing
    // scratch: a packed panel of B (≤ 256 × 64 floats here) and, on a pool thread's first
    // product, its 72 KB packed-A buffer, all well under the 2 MiB a table copy would cost.
    assert!(
        bwd_alloc < logits_bytes + table_bytes + rows * c * 4 + (1 << 20),
        "matmul_t backward allocated {bwd_alloc} B"
    );

    // ---- embedding backward, gradient already present (the head wrote it) ----
    let ids: Vec<usize> = (0..rows).map(|i| (i * 37) % v).collect();
    let ge = vec![1.0f32; rows * c];
    let e = table.embedding(&ids, &[rows]);
    let (emb_alloc, _) = measure(|| e.backward_with(&ge));
    eprintln!("embedding backward into an existing gradient allocated {emb_alloc} B");
    // was a dense [V, C] temporary (2 MiB here); now O(C + ids) scratch
    assert!(
        emb_alloc < 64 << 10,
        "embedding backward allocated {emb_alloc} B"
    );

    // ---- embedding backward, no gradient yet: one dense buffer, which is the gradient ----
    let t2 = Tensor::randn(&[v, c], 0.02, 3).requires_grad();
    let e = t2.embedding(&ids, &[rows]);
    let (emb_alloc, _) = measure(|| e.backward_with(&ge));
    eprintln!("embedding backward, first gradient, allocated {emb_alloc} B");
    // was 2 × [V, C] (the temporary and its copy into the gradient slot)
    assert!(
        emb_alloc < table_bytes + (64 << 10),
        "embedding backward allocated {emb_alloc} B"
    );
}
