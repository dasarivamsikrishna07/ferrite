
// ---- M7 step 2: the kernels behind ferrite-core's device tensors ------------------------------
// Appended to kernels.cu by source.rs (one NVRTC compile), so the block reductions above are in
// scope. Every kernel mirrors the CPU arithmetic in ferrite-core (ops.rs, ops_ext.rs,
// broadcast.rs, kernels.rs) term by term, in the same order where the order is serial on the CPU,
// so most results are bit-identical and the rest (exp/log/tanh, tree reductions) are within the
// tolerances the parity tests state.

#define FERRITE_MAX_DIMS 8
#define FERRITE_IGNORE 0xffffffffu  // a cross-entropy target that is skipped (ignore_index)

// Broadcast / permute geometry, passed by value. Unused trailing entries are ignored.
// - binary:  out index i -> (a offset, b offset) through `dims` with strides `sa` / `sb`
// - permute: out index i -> source offset through `dims` with strides `sa` (`sb` unused)
// - reduce:  see ferrite_reduce_bcast
struct FerriteGeom {
    long long ndim;
    long long dims[FERRITE_MAX_DIMS];
    long long sa[FERRITE_MAX_DIMS];
    long long sb[FERRITE_MAX_DIMS];
};

#define FERRITE_GRID_STRIDE(i, n)                                                    \
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < (n); \
         i += (long long)gridDim.x * blockDim.x)

// ---- broadcasting binary ops: 0 add, 1 sub, 2 mul, 3 div (ops.rs `binary`) ------------------
extern "C" __global__ void ferrite_binary(const float* a, const float* b, float* out, long long n,
                                          int op, FerriteGeom g) {
    FERRITE_GRID_STRIDE(i, n) {
        long long oa = 0, ob = 0;
        if (g.ndim == 0) {
            oa = i;
            ob = i;
        } else {
            long long rem = i;
            for (int d = (int)g.ndim - 1; d >= 0; --d) {
                long long id = rem % g.dims[d];
                rem /= g.dims[d];
                oa += id * g.sa[d];
                ob += id * g.sb[d];
            }
        }
        float x = a[oa], y = b[ob];
        float r;
        if (op == 0) r = x + y;
        else if (op == 1) r = x - y;
        else if (op == 2) r = x * y;
        else r = x / y;
        out[i] = r;
    }
}

// ---- reduce a broadcast gradient to an operand's shape (broadcast::reduce_to) ----------------
// `dims` = the gradient's (broadcast output's) shape, `sa` = its row-major strides, `sb` = the
// operand's shape padded to the same rank (1 on every reduced dim). Operand element e sums the
// gradient over all reduced positions, in row-major gradient order (the CPU's order, so the f32
// sum is bit-identical). `lead` > 0 means the reduced dims are exactly a leading block whose
// positions sit `lead` floats apart (the [B,T,C] -> [C] bias case): no index arithmetic per step.
extern "C" __global__ void ferrite_reduce_bcast(const float* g, float* out, long long n_out,
                                                long long n_red, long long lead, FerriteGeom p) {
    FERRITE_GRID_STRIDE(e, n_out) {
        long long rem = e, base = 0;
        for (int d = (int)p.ndim - 1; d >= 0; --d) {
            long long id = rem % p.sb[d];
            rem /= p.sb[d];
            base += id * p.sa[d];
        }
        float acc = 0.0f;
        if (lead > 0) {
            for (long long r = 0; r < n_red; ++r) acc += g[base + r * lead];
        } else {
            for (long long r = 0; r < n_red; ++r) {
                long long rr = r, off = base;
                for (int d = (int)p.ndim - 1; d >= 0; --d) {
                    if (p.sb[d] == 1) {
                        long long id = rr % p.dims[d];
                        rr /= p.dims[d];
                        off += id * p.sa[d];
                    }
                }
                acc += g[off];
            }
        }
        out[e] = acc;
    }
}

// ---- unary ops and their derivatives (ops_ext.rs UnaryKind, ops.rs gelu/silu) ----------------
// kind: 0 exp, 1 log, 2 relu, 3 sigmoid, 4 tanh, 5 neg, 6 sqrt, 7 gelu, 8 silu
__device__ __forceinline__ float ferrite_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

extern "C" __global__ void ferrite_unary(const float* x, float* out, long long n, int kind) {
    FERRITE_GRID_STRIDE(i, n) {
        float v = x[i], r;
        switch (kind) {
            case 0: r = expf(v); break;
            case 1: r = logf(v); break;
            case 2: r = (v < 0.0f) ? 0.0f : v; break;  // keeps NaN and -0.0, like torch.relu
            case 3: r = ferrite_sigmoid(v); break;
            case 4: r = tanhf(v); break;
            case 5: r = -v; break;
            case 6: r = sqrtf(v); break;
            case 7:
                r = 0.5f * v * (1.0f + tanhf(FERRITE_GELU_C * (v + FERRITE_GELU_A * v * v * v)));
                break;
            default: r = v / (1.0f + expf(-v)); break;
        }
        out[i] = r;
    }
}

// out = d(f)/dx(x) * g, written as in ops_ext.rs UnaryKind::backward, ops.rs gelu_grad/silu_grad
extern "C" __global__ void ferrite_unary_bwd(const float* x, const float* g, float* out,
                                             long long n, int kind) {
    FERRITE_GRID_STRIDE(i, n) {
        float v = x[i], gv = g[i], r;
        switch (kind) {
            case 0: r = gv * expf(v); break;
            case 1: r = gv / v; break;
            case 2: r = (v <= 0.0f) ? 0.0f : gv; break;
            case 3: {
                float s = ferrite_sigmoid(v);
                r = gv * (1.0f - s) * s;
                break;
            }
            case 4: {
                float t = tanhf(v);
                r = gv * (1.0f - t * t);
                break;
            }
            case 5: r = -gv; break;
            case 6: r = gv / (2.0f * sqrtf(v)); break;
            case 7: {
                float u = FERRITE_GELU_C * (v + FERRITE_GELU_A * v * v * v);
                float t = tanhf(u);
                float d = 0.5f * (1.0f + t) +
                          0.5f * v * (1.0f - t * t) * FERRITE_GELU_C *
                              (1.0f + 3.0f * FERRITE_GELU_A * v * v);
                r = gv * d;
                break;
            }
            default: {
                float s = 1.0f / (1.0f + expf(-v));
                r = gv * (s * (1.0f + v * (1.0f - s)));
                break;
            }
        }
        out[i] = r;
    }
}

// ---- gradient accumulation and scalar broadcasts ----------------------------------------------
extern "C" __global__ void ferrite_add_inplace(float* acc, const float* g, long long n) {
    FERRITE_GRID_STRIDE(i, n) acc[i] += g[i];
}

// out[i] = s[0] / div: the backward of sum (div = 1) and mean (div = numel)
extern "C" __global__ void ferrite_fill_div(const float* s, float div, float* out, long long n) {
    float v = s[0] / div;
    FERRITE_GRID_STRIDE(i, n) out[i] = v;
}

// ---- full reductions in f64 (Tensor::sum / mean accumulate in f64) ---------------------------
__device__ __forceinline__ double ferrite_warp_sum_d(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ double ferrite_block_sum_d(double v, double* sh) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    v = ferrite_warp_sum_d(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = (threadIdx.x < nwarps) ? sh[threadIdx.x] : 0.0;
    if (warp == 0) v = ferrite_warp_sum_d(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    double r = sh[0];
    __syncthreads();
    return r;
}

// stage 1: block b writes the f64 partial sum of its grid-stride share of x into part[b]
extern "C" __global__ void ferrite_sum_partial(const float* x, long long n, double* part) {
    __shared__ double sh[32];
    double s = 0.0;
    FERRITE_GRID_STRIDE(i, n) s += (double)x[i];
    s = ferrite_block_sum_d(s, sh);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// stage 2 (one block): out[0] = (float)(Σ part / div)
extern "C" __global__ void ferrite_sum_finish(const double* part, long long nparts, double div,
                                              float* out) {
    __shared__ double sh[32];
    double s = 0.0;
    for (long long i = threadIdx.x; i < nparts; i += blockDim.x) s += part[i];
    s = ferrite_block_sum_d(s, sh);
    if (threadIdx.x == 0) out[0] = (float)(s / div);
}

// ---- reductions over one dim: [outer, n, inner] -> [outer, inner], f64 accumulation ----------
extern "C" __global__ void ferrite_sum_dim(const float* x, float* out, long long outer,
                                           long long n, long long inner, int mean) {
    FERRITE_GRID_STRIDE(p, outer * inner) {
        long long o = p / inner, i = p - o * inner;
        double s = 0.0;
        for (long long j = 0; j < n; ++j) s += (double)x[(o * n + j) * inner + i];
        out[p] = mean ? (float)(s / (double)n) : (float)s;
    }
}

// the backward: g [outer, inner] broadcast along the dim (divided by n for mean)
extern "C" __global__ void ferrite_sum_dim_bwd(const float* g, float* out, long long outer,
                                               long long n, long long inner, int mean) {
    float nf = (float)n;
    FERRITE_GRID_STRIDE(q, outer * n * inner) {
        long long i = q % inner, o = q / (n * inner);
        float gv = g[o * inner + i];
        out[q] = mean ? gv / nf : gv;
    }
}

// ---- layout ------------------------------------------------------------------------------------
// out (shape dims) index i reads x at Σ idx_d · sa[d] (kernels::permute)
extern "C" __global__ void ferrite_permute(const float* x, float* out, long long n,
                                           FerriteGeom g) {
    FERRITE_GRID_STRIDE(i, n) {
        long long rem = i, off = 0;
        for (int d = (int)g.ndim - 1; d >= 0; --d) {
            long long id = rem % g.dims[d];
            rem /= g.dims[d];
            off += id * g.sa[d];
        }
        out[i] = x[off];
    }
}

// Copy an [outer, len, inner] block between two tensors split around one dim: from src (that
// dim of size src_dim, starting at src_start) to dst (size dst_dim, starting at dst_start).
// narrow forward/backward and concat forward/backward are all this copy.
extern "C" __global__ void ferrite_slice_copy(const float* src, float* dst, long long outer,
                                              long long src_dim, long long src_start,
                                              long long dst_dim, long long dst_start,
                                              long long len, long long inner) {
    long long block = len * inner;
    FERRITE_GRID_STRIDE(i, outer * block) {
        long long o = i / block, r = i - o * block;
        dst[(o * dst_dim + dst_start) * inner + r] = src[(o * src_dim + src_start) * inner + r];
    }
}

// [outer, n, inner] -> [outer, n·reps, inner], output j reads input j / reps
extern "C" __global__ void ferrite_repeat_interleave(const float* x, float* out, long long outer,
                                                     long long n, long long reps,
                                                     long long inner) {
    FERRITE_GRID_STRIDE(q, outer * n * reps * inner) {
        long long k = q % inner, rest = q / inner;
        long long j = rest % (n * reps), o = rest / (n * reps);
        out[q] = x[(o * n + j / reps) * inner + k];
    }
}

// backward: input slice jj gets the sum of its reps output slices, in order (as the CPU loop)
extern "C" __global__ void ferrite_repeat_interleave_bwd(const float* g, float* out,
                                                         long long outer, long long n,
                                                         long long reps, long long inner) {
    FERRITE_GRID_STRIDE(q, outer * n * inner) {
        long long k = q % inner, rest = q / inner;
        long long jj = rest % n, o = rest / n;
        float acc = 0.0f;
        for (long long r = 0; r < reps; ++r) acc += g[((o * n + jj) * reps + r) * inner + k];
        out[q] = acc;
    }
}

// ---- softmax over rows, optionally causal (ops.rs softmax_impl and its backward) ---------------
// causal_t > 0: row r keeps its first (r % causal_t) + 1 entries, the rest are exactly 0.
extern "C" __global__ void ferrite_softmax_fwd(const float* x, float* out, long long rows,
                                               long long cols, float scale, long long causal_t) {
    __shared__ float sh[32];
    long long r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    long long valid = causal_t > 0 ? (r % causal_t) + 1 : cols;
    float m = __int_as_float(0xff800000);
    for (long long j = threadIdx.x; j < valid; j += blockDim.x) m = fmaxf(m, xr[j] * scale);
    m = ferrite_block_max(m, sh);
    float z = 0.0f;
    for (long long j = threadIdx.x; j < valid; j += blockDim.x) {
        float e = expf(xr[j] * scale - m);
        orow[j] = e;
        z += e;
    }
    z = ferrite_block_sum(z, sh);
    for (long long j = threadIdx.x; j < cols; j += blockDim.x)
        orow[j] = (j < valid) ? orow[j] / z : 0.0f;
}

// dx = scale · s ⊙ (g − Σ_j g_j s_j), row by row
extern "C" __global__ void ferrite_softmax_bwd(const float* s, const float* g, float* out,
                                               long long rows, long long cols, float scale) {
    __shared__ float sh[32];
    long long r = blockIdx.x;
    if (r >= rows) return;
    const float* sr = s + r * cols;
    const float* gr = g + r * cols;
    float* orow = out + r * cols;
    float dot = 0.0f;
    for (long long j = threadIdx.x; j < cols; j += blockDim.x) dot += gr[j] * sr[j];
    dot = ferrite_block_sum(dot, sh);
    for (long long j = threadIdx.x; j < cols; j += blockDim.x)
        orow[j] = scale * sr[j] * (gr[j] - dot);
}

// ---- LayerNorm / RMSNorm backward, RMSNorm forward (ops.rs layernorm_backward etc.) ----------
// dx per row (one block per row): rstd · (g⊙w − mean(g⊙w) − xhat · mean(g⊙w ⊙ xhat))
extern "C" __global__ void ferrite_layernorm_bwd_dx(const float* x, const float* w,
                                                    const float* g, const float* mean,
                                                    const float* rstd, float* dx, long long rows,
                                                    long long c) {
    __shared__ float sh[32];
    long long r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * c;
    const float* gr = g + r * c;
    float mu = mean[r], rs = rstd[r];
    float m1 = 0.0f, m2 = 0.0f;
    for (long long j = threadIdx.x; j < c; j += blockDim.x) {
        float xhat = (xr[j] - mu) * rs;
        float dxhat = gr[j] * w[j];
        m1 += dxhat;
        m2 += dxhat * xhat;
    }
    m1 = ferrite_block_sum(m1, sh) / (float)c;
    m2 = ferrite_block_sum(m2, sh) / (float)c;
    for (long long j = threadIdx.x; j < c; j += blockDim.x) {
        float xhat = (xr[j] - mu) * rs;
        dx[r * c + j] = rs * (gr[j] * w[j] - m1 - xhat * m2);
    }
}

// dw[j] = Σ_r g·xhat, db[j] = Σ_r g: one thread per column, rows in order (the CPU's order)
extern "C" __global__ void ferrite_layernorm_bwd_dwdb(const float* x, const float* g,
                                                      const float* mean, const float* rstd,
                                                      float* dw, float* db, long long rows,
                                                      long long c) {
    FERRITE_GRID_STRIDE(j, c) {
        float aw = 0.0f, ab = 0.0f;
        for (long long r = 0; r < rows; ++r) {
            float xhat = (x[r * c + j] - mean[r]) * rstd[r];
            float gv = g[r * c + j];
            aw += gv * xhat;
            ab += gv;
        }
        dw[j] = aw;
        db[j] = ab;
    }
}

// x / sqrt(mean(x²) + eps) · w, writing 1/rms per row (kernels::rmsnorm_rows)
extern "C" __global__ void ferrite_rmsnorm_fwd(const float* x, const float* w, float* out,
                                               float* rstd, long long rows, long long c,
                                               float eps) {
    __shared__ float sh[32];
    long long r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * c;
    float s = 0.0f;
    for (long long j = threadIdx.x; j < c; j += blockDim.x) s += xr[j] * xr[j];
    float ms = ferrite_block_sum(s, sh) / (float)c;
    float rs = 1.0f / sqrtf(ms + eps);
    for (long long j = threadIdx.x; j < c; j += blockDim.x) out[r * c + j] = xr[j] * rs * w[j];
    if (threadIdx.x == 0) rstd[r] = rs;
}

// dx = rstd · (g⊙w − x · rstd · mean(g⊙w⊙xhat))
extern "C" __global__ void ferrite_rmsnorm_bwd_dx(const float* x, const float* w, const float* g,
                                                  const float* rstd, float* dx, long long rows,
                                                  long long c) {
    __shared__ float sh[32];
    long long r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * c;
    const float* gr = g + r * c;
    float rs = rstd[r];
    float m = 0.0f;
    for (long long j = threadIdx.x; j < c; j += blockDim.x) m += gr[j] * w[j] * (xr[j] * rs);
    m = ferrite_block_sum(m, sh) / (float)c;
    for (long long j = threadIdx.x; j < c; j += blockDim.x)
        dx[r * c + j] = rs * (gr[j] * w[j] - xr[j] * rs * m);
}

extern "C" __global__ void ferrite_rmsnorm_bwd_dw(const float* x, const float* g,
                                                  const float* rstd, float* dw, long long rows,
                                                  long long c) {
    FERRITE_GRID_STRIDE(j, c) {
        float aw = 0.0f;
        for (long long r = 0; r < rows; ++r) aw += g[r * c + j] * (x[r * c + j] * rstd[r]);
        dw[j] = aw;
    }
}

// ---- RoPE, rotate-half convention (kernels::rope_rotate); tables from kernels::rope_tables ----
// rows of d floats; row r is at position r % t. inverse = rotate by −θ (the backward).
extern "C" __global__ void ferrite_rope(const float* x, float* out, const float* cosv,
                                        const float* sinv, long long rows, long long t,
                                        long long d, int inverse) {
    long long half = d / 2;
    FERRITE_GRID_STRIDE(q, rows * half) {
        long long r = q / half, i = q - r * half;
        long long p = r % t;
        float c = cosv[p * half + i];
        float s = inverse ? -sinv[p * half + i] : sinv[p * half + i];
        float a = x[r * d + i], b = x[r * d + i + half];
        out[r * d + i] = a * c - b * s;
        out[r * d + i + half] = b * c + a * s;
    }
}

// ---- embedding backward, deterministic (no atomics) -------------------------------------------
// The host groups the ids: uniq[u] is a distinct id, positions[offsets[u] .. offsets[u+1]] the
// places it occurs (in order of appearance). One thread per (u, channel) sums those gradient rows
// from 0 in order and adds the sum to grad's row uniq[u] (Tensor::accumulate_grad_rows).
extern "C" __global__ void ferrite_embedding_bwd(const float* g, const unsigned int* uniq,
                                                 const unsigned int* offsets,
                                                 const unsigned int* positions, long long n_uniq,
                                                 long long c, float* grad) {
    FERRITE_GRID_STRIDE(q, n_uniq * c) {
        long long u = q / c, j = q - u * c;
        float s = 0.0f;
        for (unsigned int p = offsets[u]; p < offsets[u + 1]; ++p)
            s += g[(long long)positions[p] * c + j];
        grad[(long long)uniq[u] * c + j] += s;
    }
}

// ---- cross-entropy: fused softmax + NLL (ops.rs softmax_nll_row and the CE backward) ----------
// One block per row. Ignored rows (target FERRITE_IGNORE) get all-zero probs and a 0 loss.
extern "C" __global__ void ferrite_ce_fwd(const float* x, const unsigned int* targets,
                                          float* probs, float* loss_rows, long long rows,
                                          long long v) {
    __shared__ float sh[32];
    long long r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * v;
    float* pr = probs + r * v;
    unsigned int t = targets[r];
    if (t == FERRITE_IGNORE) {
        for (long long j = threadIdx.x; j < v; j += blockDim.x) pr[j] = 0.0f;
        if (threadIdx.x == 0) loss_rows[r] = 0.0f;
        return;
    }
    float m = __int_as_float(0xff800000);
    for (long long j = threadIdx.x; j < v; j += blockDim.x) m = fmaxf(m, xr[j]);
    m = ferrite_block_max(m, sh);
    float z = 0.0f;
    for (long long j = threadIdx.x; j < v; j += blockDim.x) {
        float e = expf(xr[j] - m);
        pr[j] = e;
        z += e;
    }
    z = ferrite_block_sum(z, sh);
    for (long long j = threadIdx.x; j < v; j += blockDim.x) pr[j] = pr[j] / z;
    if (threadIdx.x == 0) loss_rows[r] = m + logf(z) - xr[t];
}

// dlogits = (probs − onehot(target)) · (g[0] / n_valid); ignored rows are exactly 0
extern "C" __global__ void ferrite_ce_bwd(const float* probs, const unsigned int* targets,
                                          const float* g, float* out, long long rows, long long v,
                                          float n_valid) {
    float s = g[0] / n_valid;
    FERRITE_GRID_STRIDE(i, rows * v) {
        long long r = i / v, j = i - r * v;
        unsigned int t = targets[r];
        if (t == FERRITE_IGNORE) {
            out[i] = 0.0f;
        } else {
            float p = probs[i];
            if (j == (long long)t) p -= 1.0f;
            out[i] = p * s;
        }
    }
}

// ---- AdamW, one fused pass (ferrite-nn AdamW::step, same expression order) ------------------
extern "C" __global__ void ferrite_adamw(float* w, const float* g, float* m, float* v,
                                         long long n, float lr, float b1, float b2, float eps,
                                         float wd, float bc1, float bc2) {
    FERRITE_GRID_STRIDE(i, n) {
        float gi = g[i];
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float mhat = mi / bc1;
        float vhat = vi / bc2;
        w[i] -= lr * (mhat / (sqrtf(vhat) + eps) + wd * w[i]);
    }
}

// Σ x² in f64, stage 1 of the gradient norm (stage 2 is ferrite_sum_finish)
extern "C" __global__ void ferrite_sumsq_partial(const float* x, long long n, double* part) {
    __shared__ double sh[32];
    double s = 0.0;
    FERRITE_GRID_STRIDE(i, n) {
        double v = (double)x[i];
        s += v * v;
    }
    s = ferrite_block_sum_d(s, sh);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// ---- M7 step 3: the optimizer on the device, and the last CPU-only ops ----------------------

// Stage 2 of one tensor's Σx² (stage 1 is ferrite_sumsq_partial): out[slot] = Σ part, kept in
// f64. One launch pair per gradient, all into one buffer, so a whole gradient-norm computation
// is read back with a single copy; the host then adds the per-tensor sums in parameter order,
// exactly as ferrite-nn's CPU clip_grad_norm does.
extern "C" __global__ void ferrite_sum_finish_f64(const double* part, long long nparts,
                                                  double* out, long long slot) {
    __shared__ double sh[32];
    double s = 0.0;
    for (long long i = threadIdx.x; i < nparts; i += blockDim.x) s += part[i];
    s = ferrite_block_sum_d(s, sh);
    if (threadIdx.x == 0) out[slot] = s;
}

// x *= s in place (gradient clipping: the CPU's `g * s` in f32)
extern "C" __global__ void ferrite_scale_inplace(float* x, float s, long long n) {
    FERRITE_GRID_STRIDE(i, n) x[i] = x[i] * s;
}

// max over the middle dim of [outer, n, inner] (ops_ext.rs max_with_index): the first maximum
// wins (strictly greater replaces), and the first NaN wins and stays. `x != x` is the NaN test
// (no fast-math, so it is not folded away).
extern "C" __global__ void ferrite_max_dim(const float* x, float* vals, unsigned int* idx,
                                           long long outer, long long n, long long inner) {
    FERRITE_GRID_STRIDE(p, outer * inner) {
        long long o = p / inner, i = p - o * inner;
        const float* base = x + o * n * inner + i;
        float best = base[0];
        long long bj = 0;
        for (long long j = 1; j < n; ++j) {
            float v = base[j * inner];
            if (best == best && (v > best || v != v)) {
                best = v;
                bj = j;
            }
        }
        vals[p] = best;
        idx[p] = (unsigned int)bj;
    }
}

// ---- M8: fp16 conversions for the mixed-precision GEMMs ----------------------------------------
// f32 -> fp16 with PTX `cvt.rn.f16.f32`: round to nearest even; a magnitude that rounds above
// 65504 becomes +-inf (dynamic loss scaling relies on that), tiny values become subnormals or +-0.
// Inline PTX instead of cuda_fp16.h keeps the NVRTC compile free of toolkit headers. The fp16
// values are carried as their bits in an unsigned short (ferrite_cuda::F16 on the host).
extern "C" __global__ void ferrite_to_f16(const float* x, unsigned short* y, long long n) {
    FERRITE_GRID_STRIDE(i, n) {
        unsigned short h;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x[i]));
        y[i] = h;
    }
}

// fp16 -> f32, exact.
extern "C" __global__ void ferrite_f16_to_f32(const unsigned short* x, float* y, long long n) {
    FERRITE_GRID_STRIDE(i, n) {
        float f;
        asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(x[i]));
        y[i] = f;
    }
}
