// Ferrite's hand-written CUDA kernels, compiled at run time by NVRTC (no nvcc, no headers).
// Each mirrors a CPU kernel in ferrite-core/src/kernels.rs or ops.rs, which is the reference the
// parity tests compare against. All sizes are 64-bit (`long long`) so no tensor can overflow an
// index; row kernels take one block per row and reduce with warp shuffles.

#define FERRITE_GELU_C 0.7978846f   // sqrt(2/pi), ferrite_core::kernels::GELU_C
#define FERRITE_GELU_A 0.044715f    // ferrite_core::kernels::GELU_A

// ---- elementwise: grid-stride loops over n elements ----------------------------------------

extern "C" __global__ void ferrite_add(const float* a, const float* b, float* out, long long n) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
        out[i] = a[i] + b[i];
}

extern "C" __global__ void ferrite_mul(const float* a, const float* b, float* out, long long n) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
        out[i] = a[i] * b[i];
}

extern "C" __global__ void ferrite_scale(const float* x, float s, float* out, long long n) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
        out[i] = x[i] * s;
}

// GPT-2's tanh GELU: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
extern "C" __global__ void ferrite_gelu(const float* x, float* out, long long n) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        float v = x[i];
        out[i] = 0.5f * v * (1.0f + tanhf(FERRITE_GELU_C * (v + FERRITE_GELU_A * v * v * v)));
    }
}

// SiLU: x * sigmoid(x) = x / (1 + exp(-x))
extern "C" __global__ void ferrite_silu(const float* x, float* out, long long n) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        float v = x[i];
        out[i] = v / (1.0f + expf(-v));
    }
}

// ---- block reductions (blockDim.x a multiple of 32, at most 1024) ----------------------------

__device__ __forceinline__ float ferrite_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float ferrite_warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Every thread passes its partial value and gets the block-wide result. `sh` holds >= 32 floats.
__device__ float ferrite_block_sum(float v, float* sh) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    v = ferrite_warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = (threadIdx.x < nwarps) ? sh[threadIdx.x] : 0.0f;
    if (warp == 0) v = ferrite_warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    float r = sh[0];
    __syncthreads();  // sh is reused by the next reduction
    return r;
}

__device__ float ferrite_block_max(float v, float* sh) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    v = ferrite_warp_max(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = (threadIdx.x < nwarps) ? sh[threadIdx.x] : __int_as_float(0xff800000);  // -inf
    if (warp == 0) v = ferrite_warp_max(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    float r = sh[0];
    __syncthreads();
    return r;
}

// ---- row softmax: out = softmax(scale * x) per `cols`-long row, max-subtracted ---------------
// Same arithmetic as kernels::softmax_scaled: m = max(scale*x), e = exp(scale*x - m), e / sum(e).
extern "C" __global__ void ferrite_softmax_rows(const float* x, float* out, long long rows,
                                                long long cols, float scale) {
    __shared__ float sh[32];
    long long r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    float m = __int_as_float(0xff800000);
    for (long long j = threadIdx.x; j < cols; j += blockDim.x) m = fmaxf(m, xr[j] * scale);
    m = ferrite_block_max(m, sh);
    float z = 0.0f;
    for (long long j = threadIdx.x; j < cols; j += blockDim.x) {
        float e = expf(xr[j] * scale - m);
        orow[j] = e;
        z += e;
    }
    z = ferrite_block_sum(z, sh);
    for (long long j = threadIdx.x; j < cols; j += blockDim.x) orow[j] = orow[j] / z;
}

// ---- LayerNorm forward: (x - mean) / sqrt(var + eps) * w + b, biased variance, two passes -----
// Writes the per-row mean and 1/std as well (what the backward pass will need), like
// kernels::layernorm_rows returns them.
extern "C" __global__ void ferrite_layernorm_rows(const float* x, const float* w, const float* b,
                                                  float* out, float* mean, float* rstd,
                                                  long long rows, long long c, float eps) {
    __shared__ float sh[32];
    long long r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * c;
    float* orow = out + r * c;
    float s = 0.0f;
    for (long long j = threadIdx.x; j < c; j += blockDim.x) s += xr[j];
    float mu = ferrite_block_sum(s, sh) / (float)c;
    float v = 0.0f;
    for (long long j = threadIdx.x; j < c; j += blockDim.x) {
        float d = xr[j] - mu;
        v += d * d;
    }
    float var = ferrite_block_sum(v, sh) / (float)c;
    float rs = 1.0f / sqrtf(var + eps);
    for (long long j = threadIdx.x; j < c; j += blockDim.x) orow[j] = (xr[j] - mu) * rs * w[j] + b[j];
    if (threadIdx.x == 0) {
        mean[r] = mu;
        rstd[r] = rs;
    }
}

// ---- embedding gather: out[i, :] = table[ids[i], :] -----------------------------------------
// An id >= vocab cannot be reported from inside a kernel without a sync, so its row is filled
// with NaN (loud, never silently another token's row). The host-side wrapper validates ids
// copied from the host before launching.
extern "C" __global__ void ferrite_embedding(const float* table, const unsigned int* ids,
                                             float* out, long long n_ids, long long vocab,
                                             long long c) {
    long long total = n_ids * c;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        long long row = i / c, j = i - row * c;
        long long id = ids[row];
        out[i] = (id < vocab) ? table[id * c + j] : __int_as_float(0x7fc00000);  // NaN
    }
}
