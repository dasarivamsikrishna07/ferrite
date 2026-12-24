# Golden test file format (contract between reference/ (PyTorch) and the Rust tests)

One file per test case: `reference/golden/<case>.safetensors`, standard safetensors layout
(8-byte little-endian header length, JSON header, raw little-endian data). All tensors are **F32**, C-contiguous.

Tensor names inside a file:
| name | meaning |
|---|---|
| `in0`, `in1`, ... | op inputs, in the op's argument order |
| `out` | forward output |
| `grad_out` | the upstream gradient fed to backward (random, fixed seed; same shape as `out`) |
| `grad_in0`, `grad_in1`, ... | gradient w.r.t. each input that requires grad (omitted for integer-like inputs such as token ids, which are stored as F32 holding integer values) |

`__metadata__` (string→string map, standard safetensors) carries:
| key | example |
|---|---|
| `op` | `matmul`, `add`, `layernorm`, ... (see the list below) |
| `params` | JSON string with op parameters, e.g. `{"eps": 1e-5}` |
| `atol`, `rtol` | suggested tolerances as strings |
| `torch_version`, `seed` | provenance |

Scalar outputs (e.g. a mean loss) have shape `[]`... except safetensors needs a shape, so scalars are stored with shape `[1]`.

## The manifest (`golden/MANIFEST.txt`)

`make_golden.py` also writes `golden/MANIFEST.txt`: one `<case> <op>` line per file it generated, sorted, `#`
lines are comments. `ferrite-core/tests/golden.rs` fails unless it runs **every** listed case whose op does not
start with `gpt_` or `llama_` (those are run by `ferrite-nn/tests/gpt.rs`), and it also fails if the golden
directory or the manifest is missing, if a file with an `op` is not listed (stale), if a file without an `op`
is not on its explicit allowlist (only `gpt2_124m_logits`), or if a listed input gradient (`grad_*`) is absent.
`check_golden.py` checks that the manifest lists exactly the op files present. Regenerate the goldens and the
manifest together; commit both.

## Ops and their exact semantics (must match ferrite-core)
| op | inputs | semantics |
|---|---|---|
| `add` | a, b | a + b with NumPy/PyTorch broadcasting (shapes aligned at the last dim; each pair of sizes equal or one of them 1: [B,T,C] + [C], [N,C] + [N,1], [4] + [2,3,4]); each grad is summed over the dims its operand was broadcast along |
| `sub` | a, b | a − b, same broadcast rule |
| `mul` | a, b | elementwise a · b, same broadcast rule |
| `div` | a, b | elementwise a / b, same broadcast rule; grads 1/b and −(a/b)/b (golden divisors have \|b\| ≥ 0.5) |
| `matmul` | a [..., M, K], b [K, N] or [..., K, N] | batched matmul; leading dims of b, if present, equal a's |
| `matmul_t` | a [..., M, K], b [N, K] | a @ bᵀ (`F.linear(a, b)` without bias): the tied LM head x @ wteᵀ, no transposed copy |
| `transpose` | a, params {"dim0","dim1"} | swaps two dims (materialised copy) |
| `reshape` | a, params {"shape"} | view with a new shape |
| `sum` | a | sum of all elements → [1] |
| `mean` | a | mean of all elements → [1] |
| `sum_dim` | a, params {"dim","keepdim"} | `torch.sum(a, dim, keepdim)` |
| `mean_dim` | a, params {"dim","keepdim"} | `torch.mean(a, dim, keepdim)` |
| `max_dim` | a, params {"dim","keepdim"} | values of `torch.max(a, dim, keepdim)`; the gradient goes only to the **first** maximum along dim (ties → lowest index, as torch.max(dim)'s autograd; the `ties_*` cases have deliberate ties and the generator asserts torch routes them the same way) |
| `exp`, `log`, `neg`, `sqrt`, `tanh` | a | the torch elementwise function (log/sqrt cases use positive inputs) |
| `relu` | a | max(a, 0); gradient 0 where a ≤ 0 |
| `sigmoid` | a | 1 / (1 + e⁻ᵃ) |
| `concat` | in0 … in{n−1}, params {"dim","n_inputs"} | `torch.cat([in0, …], dim)` |
| `index_select` | a, index (F32 integers, may repeat), params {"dim"} | `torch.index_select(a, dim, index)`; grad only for a (index_add) |
| `gather` | a, index (F32 integers, same ndim as a), params {"dim"} | `torch.gather(a, dim, index)`; grad only for a (scatter_add) |
| `softmax` | a | softmax over the last dim |
| `gelu` | a | tanh approximation (GPT-2): 0.5x(1+tanh(√(2/π)(x+0.044715x³))) |
| `layernorm` | x [...,C], weight [C], bias [C], params {"eps"} | over the last dim, biased variance |
| `embedding` | ids [B,T] (F32 integers), table [V,C] | gather rows; grad only for table |
| `cross_entropy` | logits [N,V], targets [N] (F32 integers) | mean NLL of log-softmax |
| `cross_entropy_masked` | logits [N,V], targets [N] (F32 integers), params {"ignore_index"} | `F.cross_entropy(..., ignore_index=-100)`: mean NLL over the rows whose target is not `ignore_index`; ignored rows get a zero gradient. Rust maps the stored `-100` to `usize::MAX` |
| `causal_attention` | q,k,v [B,H,T,D] | softmax(q kᵀ/√D + causal mask) v |
| `gpt_block` | x [B,T,C] + all block params (see file) | pre-LN GPT-2 block: x + attn(ln1(x)); x + mlp(ln2(x)) |
| `gpt_tiny` | ids, targets + all params | full tiny GPT forward to mean cross-entropy loss; grads for every param |
| `rmsnorm` | x [...,C], weight [C], params {"eps"} | x / sqrt(mean(x²) + eps) · weight over the last dim; no mean, no bias |
| `silu` | a | a · sigmoid(a) |
| `rope` | x [..., T, D], params {"base","pos0"} | rotate-half RoPE: pair (x[i], x[i+D/2]) at position pos0+t rotated by (pos0+t)·base^(−2i/D); tables in float64 |
| `repeat_interleave` | a, params {"dim","reps"} | each entry along `dim` repeated `reps` times in place (torch.repeat_interleave) |
| `gqa_attention` | q [B,H,T,D], k,v [B,KV,T,D], params {"base"} | RoPE on q and k, kv head g shared by query heads g·H/KV ..(g+1)·H/KV, then causal attention |
| `llama_tiny` | ids, targets + all params | Llama-style tiny model (Appendix D) to mean cross-entropy loss; grads for every param |

## Appendix A: model parameter naming (gpt_block, gpt_tiny)

Written by `reference/make_golden.py` (implementations in `reference/ferrite_ref.py`). Model parameters are
stored under `p.<name>` instead of `inN`, and their gradients under `grad.p.<name>`.

**Orientation: every Linear weight is stored `[in, out]` and applied as `y = x @ W + b`.** This is Hugging Face
GPT-2's `Conv1D` orientation, so HF GPT-2 weights load with no transpose. It is the transpose of PyTorch `nn.Linear`
(`[out, in]`). Every file's `params.orientation` restates this.

| name | shape | meaning | Hugging Face GPT-2 name |
|---|---|---|---|
| `p.wte` | [V, C] | token embedding; also the LM head (tied): `logits = x @ wteᵀ` | `transformer.wte.weight` (= `lm_head.weight`) |
| `p.wpe` | [ctx, C] | learned positional embedding, rows `0..T` are added | `transformer.wpe.weight` |
| `p.h{i}.ln1.w`, `p.h{i}.ln1.b` | [C] | LayerNorm before attention | `transformer.h.{i}.ln_1.weight/bias` |
| `p.h{i}.attn.qkv.w` | [C, 3C] | fused q,k,v projection | `transformer.h.{i}.attn.c_attn.weight` |
| `p.h{i}.attn.qkv.b` | [3C] | | `transformer.h.{i}.attn.c_attn.bias` |
| `p.h{i}.attn.proj.w` | [C, C] | attention output projection | `transformer.h.{i}.attn.c_proj.weight` |
| `p.h{i}.attn.proj.b` | [C] | | `transformer.h.{i}.attn.c_proj.bias` |
| `p.h{i}.ln2.w`, `p.h{i}.ln2.b` | [C] | LayerNorm before the MLP | `transformer.h.{i}.ln_2.weight/bias` |
| `p.h{i}.mlp.fc.w` | [C, 4C] | MLP up-projection, followed by GELU (tanh) | `transformer.h.{i}.mlp.c_fc.weight` |
| `p.h{i}.mlp.fc.b` | [4C] | | `transformer.h.{i}.mlp.c_fc.bias` |
| `p.h{i}.mlp.proj.w` | [4C, C] | MLP down-projection | `transformer.h.{i}.mlp.c_proj.weight` |
| `p.h{i}.mlp.proj.b` | [C] | | `transformer.h.{i}.mlp.c_proj.bias` |
| `p.lnf.w`, `p.lnf.b` | [C] | final LayerNorm | `transformer.ln_f.weight/bias` |

**qkv split:** `qkv = ln1(x) @ W_qkv + b_qkv` is `[B,T,3C]`; columns `0:C` are q, `C:2C` k, `2C:3C` v. Each is reshaped
`[B,T,H,D]` and transposed to `[B,H,T,D]`, so head `j` uses columns `j*D:(j+1)*D` of its third. The attention output
`[B,H,T,D]` is transposed back and reshaped to `[B,T,C]` before `attn.proj`. All LayerNorms use eps 1e-5.

**Block** (`gpt_block`, B=2 T=5 C=16 H=2): `x = x + proj(attn(ln1(x)))`, then `x = x + mlp.proj(gelu(mlp.fc(ln2(x))))`.
`in0` = x, `grad_in0` = dL/dx, and the block's parameters are stored with the prefix `p.h0.` (`params.prefix`), so
the loader for one block of `gpt_tiny` works unchanged.

**gpt_tiny** (vocab 37, ctx 8, C 16, heads 2, layers 2, batch 2, T = 8): `in0` = ids [B,T], `in1` = targets [B,T]
(both F32 integers, no gradient), the parameters are `p.wte, p.wpe, p.h0.*, p.h1.*, p.lnf.*`, and `out` = mean
cross-entropy over all B·T positions against the given targets (no internal shift). `grad_out` is `[1.0]` here
(not random), so `grad.p.*` are the true gradients of the loss; `p.wte`'s gradient includes both the embedding and
the tied LM-head contributions. The extra tensor `aux.logits` [B,T,V] is stored for debugging. Rust tests may ignore it.

## Appendix B: extra metadata and tolerances
Each file's metadata also has:
- `f32_vs_f64`: JSON `{tensor: {"max_abs", "max_rel"}}`, the observed difference between the PyTorch float32 run
  (which is what is stored) and a float64 run on the same float32-rounded inputs.
- `atol` / `rtol`: `max(10 × max_abs, 1e-6)` / `max(10 × max_rel, 1e-5)` over all of the file's tensors. The suggested check is
  `|rust - golden| <= atol + rtol·|golden|`. max_rel ignores elements smaller than 1% of the tensor's max magnitude.
- `tolerances`: the same rule applied per tensor, `{tensor: {"atol", "rtol"}}`. Use it when one file mixes scales,
  e.g. a loss and small gradients.
- `tolerance_rule`, `notes` (optional): plain-text explanations.

Cross-checks done by the generator: each explicit implementation equals the torch built-in to < 1e-10 in float64
(F.softmax, F.gelu(approximate="tanh"), F.layer_norm, F.embedding, F.cross_entropy (also with ignore_index),
F.scaled_dot_product_attention(is_causal=True)); for the tensor-engine ops, broadcasting add/sub/mul/div against the
op on materialised `torch.broadcast_tensors`, sum/mean/max over a dim against `torch.sum/mean/max(dim)`, relu /
sigmoid / tanh against `F.relu` / `torch.sigmoid` / the exp formula, concat / index_select / gather against
`torch.cat` / `torch.index_select` / `torch.gather`, and matmul_t against `F.linear` (exp, log, neg and sqrt are
torch primitives with no separate built-in). `verify_hf_gpt2.py` loads gpt_tiny's parameters into a randomly
initialised Hugging Face `GPT2LMHeadModel`, with no download, and checks that logits, loss and every gradient
match in float64. `check_golden.py` re-validates every file.

## Appendix C: GPT-2 124M logits (`gpt2_124m_logits.safetensors`)

Not an op case: written by `reference/make_gpt2_logits.py` from OpenAI's GPT-2 weights (the Hugging Face
`openai-community/gpt2` `model.safetensors`, F32, 548 MB, not in the repository) and read by
`ferrite-nn/tests/gpt2_weights.rs`, which loads the same file with `Gpt::from_hf_gpt2`. Tensors: `ids` [T] (prompt
ids, F32 integers), `logits_last` [50257], `cols` [K] (every 97th vocab id), `logits_cols` [T, K], `greedy` [16]
(greedy continuation, full forward per step) and `greedy_margin` [16] (top-1 minus top-2 logit per step). Metadata:
`prompt`, `weights_sha256`, versions, `f32_vs_f64`, and `atol` = max(10 × f32_vs_f64, 1e-4), `rtol` = 1e-5.

## Appendix D: the Llama-style model (`llama_tiny`)

Ferrite's `Arch::LLAMA` with grouped-query attention (`ferrite-nn/src/gpt.rs`): vocab 37, ctx 8, C 16, 4 query
heads, 2 key/value heads (D = 4), 2 layers, SwiGLU hidden 40 (= 8·round(C/3)), batch 2, T = 8, eps 1e-5, RoPE base
10000. Same residual layout and tied head as `gpt_tiny`, with these differences:

| name | shape | meaning |
|---|---|---|
| `p.wte` | [V, C] | token embedding and tied head; **no `p.wpe`** (position comes from RoPE) |
| `p.h{i}.ln1.w`, `p.h{i}.ln2.w`, `p.lnf.w` | [C] | RMSNorm gains (no biases) |
| `p.h{i}.attn.qkv.w` | [C, C + 2·KV·D] | columns q (C) \| k (KV·D) \| v (KV·D); no bias |
| `p.h{i}.attn.proj.w` | [C, C] | attention output projection; no bias |
| `p.h{i}.mlp.gate.w`, `p.h{i}.mlp.up.w` | [C, hidden] | SwiGLU: `h = silu(x @ gate) ⊙ (x @ up)` |
| `p.h{i}.mlp.proj.w` | [hidden, C] | down projection |

RoPE is applied to q and k after the heads are split ([B,H,T,D], positions 0..T) and before k is repeated; query
head `i` uses kv head `i // (H/KV)`. The generator cross-checks `rope` against its complex-number form
(x1 + i·x2)·e^{iθ}, `rmsnorm` against `F.rms_norm`, `silu` against `F.silu`, `repeat_interleave` against
`torch.repeat_interleave`, and `gqa_attention` against `F.scaled_dot_product_attention(..., enable_gqa=True)`.
