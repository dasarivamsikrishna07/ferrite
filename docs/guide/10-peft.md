# 10. Parameter-efficient fine-tuning: LoRA, RSLoRA and supervised fine-tuning

Pre-training (chapter 5) teaches a model to continue text. Fine-tuning teaches an already trained
model a narrower behaviour, such as answering a prompt in a fixed style. Training every weight again
is expensive: it needs gradients and two AdamW moments for every parameter (about 4× the model's
memory), and every fine-tuned variant is a full copy of the model. **LoRA** trains a tiny add-on
instead and leaves the base model untouched.

Code: [`ferrite-nn/src/lora.rs`](../../ferrite-nn/src/lora.rs) (adapters),
[`ferrite-nn/src/sft.rs`](../../ferrite-nn/src/sft.rs) (loss-masked rows),
[`ferrite-train/src/finetune.rs`](../../ferrite-train/src/finetune.rs) (the `finetune` / `merge`
commands). Tests: [`ferrite-nn/tests/lora.rs`](../../ferrite-nn/tests/lora.rs),
[`ferrite-train/tests/finetune.rs`](../../ferrite-train/tests/finetune.rs).

## 10.1 The idea

A linear layer computes $y = xW + b$ with $W$ of shape `[in, out]`. LoRA (Hu et al., 2021) freezes
$W$ and learns a low-rank correction:

$$y = xW + b + s \cdot (x A) B, \qquad A: [\text{in}, r],\; B: [r, \text{out}],\; r \ll \min(\text{in}, \text{out}).$$

The update $\Delta W = s\,AB$ has rank at most $r$. For GPT-2's `[768, 768]` attention output
projection with $r = 8$, the adapter has $2 \cdot 768 \cdot 8 = 12{,}288$ parameters instead of
$589{,}824$: about 2%. The bet (which the LoRA paper measured on large models) is that the change a
fine-tune needs is approximately low-rank.

**Initialisation.** $A \sim \mathcal N(0, 1/\text{in})$ and $B = 0$. Then $\Delta W = 0$ and the
adapted model computes exactly what the base model computes: in Ferrite the adapter's output is a
matmul by an all-zero matrix, which is exactly zero, so the logits are bit-identical
(test `zero_init_adapters_leave_the_model_unchanged`). The gradients at step 0:

$$\frac{\partial L}{\partial B} = (xA)^\top\, s\,\frac{\partial L}{\partial y} \neq 0, \qquad
\frac{\partial L}{\partial A} = x^\top\, s\,\frac{\partial L}{\partial y} B^\top = 0.$$

So $B$ moves first and $A$ starts moving once $B \neq 0$ (test `gradients_reach_only_the_adapters`
checks both, and that no frozen weight gets a gradient at all).

**Scaling.** $s = \alpha / r$ (LoRA) or $s = \alpha / \sqrt r$ (**RSLoRA**, Kalajdzievski 2023). With
$\alpha/r$, raising the rank shrinks every update, so large ranks learn slowly; $\alpha/\sqrt r$
keeps the update's scale stable as $r$ grows. `LoraConfig { rslora: true, .. }` selects it.

**Dropout** (optional) is applied to the adapter's input $x$ during training only. Ferrite turns it
on only while gradients are recorded, so evaluation (`no_grad`) and the KV-cache decoder are
deterministic. The masks come from a per-adapter stream the trainer reseeds every step, which keeps
resumed runs bit-identical.

## 10.2 Where adapters go

Ferrite fuses q, k and v into one `qkv` matrix (chapter 4). Targeting `q` and `v` (the LoRA paper's
choice and the default) attaches two adapters to the same `Linear`, each writing only its block of
output columns; their outputs are laid side by side with zeros in between (`Tensor::concat`) and
added once. The targets are `q`, `k`, `v`, `qkv`, `o`, `fc` (GELU MLP), `gate`, `up` (SwiGLU MLP),
`down`, and the groups `attn`, `mlp`, `all`. Adapter tensors are named after the layer they belong
to, e.g. `h3.attn.qkv.lora_v_b`, so the base weights keep their names and a base checkpoint still
loads.

`Gpt::add_lora` freezes every non-adapter parameter (`requires_grad = false`). Freezing is not just
"don't update": backward skips the weight-gradient matmul of every frozen matrix entirely, and AdamW
is given only `Gpt::lora_parameters()`, so the optimizer holds moments for the adapters alone.

## 10.3 Merging

After training, $W' = W + sAB$ can be computed once and the adapter dropped: inference then costs
exactly what the base model costs. `Gpt::merge_lora` does this in place (the forward then skips the
merged adapters), `unmerge_lora` subtracts it again, and `remove_lora(true)` merges and detaches,
leaving a plain model. Merging changes the order of floating-point operations, so merged and
unmerged outputs agree to rounding (the tests use a relative tolerance of 1e-5), not bit for bit.
`Gpt::save` refuses a model whose adapters are merged but still attached, since loading that file
would apply them twice.

## 10.4 Supervised fine-tuning with a loss mask

An SFT example is a prompt and a response. One training row is
`prompt ++ response ++ <|endoftext|>`, cut to `T + 1` tokens, with the usual next-token targets. The
prompt is *given*, not something the model should learn to produce, so the targets of prompt
positions are set to an ignore index and `Tensor::cross_entropy_masked` averages only over response
tokens (and the end-of-text token, which teaches the model to stop). Padding is ignored the same way.
For a row `[p0 p1 p2 | r0 r1 | eos]`:

```
inputs   p0  p1  p2  r0  r1   (pad ...)
targets  --  --  r0  r1  eos  (-- ...)
```

The first response token *is* a target: it is predicted from the last prompt position. Ignored rows
get exactly zero gradient, and a batch whose targets are all real gives the plain cross-entropy bit
for bit (test `masked_loss_counts_only_response_targets`).

The mean is over all supervised tokens of the batch (PyTorch's `ignore_index` with
`reduction="mean"`), so long responses weigh more than short ones. With gradient accumulation the
step's loss is the mean of the micro-batch means.

## 10.5 Using it

Examples are JSON lines:

```json
{"prompt": "Q: what did the cat do?\nA:", "response": " It sat on the mat."}
```

```text
ferrite-train finetune --base runs/tiny/best.safetensors --sft-data train.jsonl \
    --sft-val val.jsonl --out runs/sft --ctx-len 128 --lora-rank 8 --lora-alpha 16 \
    --lora-targets q,v --lr 1e-3 --weight-decay 0 --steps 500
ferrite-train generate --run runs/sft --prompt "Q: what did the dog do?\nA:"
ferrite-train merge --adapter runs/sft/best_adapter.safetensors --out runs/sft/merged.safetensors
```

The base can also be a Hugging Face GPT-2 `model.safetensors` (pass `--tokenizer` with the GPT-2
tokenizer directory). The run directory holds `adapter.safetensors` (adapters + their AdamW state:
the resume point), `best_adapter.safetensors` (adapters only, lowest validation loss), `log.csv`,
`samples.txt` and `run.txt`. A killed run resumes bit-identically (test
`finetune_lowers_loss_resumes_bit_identically_and_merges`). Note that `weight_decay` applies to the
adapter matrices too; LoRA fine-tunes usually set it to 0.

## 10.6 What is verified, and what is not

Verified by tests: zero-init equivalence on GPT-2, Llama and GQA variants; gradients only in
adapters; finite-difference gradients through a column-block adapter; merge ≈ unmerged and unmerge
restoring the weights; KV-cache decoding with adapters matching the full forward; adapter files
round-tripping bit-identically (including AdamW state) and refusing a mismatched base; the loss
mask; a toy LoRA fine-tune more than halving the loss with the base weights unchanged bit for bit;
and the CLI end to end (loss falls, resume, merge, generate).

Not done: no PyTorch/PEFT golden file compares Ferrite's LoRA numerically against a reference.
LoRA introduces no new primitive operation (it is matmul, scale, concat and add, each already
checked against PyTorch goldens in chapter 6), so the adapter tests check the composition
against hand-computed values instead. No fine-tuning quality has been measured on a real task yet;
no QLoRA / quantised base, no full-parameter `finetune`, and packing of several short examples into
one row is not implemented (each example is one padded row).
