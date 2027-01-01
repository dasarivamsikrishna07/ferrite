# Ember release evaluation: step 2280 (mid-training, NOT final)

> **Not the final model.** These numbers are for the checkpoint below, a mid-training checkpoint; they are a dry run of the release pipeline and must not be quoted as Ember's results.

| | |
|---|---|
| checkpoint | `/ember-100m-main/best.safetensors` (sha256 `c24f08fe…64ea`) |
| step | 2280 |
| val loss recorded in the checkpoint | 1.5223926 |
| params | 88,099,584 |
| config | Config { vocab_size: 16384, ctx_len: 1024, n_embd: 768, n_head: 12, n_layer: 12, arch: Arch { norm: RmsNorm, pos: Rope, mlp: SwiGlu, n_kv_head: Some(4), mlp_hidden: None, bias: false } } |
| code | `40e4dbeb05d1f3086ce49a0b2ab25a5ff3ab35b7` |
| date | 2027-01-01T23:01:47+00:00 |

## Functional correctness (greedy pass@1)

| benchmark | weights | pass@1 | passed / problems | status counts | finish reasons | generation wall | mean new tokens |
|---|---|---:|---:|---|---|---:|---:|
| HumanEval (verbatim prompt) | f32 | **0.00%** | 0 / 164 | error 5, failed 159 | stop_sequence 164 | 4 s | 2.0 |
| HumanEval (stripped prompt) | f32 | **1.22%** | 2 / 164 | error 82, failed 80, passed 2 | length 41, stop_sequence 123 | 165 s | 489.3 |
| MBPP sanitized, zero-shot | f32 | **0.00%** | 0 / 257 | error 254, failed 3 | length 249, stop_sequence 8 | 172 s | 512.0 |

> HumanEval (verbatim prompt) (f32): the completions are almost empty (mean 2.0 new tokens), so the score says little about the model; see the stripped-prompt row.

Execution: one subprocess per program, 20 s timeout, rlimits; modal block_network=True; connects to 1.1.1.1:80 and huggingface.co:443 failed.

## Validation perplexity

| weights | file size | perplexity | mean NLL | scored tokens | seconds |
|---|---:|---:|---:|---:|---:|
| f32 | 336.1 MiB | 4.7152 | 1.55079 | 130,944 | 270 |
| int8 | 94.6 MiB | 4.7153 | 1.55081 | 130,944 | 198 |
| int4 | 58.6 MiB | 4.7515 | 1.55846 | 130,944 | 240 |

First 131,072 tokens of the `ember-starcoder-py-tok16k` val split, consecutive windows of the model's context. Not the trainer's val set (100 random windows), so not directly comparable with the logged val loss.

## Decode speed (CPU, batch 1, greedy)

| weights | decode tokens/s | prefill (32 tokens) | threads | kernel |
|---|---:|---:|---:|---|
| f32 | 19.2 | 170.1 ms | 4 | f32 |
| int8 | 121.2 | 62.0 ms | 4 | INT8 g32, head INT8 (kernel avx2-fma) |
| int4 | 151.1 | 55.2 ms | 4 | INT4 g32, head INT8 (kernel avx2-fma) |

128 new tokens, median of 3 after a warm-up, on a Modal CPU container (unknown). Shared cloud vCPUs: expect run-to-run variation; a laptop will differ.

## Speculative decoding

Skipped: no draft model trained with the Ember tokenizer (give --draft PATH).

## Time and cost

End to end 5.0 min (prepare 12 s; generation done after 3.4 min). Estimated Modal cost **$0.3066** over 47 container calls (container seconds x CPU+memory rate; image builds not included).
