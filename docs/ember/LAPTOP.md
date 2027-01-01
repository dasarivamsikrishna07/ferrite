# Running Ember on a laptop (INT4, CPU)

The INT4 file is about 59 MiB and decodes on a few CPU cores; the f32 file is 336 MiB. Both need
only `ferrite-train` (no Python, no GPU).

```bash
# 1. build the CLI once (release mode; CPU only, no CUDA toolkit needed)
cargo build --release -p ferrite-train --bin ferrite-train

# 2. get the files: from the Hugging Face repo once it is published ...
huggingface-cli download <HF_USER>/<REPO> model-int4.safetensors tokenizer.json --local-dir ember
#    ... or make the INT4 file yourself from an f32 checkpoint
./target/release/ferrite-train quantize --ckpt best.safetensors --bits 4 --out ember/model-int4.safetensors

# 3. complete some code (greedy)
./target/release/ferrite-train generate --ckpt ember/model-int4.safetensors \
    --tokenizer ember/tokenizer.json --prompt 'def is_prime(n):' --tokens 128 --temperature 0 --stream
```

- `--tokenizer` is required off the training machine: a checkpoint records the path of the
  dataset's `tokenizer.json`, which does not exist on your laptop. The tokenizer's sha256 is
  checked against the one in the checkpoint, so a wrong file fails loudly.
- Sampling instead of greedy: `--temperature 0.2 --top-k 40 --seed 0`.
- Several prompts at once: `--prompt-file prompts.txt` (one prompt per line, one batch).
- Stop early: generation stops at `<|endoftext|>`; `--stop-ids` adds token ids.
- Speed check on your machine: `./target/release/ferrite-train bench-decode --ckpt
  ember/model-int4.safetensors` (batch 1, 128 new tokens). On a 4-core Modal CPU container the
  step-2280 checkpoint decoded at the rates in
  [eval/results/2027-01-02-release-dryrun-step2280/summary.md](../../eval/results/2027-01-02-release-dryrun-step2280/summary.md);
  a laptop will differ (the AVX2/FMA kernels are picked at run time; a CPU without them uses
  slower fallback code).
- The repository's `.cargo/config.toml` builds with `target-cpu=native`, which is right for a
  binary you run on the machine that built it.
