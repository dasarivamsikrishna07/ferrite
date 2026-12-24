# ferrite-tok test data

## Committed

| file | used by | source |
|---|---|---|
| `expected_gpt2.json` | `tests/gpt2.rs` | generated with `tiktoken.get_encoding("gpt2")`; see the crate README, §8 |
| `gpt2/vocab.json` | `tests/gpt2.rs`, `examples/bench_gpt2.rs` | OpenAI GPT-2 tokenizer, Hugging Face format |
| `gpt2/merges.txt` | same | same |
| `gpt2/SHA256SUMS` | CI (`sha256sum -c`) | checksums of the two files above |
| `gpt2/LICENSE` | — | OpenAI's licence for GPT-2, verbatim (required by its MIT terms) |

### GPT-2 vocabulary: provenance

- Downloaded from the Hugging Face model repository `openai-community/gpt2` (formerly `gpt2`):
  - <https://huggingface.co/openai-community/gpt2/resolve/main/vocab.json> (1,042,301 bytes)
  - <https://huggingface.co/openai-community/gpt2/resolve/main/merges.txt> (456,318 bytes)
- These are the Hugging Face renderings of OpenAI's original GPT-2 release files
  `encoder.json` (→ `vocab.json`) and `vocab.bpe` (→ `merges.txt`) from
  <https://github.com/openai/gpt-2> (`download_model.py`).
- SHA-256 (also in `gpt2/SHA256SUMS`, which CI checks):

  ```text
  196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783  vocab.json
  1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5  merges.txt
  ```

- `testdata/.gitattributes` marks `gpt2/**` as `-text`, so Git never converts line endings and the
  checksums hold on every platform.

### Licence

- The Hugging Face model card for `openai-community/gpt2` declares `license: mit`.
- OpenAI's `openai/gpt-2` repository is under a "Modified MIT License" (Copyright (c) 2019 OpenAI):
  the standard MIT permission and warranty text, plus a preamble that OpenAI claims no ownership of
  content created with GPT-2 and asks that it be used responsibly and labelled as GPT-2 output. The
  MIT condition is that the copyright and permission notice be included with copies or substantial
  portions of the software, so the licence is copied verbatim to `gpt2/LICENSE` (fetched 2026-12-24
  from <https://raw.githubusercontent.com/openai/gpt-2/master/LICENSE>).
- Both licences permit redistributing these files as test data. If the repository owner prefers not
  to vendor them, delete them and let CI download the two URLs above and verify `SHA256SUMS`
  instead.

## Not committed (gitignored, optional)

- `corpus/` — benchmark corpora (TinyShakespeare, TinyStories validation split). Download commands
  are in the crate README, §8. No test depends on them.
