# Python code training data: options and decision

Research date: 2026-12-25. Sources are the Hugging Face dataset cards and file listings, plus the SmolLM blog. Nothing was downloaded during the research.
Token counts marked *est.* are estimates, assuming about 3.5–4 bytes of Python per BPE token.

## Decision

| Use | Dataset | Files | Size | Why |
|---|---|---|---|---|
| CPU code model (5–10M params, 10–50M tokens) | `bigcode/the-stack-smol` | `data/python/data.json` only | 87 MB, *est.* 20–25M tokens | 10k real Python files from permissively licensed repos; each row records its licence, repo and path |
| Larger CPU run (optional) | `bigcode/the-stack-dedup` | `data/python/data-00000-of-00144.parquet` | ~205 MB | same terms as above; exact + near-dedup |
| Ember (100–125M params, 1–3B tokens, Kaggle T4) | `BEE-spoke-data/smollm-corpus-python` (python-edu with text) | 5–13 of 17 `data/train-*.parquet` shards | ~245 MB each, *est.* ~230M tokens each | Educational filtering: the SmolLM blog reports a model trained on it converges more than 3× faster than on unfiltered Python |
| Ember fallback | `bigcode/starcoderdata` | `python/train-000NN-of-00059.parquet` | ~390 MB each | official, PII-redacted, decontaminated |

A code model needs its own BPE tokenizer trained on code. The TinyStories tokenizer handles indentation and symbols badly.

## Datasets rejected, and why

- **`codeparrot/codeparrot-clean`**: no dataset licence stated, per-file licences include GPL/AGPL, and no PII handling.
- **`bigcode/the-stack-v2`** and official **`HuggingFaceTB/smollm-corpus` python-edu**: these contain IDs only. Getting the text needs a Software Heritage S3 fetch, and bulk download needs an agreement with Software Heritage/INRIA.
- **`nampdn-ai/tiny-codes`**: synthetic and multi-language; it targets reasoning, not code generation.
- **`iamtarun/python_code_instructions_18k_alpaca`**: small, no stated licence, instruction format. It could serve later as a fine-tuning or evaluation set only.

## Obligations (the owner has to handle these personally)

1. Accept the BigCode Terms of Use on each dataset page (the-stack-smol, the-stack-dedup, starcoderdata), and the access conditions on `BEE-spoke-data/smollm-corpus-python`. Accepting shares the account's username and email with the dataset authors.
2. Use a Hugging Face **read** token. Keep it in the local `.env` or a Kaggle Secret, never in a notebook or a commit.
3. Respect the original code licences, including attribution. The per-file licence and repo metadata are kept with the data. Re-sync when upstream removal requests are applied.
4. Keep the data private: no public Kaggle dataset re-uploads. Any redistribution must carry the same terms.
5. Credit the source in any model card, for example: "trained on python-edu from HuggingFaceTB/smollm-corpus (ODC-By), derived from The Stack v2".
6. The Stack may contain emails or keys. Don't publish raw training samples, and filter generated output for secrets before release.

## Not verified

- The dataset-level licence field of the-stack-smol (README access returned 401).
- Python token counts for starcoderdata and the-stack-dedup.
- What the `raw/` folder of the BEE-spoke mirror contains.
