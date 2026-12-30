# Ember main corpus: starcoderdata Python → ember-code-16k shards (2.91B tokens)

Built 2026-12-30 on a Modal CPU container. Every number here comes from a log downloaded to
`C:\Users\dasari\audit\kaggle\databig\final\` (`modal_run2\`: `prep_stats.json`, `source_files.json`,
`decontamination.jsonl`, `manifest.json`, `logs\*.log`, `modal_build_stdout.log`). The pipeline is
[`pipeline/starcoder/run_ember_databig.py`](pipeline/starcoder/run_ember_databig.py) (the same
script also runs as a Kaggle kernel), and the Modal runner is
[`ember/data/modal_starcoder.py`](../../ember/data/modal_starcoder.py).

## Result

| | |
|---|---|
| Source | `bigcode/starcoderdata`, `python/`, revision `9fc30b578cedaec69e47302df72cf00feed7c8c4`. Files `train-00000` … `train-00010-of-00059.parquet` (**11 files, 4,318,800,880 bytes**). Each file's size and sha256 were checked against the Hub's LFS metadata while it streamed |
| Rows read | 2,398,869 files, 11,322,568,212 bytes of text |
| Kept | 2,296,057 files, 10,126,582,530 bytes (89.4% of the bytes) |
| Tokenizer | `ember-code-16k` (sha256 `0eee8445…dcd4`), the pilot's tokenizer, not retrained |
| **Train** | **2,910,738,080 tokens**, 2,284,750 files, 30 u16 shards of 100M tokens (the last one is 10,738,080) |
| **Val** | **14,579,194 tokens** (0.498% of all tokens), 11,307 files from 4,150 held-out repositories (of 828,548) |
| Tokens/byte | train 0.2880, val 0.2870 (the-stack-smol val: 0.2885). Each document's count includes its `<|endoftext|>` |
| Verified | `ferrite-train inspect`: "verified every shard and the tokenizer", in the scratch dir and again in the final dir |
| Stored | Modal volume `ember-data`: `/ember-starcoder-py-tok16k` (dataset) and `/ember-starcoder-py-tok16k-logs`. Private Kaggle dataset `vamsikrishna00007/ember-starcoder-py-tok16k` (see [Publishing](#publishing)) |
| Built with | `ferrite-train` from `main` at `96b95e9`, built for `x86-64-v2` |

Why 11 files and not 20: one parquet file holds about 0.92 GB of text after filtering. That is
2.7× its compressed size, against the ~1× the plan assumed. The run takes files in order until
10 GB of text survives filtering. That happened after 11 files, which gives about 2.9B tokens. All
20 approved files would have given about 5.3B tokens, well over the 2–3B target. The other 9 of the
20 approved files were never downloaded.

## Filter, decontaminate, dedupe

The thresholds are the ones in [`pipeline/prep_data.py`](pipeline/prep_data.py) (the-stack-smol).
Counts are taken after each step.

| Step | Files | Bytes | Dropped |
|---|---:|---:|---:|
| rows read | 2,398,869 | 11,322,568,212 | |
| strip a leading `<reponame>`/`<filename>`/`<gh_stars>` line | 2,398,869 | 11,279,722,768 | 0 (1,170,018 files had one) |
| CRLF/CR → LF | 2,398,869 | 11,264,543,153 | 0 |
| bytes ≥ 50 | 2,368,018 | 11,263,514,116 | 30,851 |
| bytes ≤ 100,000 | 2,363,547 | 10,353,638,523 | 4,471 |
| no NUL characters | 2,363,530 | 10,353,510,661 | 17 |
| no special-token strings | 2,363,371 | 10,351,998,103 | 159 |
| max line ≤ 1000 and mean line ≤ 100 | 2,363,247 | 10,350,725,156 | 124 |
| alphanumeric fraction ≥ 0.25 | 2,362,949 | 10,349,726,100 | 298 |
| non-ASCII ≤ 20% | 2,357,115 | 10,332,420,362 | 5,834 |
| not auto-generated (marker in the first 5 lines) | 2,297,819 | 10,131,189,338 | 59,296 |
| decontaminated (HumanEval + MBPP) | 2,297,474 | 10,129,662,485 | **345** |
| exact dedupe (sha256 of content) | 2,297,085 | 10,129,399,023 | 389 |
| near dedupe (MinHash, Jaccard ≥ 0.85) | 2,296,057 | 10,126,582,530 | 1,028 (20,162 LSH candidate pairs, 1,063 confirmed) |
| **train** | **2,284,750** | **10,075,927,138** | |
| **val** | **11,307** | **50,655,392** | 4,150 repositories, seed 1234 |

- **Metadata header.** In about half of the files (1,170,018), `content` starts with a starcoderdata metadata line made of `<reponame>`, `<filename>` and `<gh_stars>` tags. When a file starts with one of those tags, the script removes everything up to the first newline.
- **Near dedupe** uses the same parameters as the-stack-smol: 5-token shingles of `\w+|[^\w\s]`, 128 MinHash permutations mod 2^31−1 (seed 1234), and 16 bands × 8 rows, keeping the first file of each cluster. Two things differ, so that it scales to 2.3M files. Shingles are hashed with a rolling 64-bit hash of per-token crc32 values. Candidate pairs are confirmed with the Jaccard *estimated* from the 128 signature values, not the exact shingle-set Jaccard. starcoderdata is already near-deduplicated upstream (The Stack), which is why only 1,028 files were removed. The step took 8.3 s.
- **Split by repository** (`max_stars_repo_name`). Repositories are shuffled with `random.Random(1234)` and taken until val holds 0.5% of the bytes, so no repository is in both splits. Both text files keep source order; `ferrite-train`'s sampler draws random windows anyway.
- **Kept order and metadata.** `val_meta.jsonl` and `train_meta.jsonl.gz` hold each kept file's repo, path, id, stars and byte count. `train.txt` is 10,105,628,875 bytes (sha256 `1cfbcf2f…8b7d`) and `val.txt` is 50,802,370 bytes (sha256 `39513d68…e959`); both are recorded in `manifest.json`. `val.txt` came out byte-identical in both Modal runs.

## Decontamination

Benchmarks are taken at the revisions in [eval.md](eval.md): HumanEval `openai/openai_humaneval@7dce6050`
(164 problems, parquet sha256 `2f2871a1…dfcfb6`) and MBPP sanitized test
`google-research-datasets/mbpp@4bb6404f` (257 problems, sha256 `e9e9efa2…e15850`).

**Rules.** A file is removed if any of these holds:

1. **13-gram overlap.** Tokens are `\w+|[^\w\s]`. The n-grams come from HumanEval prompt + canonical solution, and from MBPP prompt, code and test asserts. A file is removed when it shares at least max(3, min(20, 20% of the problem's n-grams)) distinct n-grams with one problem.
2. **Exact HumanEval match.** `def <entry_point>(` appears, and the first docstring line, with whitespace collapsed, is in the file.
3. **Exact MBPP match.** The prompt sentence or the first test assert, with whitespace collapsed, is in the file (needles of 20+ characters). Or the solution's `def <name>(` appears together with the prompt.

Before matching, n-grams that are not evidence of a copy are dropped:

- **Too few words.** 22,307 of 50,696 n-grams have fewer than 3 distinct word tokens of 2+ characters, for example `[1, 2, 3, 4, 5, 6]` and `'a', 'b', 'c'`.
- **Generic code.** 21 more appear in 2 or more of the 10,000 random GitHub files of the-stack-smol, for example `key = lambda x : x [ 1 ] , reverse = True` and `for i in range ( n ) : for j in range (`.

That leaves 28,368 n-grams and 932 exact rules.

The rules were tuned on an offline dry run over the-stack-smol (Kaggle kernel
`ember-data-big-dry`). "Any single 13-gram" removed 232 of 9,389 files there (2.5%), and the top
matches were list literals and loop headers. After the word rule and the background filter, the
per-problem threshold left 1 file: a LeetCode solution of "find k pairs with smallest sums",
matching 21 of the 94 n-grams of Mbpp/408.

**Result on starcoderdata: 345 files removed (1,526,853 bytes, 0.015% of the bytes), covering 49 of the 421 problems.**
All 345 hit the 13-gram rule first; the exact rules are checked only after it. Problems with the
most hits: HumanEval/19 92, Mbpp/296 31, Mbpp/101 31, Mbpp/239 26, HumanEval/105 23, Mbpp/420 21,
Mbpp/102 20, Mbpp/84 15, Mbpp/166 14. Every removal is listed in `decontamination.jsonl` (repo, path,
problem, matched n-gram count). Examples:

- **True copies.** `LaudateCorpus1/code-align-evals-data` `alignment/bad_contexts/bad_solutions/bf.py` (HumanEval/148, 180 of 245 n-grams). `mxl1n/CodeGen` `data/transcoder_evaluation_gfg/python/FIND_SUM_EVEN_FACTORS_NUMBER.py` (Mbpp/453, 65 of 71). `beckswu/Leetcode` `Heap/373. Find K Pairs with Smallest Sums.py` (Mbpp/408, 74 of 94).
- **Over-removal (kept as a conservative choice).** The HumanEval/19 hits are mostly files with a `'zero', 'one', 'two', …` word list, for example `Vedakeerthi/Python-programs` `NUMBER TO WORDS.py` (21 of 148). The HumanEval/105 hits are `"One", "Two", "Three"` lists. Many Mbpp/101 and Mbpp/296 hits are textbook bubble and selection sorts. Those are not benchmark copies, but they cost only about 1.5 MB in total.

## Publishing

`publish` in `ember/data/modal_starcoder.py` runs `kaggle datasets create` (private) from inside
Modal with the Modal Secret `kaggle`. It writes `dataset-metadata.json` into the volume directory,
and the description holds the source revision and the 11 file names with their sha256.
The dataset `vamsikrishna00007/ember-starcoder-py-tok16k` was created on 2026-12-30. Its status is
`ready`, its metadata says `isPrivate: true`, it holds 5,937,296,910 bytes, and an unauthenticated
API request for it returns 403. A Kaggle kernel can mount it and point `ferrite-train train` at the
mounted directory. A Modal run reads `/data/ember-starcoder-py-tok16k` directly.

## Compute used

| Where | What | Time |
|---|---|---|
| Modal, CPU 8 cores / 32 GiB | build run 1: everything up to tokenize worked; `ferrite-train` then died with SIGILL (it was built with `target-cpu=native` from `.cargo/config.toml` on a different image-builder CPU) | 689 s wall, ledger $0.1212 |
| Modal, CPU 8 cores / 32 GiB | build run 2 (`x86-64-v2` build): pipeline 1,018 s. Download + filter of 11 files ≈ 50–62 s each with 4 s downloads; tokenize 100.9 s at 100.71 MB/s; inspect 54 s | 1,027 s wall, ledger $0.1806 |
| Modal, CPU 2 cores / 4 GiB | publish (5.9 GB upload to Kaggle) | 505 s wall, ledger $0.0177 |
| Kaggle CPU | `ember-data-big` v1–v10: secret checks (v10 was the pipeline, which stopped at the secret), each finishing within minutes. `ember-data-big-dry` v1–v3: dry runs on the-stack-smol, script totals 150 s, 107 s and 96 s | |

**Billed by Modal** (`modal billing report --for today`, saved as `final\modal_billing_2026-12-30.json`):
**$0.5499** for the `ember-data-starcoder` apps. That is build run 1 $0.1227, build run 2 $0.1845, an
image build for a launch Modal refused (an `ephemeral_disk` request below its 512 GiB minimum)
$0.0025, and publish $0.2402. $0.2226 of the publish cost is network egress for the upload, which the
ledger's CPU+memory estimate does not include.

The Kaggle route did not work: a CLI-pushed kernel version gets HTTP 400 from Kaggle's
user-secrets service, even with `HF_TOKEN` attached in the UI. So the gated download ran on Modal
instead, with the token in the Modal Secret `hf`. The token was never printed or written to a file.

## What this gives Ember

2.91B training tokens: about 20 tokens per parameter for a ~145M model, or 29 for a 100M model, in
one epoch with no repetition. That is about 180× the-stack-smol's 16.2M tokens. There are 48 more
python files at the same revision (about 0.26B tokens each after filtering, at the measured rate),
and 9 of the 20 approved files are still unused.
