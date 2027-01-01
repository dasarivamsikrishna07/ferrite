"""Stdlib tests for the release pipeline helpers: python -m unittest discover -s ember/release/tests"""

import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import export  # noqa: E402
import report  # noqa: E402

# the form ferrite-train writes (empty = preset default), as in the real Ember checkpoint
CONF = ("n_layer=2\nn_head=2\nn_kv_head=1\nn_embd=8\nctx_len=16\nllama=true\nnorm=\npos=\nmlp=\n"
        "bias=\nmlp_hidden=0\n")


def write_safetensors(path, tensors: dict, metadata: dict):
    header, off, blobs = {}, 0, []
    for name, shape in tensors.items():
        n = 1
        for d in shape:
            n *= d
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [off, off + 4 * n]}
        blobs.append(struct.pack(f"<{n}f", *([0.5] * n)))
        off += 4 * n
    header["__metadata__"] = metadata
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(len(h).to_bytes(8, "little") + h + b"".join(blobs))


def ckpt_meta(**extra):
    return {"ferrite_train.model": CONF, "ferrite_train.vocab_size": "32",
            "ferrite_train.step": "2280", "ferrite_train.val_loss": "1.5224",
            "ferrite_train.tokenizer_sha256": "ab" * 32, **extra}


def shard(i, n, comp, new_tokens=10, secs=5.0, model=None):
    return {"shard": i, "n_shards": n, "completions": comp, "meta": {
        "model": model or {"kind": "ferrite", "params": 100},
        "generation": {"decoding": "greedy", "batch": 8},
        "timing": {"seconds": secs, "load_seconds": 1.0, "prompt_tokens": 3,
                   "new_tokens": new_tokens, "new_tokens_per_s": new_tokens / secs,
                   "problems": 1}}}


class ShardTests(unittest.TestCase):
    def test_parse_shards(self):
        self.assertEqual(report.parse_shards("humaneval=6,mbpp=10,other=3", ["humaneval", "mbpp"]),
                         {"humaneval": 6, "mbpp": 10})
        self.assertEqual(report.parse_shards("", ["mbpp"]), {"mbpp": 1})
        with self.assertRaises(ValueError):
            report.parse_shards("mbpp=0", ["mbpp"])
        with self.assertRaises(ValueError):
            report.parse_shards("mbpp", ["mbpp"])

    def test_shards_partition_the_problems(self):
        rows = list(range(257))
        for n in (1, 4, 10):
            got = sorted(x for i in range(n) for x in report.shard_rows(rows, i, n))
            self.assertEqual(got, rows)
        with self.assertRaises(ValueError):
            report.shard_rows(rows, 3, 3)

    def test_merge_shards(self):
        rs = [shard(1, 2, '{"task_id": "b"}', 20, 8.0), shard(0, 2, '{"task_id": "a"}\n', 10, 5.0)]
        comp, meta = report.merge_shards(rs)
        self.assertEqual(comp, '{"task_id": "a"}\n{"task_id": "b"}\n')
        t = meta["timing"]
        self.assertEqual((t["seconds"], t["shard_seconds_sum"], t["new_tokens"]), (8.0, 13.0, 30))
        self.assertEqual(t["problems"], 2)
        self.assertIn("2 containers", meta["generation"]["sharding"])

    def test_merge_rejects_missing_or_inconsistent_shards(self):
        with self.assertRaises(ValueError):
            report.merge_shards([shard(0, 3, ""), shard(2, 3, "")])
        with self.assertRaises(ValueError):
            report.merge_shards([shard(0, 2, ""), shard(1, 2, "", model={"kind": "other"})])


def fake_run(final=False):
    shards = {("humaneval", "f32"): [shard(0, 1, '{"task_id": "HumanEval/0"}\n')]}
    scores = [{"run_id": "r", "bench": "humaneval", "weights": "f32",
               "scores": {"pass@1": 0.0122, "n_problems_scored": 164, "n_problems_in_dataset": 164,
                          "status_counts": {"passed": 2, "failed": 100, "error": 62}},
               "finish_reasons": {"stop_sequence": 164},
               "execution": {"seconds": 12.0, "timeout_s": 20.0, "container_isolation": "blocked"},
               "dataset": {"revision": "7dce", "problems_sha256": "fc9c"},
               "model": {"params": 88099584, "config": "Config {..}"}}]
    ppls = [{"weights": w, "ppl": p, "nll": 1.5, "scored_tokens": 4096, "window": 1024,
             "seconds": 10.0, "threads": 4} for w, p in (("f32", 4.5), ("int4", 4.7))]
    bench = {"decode": [{"weights": "f32", "decode_tokens_per_s": 17.8, "prefill_ms": 50.0,
                         "prompt_tokens": 32, "new_tokens": 128, "batch": 1, "repeats": 3,
                         "threads": 4}], "speculative": None, "machine": {"cpu_model": "x"}}
    prep = {"source": {"path": "/ember-100m-main/best.safetensors", "sha256": "c24f" + "0" * 60},
            "metadata": ckpt_meta(), "files": {"f32": {"bytes": 352 << 20}}, "seconds": 30.0,
            "machine": {"commit": "40e4dbe"}}
    settings = {"ppl_tokens": 4096, "data": "ds", "bench_tokens": 128, "bench_repeats": 3,
                "final": final}
    return report.summarize(label="step 2280", prep=prep, shards=shards, scores=scores, ppls=ppls,
                            bench=bench, draft="", calls=[{"usd": 0.1}, {"usd": 0.05}],
                            wall_s=600.0, gen_wall_s=400.0, settings=settings)


class SummaryTests(unittest.TestCase):
    def test_summary_fields(self):
        s = fake_run()
        self.assertEqual(s["schema"], report.SCHEMA)
        self.assertFalse(s["final"])
        self.assertEqual(s["checkpoint"]["step"], 2280)
        self.assertAlmostEqual(s["checkpoint"]["val_loss_at_save"], 1.5224)
        self.assertEqual(s["benchmarks"]["humaneval"]["f32"]["passed"], 2)
        self.assertEqual(s["perplexity"]["int4"]["ppl"], 4.7)
        self.assertIn("skipped", s["speculative"])
        self.assertAlmostEqual(s["cost"]["usd_estimated"], 0.15)
        json.dumps(s)  # serialisable

    def test_markdown_warns_unless_final(self):
        md = report.to_markdown(fake_run())
        self.assertIn("Not the final model", md)
        self.assertIn("**1.22%**", md)
        self.assertIn("2 / 164", md)
        self.assertIn("| int4 |", md)
        self.assertNotIn("Not the final model", report.to_markdown(fake_run(final=True)))
        self.assertIn("almost empty", md)  # 10 new tokens over 164 problems
        self.assertIn("stop_sequence 164", md)

    def test_run_id_and_slug(self):
        self.assertEqual(report.slug("Step 2280 (mid-training, NOT final)"),
                         "step-2280-mid-training-not-final")
        self.assertEqual(report.run_id("s 1", "mbpp", "int4"), "ember-s-1-int4-greedy-mbpp")


CARD = "---\nlicense: other\n---\n# Ember\n"


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = pathlib.Path(self.tmp.name)
        self.d = d
        self.ckpt = d / "best.safetensors"
        write_safetensors(self.ckpt, {"wte.w": [32, 8], "ln.w": [8]}, ckpt_meta())
        self.q4 = d / "q4.safetensors"
        write_safetensors(self.q4, {"wte.q": [4]}, {"format": "ferrite-quant"})
        self.tok = d / "tokenizer.json"
        self.tok.write_text(json.dumps({"format": "ferrite-tok", "version": 1}))
        self.card = d / "card.md"
        self.card.write_text(CARD)

    def tearDown(self):
        self.tmp.cleanup()

    def test_resolved_shape_matches_ember(self):
        spec = export.parse_conf("n_layer=12\nn_head=12\nn_kv_head=4\nn_embd=768\nctx_len=1024\n"
                                 "llama=true\nnorm=\npos=\nmlp=\nbias=\nmlp_hidden=0\n")
        s = export.resolved_shape(spec)
        self.assertEqual((s["mlp_hidden"], s["head_dim"], s["n_kv_head"]), (2048, 64, 4))
        # 88,099,584 = embedding + 12 x (q, k, v, proj, 3 SwiGLU matrices, 2 norms) + final norm
        c, kv, h = 768, 4 * 64, s["mlp_hidden"]
        per_layer = c * c + 2 * c * kv + c * c + 3 * c * h + 2 * c
        self.assertEqual(16384 * c + 12 * per_layer + c, 88_099_584)

    def test_parse_conf(self):
        c = export.parse_conf('a = 1\nb = 2.5\nc = true\nd = "def"\n# x = 9\ne = cuda  # dev\n')
        self.assertEqual(c, {"a": 1, "b": 2.5, "c": True, "d": "def", "e": "cuda"})

    def test_build_folder(self):
        out = self.d / "out"
        conf = self.d / "run.conf"
        conf.write_text("steps = 9540\nlr = 6e-4\ndevice = cuda\n")
        res = export.build(str(self.ckpt), str(self.tok), str(self.card), str(out),
                           int4=str(self.q4), train_config=str(conf))
        names = sorted(p.name for p in out.iterdir())
        self.assertEqual(names, ["README.md", "SHA256SUMS", "config.json",
                                 "model-int4.safetensors", "model.safetensors", "tokenizer.json"])
        cfg = json.loads((out / "config.json").read_text())
        self.assertEqual((cfg["n_layer"], cfg["vocab_size"], cfg["num_parameters"]),
                         (2, 32, 32 * 8 + 8))
        self.assertTrue(cfg["llama"])
        self.assertEqual((cfg["norm"], cfg["pos"], cfg["mlp"], cfg["bias"]),
                         ("rmsnorm", "rope", "swiglu", False))
        self.assertEqual((cfg["mlp_hidden"], cfg["head_dim"]), (24, 4))  # 8 * round(8 / 3)
        self.assertEqual(cfg["training"]["step"], 2280)
        self.assertEqual(cfg["training"]["config"]["steps"], 9540)
        self.assertNotIn("device", cfg["training"]["config"])
        self.assertEqual(cfg["source_checkpoint_sha256"], export.sha256(self.ckpt))
        sums = (out / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(sums), 5)
        self.assertIn(f"{export.sha256(self.ckpt)}  model.safetensors", sums)
        self.assertEqual(export.upload_blockers(res),
                         ["no --results: the card's numbers would have no results file behind them"])

    def test_refuses_nonempty_out_and_foreign_force(self):
        out = self.d / "out"
        out.mkdir()
        (out / "precious.txt").write_text("x")
        with self.assertRaises(SystemExit):
            export.build(str(self.ckpt), str(self.tok), str(self.card), str(out))
        with self.assertRaises(SystemExit):
            export.build(str(self.ckpt), str(self.tok), str(self.card), str(out), force=True)
        self.assertTrue((out / "precious.txt").exists())

    def test_rejects_bad_inputs(self):
        with self.assertRaises(SystemExit):  # an f32 file passed as the INT4 model
            export.build(str(self.ckpt), str(self.tok), str(self.card), str(self.d / "o1"),
                         int4=str(self.ckpt))
        self.assertFalse((self.d / "o1").exists())  # nothing half-written is left behind
        self.assertFalse((self.d / "o1.partial").exists())
        bad = self.d / "bad.safetensors"
        write_safetensors(bad, {"w": [2]}, {})
        with self.assertRaises(ValueError):
            export.build(str(bad), str(self.tok), str(self.card), str(self.d / "o2"))

    def test_results_must_match_and_be_final_to_upload(self):
        rdir = self.d / "res"
        rdir.mkdir()
        s = fake_run()
        (rdir / "summary.md").write_text("x")
        (rdir / "summary.json").write_text(json.dumps(s))
        with self.assertRaises(SystemExit):  # results for another checkpoint
            export.build(str(self.ckpt), str(self.tok), str(self.card), str(self.d / "o"),
                         results=str(rdir))
        s["checkpoint"]["sha256"] = export.sha256(self.ckpt)
        (rdir / "summary.json").write_text(json.dumps(s))
        res = export.build(str(self.ckpt), str(self.tok), str(self.card), str(self.d / "o"),
                           results=str(rdir), force=True)
        self.assertEqual(len(export.upload_blockers(res)), 1)
        self.assertIn("not marked final", export.upload_blockers(res)[0])

    def test_card_problems(self):
        self.assertEqual(export.card_problems(CARD), [])
        self.assertEqual(export.card_problems(CARD + "pass@1 {{HUMANEVAL_PASS1}}"),
                         ["placeholder {{HUMANEVAL_PASS1}}"])
        self.assertEqual(len(export.card_problems("# no front matter")), 1)

    def test_main_without_upload_touches_no_network(self):
        out = self.d / "m"
        rc = export.main(["--ckpt", str(self.ckpt), "--tokenizer", str(self.tok), "--card",
                          str(self.card), "--out", str(out)])
        self.assertEqual(rc, 0)
        rc = export.main(["--ckpt", str(self.ckpt), "--tokenizer", str(self.tok), "--card",
                          str(self.card), "--out", str(out), "--force", "--upload",
                          "--repo-id", "u/x"])
        self.assertEqual(rc, 2)  # blocked: no final results

    def test_read_token_env_file_format(self):
        env = self.d / ".env"
        env.write_text("OTHER=1\nHF_TOKEN = hf_abc\n")
        old = os.environ.pop("HF_TOKEN", None)
        try:
            self.assertEqual(export.read_token(str(env)), "hf_abc")
        finally:
            if old is not None:
                os.environ["HF_TOKEN"] = old


if __name__ == "__main__":
    unittest.main()
