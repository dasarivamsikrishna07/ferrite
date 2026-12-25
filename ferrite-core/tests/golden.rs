//! Every op against PyTorch: replay each reference/golden/*.safetensors case (format in
//! reference/GOLDEN_FORMAT.md), compare the forward output and every input gradient.
//!
//! The set of cases is pinned by reference/golden/MANIFEST.txt (written by make_golden.py): the
//! test fails if the directory or manifest is missing, if a listed case is missing or did not run,
//! or if a file is present that the manifest does not list. It never passes by checking nothing.
//!
//! With the `cuda` feature the same cases run a second time with every input on the GPU
//! (`all_ops_match_pytorch_on_gpu`), against the same PyTorch values and tolerances; the ops that
//! have no GPU implementation (`max_dim`, `index_select`, `gather`) are listed as skipped there.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use ferrite_core::safetensors::SafeTensors;
use ferrite_core::{Device, Tensor};
use serde_json::Value;

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../reference/golden")
}

struct Tol {
    atol: f32,
    rtol: f32,
}

fn tolerance(st: &SafeTensors, tensor: &str) -> Tol {
    let file = Tol {
        atol: st
            .metadata
            .get("atol")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1e-5),
        rtol: st
            .metadata
            .get("rtol")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1e-4),
    };
    let per: Option<Value> = st
        .metadata
        .get("tolerances")
        .and_then(|s| serde_json::from_str(s).ok());
    match per.as_ref().and_then(|v| v.get(tensor)) {
        Some(t) => Tol {
            atol: t["atol"].as_f64().map_or(file.atol, |x| x as f32),
            rtol: t["rtol"].as_f64().map_or(file.rtol, |x| x as f32),
        },
        None => file,
    }
}

fn compare(case: &str, what: &str, got: &[f32], want: &[f32], tol: &Tol) -> f32 {
    assert_eq!(
        got.len(),
        want.len(),
        "{case}/{what}: length {} vs {}",
        got.len(),
        want.len()
    );
    let mut worst = 0.0f32;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs();
        let allowed = tol.atol + tol.rtol * w.abs();
        assert!(
            err <= allowed,
            "{case}/{what}[{i}]: ferrite {g} vs torch {w} (err {err:e} > {allowed:e})"
        );
        worst = worst.max(err / allowed);
    }
    worst
}

fn ints(st: &SafeTensors, name: &str) -> Vec<usize> {
    st.values(name)
        .unwrap()
        .iter()
        .map(|&x| x as usize)
        .collect()
}

/// Ops whose golden cases run only on the CPU (no GPU implementation yet).
const CPU_ONLY_OPS: &[&str] = &["max_dim", "index_select", "gather"];

/// Run one case with its inputs on `device`. Returns the inputs that should receive gradients
/// plus the output.
fn run(
    op: &str,
    params: &Value,
    st: &SafeTensors,
    device: Device,
) -> (Vec<(String, Tensor)>, Tensor) {
    let leaf = |n: &str| {
        let t = st
            .tensor(n)
            .unwrap_or_else(|| panic!("missing {n}"))
            .requires_grad();
        t.move_to(device);
        t
    };
    let usize_vec = |k: &str| -> Vec<usize> {
        params[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let p = |k: &str| params[k].as_u64().unwrap() as usize;
    match op {
        "add" | "sub" | "mul" | "div" | "matmul" | "matmul_t" => {
            let (a, b) = (leaf("in0"), leaf("in1"));
            let out = match op {
                "add" => a.add(&b),
                "sub" => a.sub(&b),
                "mul" => a.mul(&b),
                "div" => a.div(&b),
                "matmul_t" => a.matmul_t(&b),
                _ => a.matmul(&b),
            };
            (vec![("in0".into(), a), ("in1".into(), b)], out)
        }
        "sum_dim" | "mean_dim" | "max_dim" => {
            let a = leaf("in0");
            let (dim, keep) = (p("dim"), params["keepdim"].as_bool().unwrap());
            let out = match op {
                "sum_dim" => a.sum_dim(dim, keep),
                "mean_dim" => a.mean_dim(dim, keep),
                _ => a.max_dim(dim, keep),
            };
            (vec![("in0".into(), a)], out)
        }
        "exp" | "log" | "relu" | "sigmoid" | "tanh" | "neg" | "sqrt" => {
            let a = leaf("in0");
            let out = match op {
                "exp" => a.exp(),
                "log" => a.log(),
                "relu" => a.relu(),
                "sigmoid" => a.sigmoid(),
                "tanh" => a.tanh(),
                "neg" => a.neg(),
                _ => a.sqrt(),
            };
            (vec![("in0".into(), a)], out)
        }
        "concat" => {
            let parts: Vec<(String, Tensor)> = (0..p("n_inputs"))
                .map(|i| (format!("in{i}"), leaf(&format!("in{i}"))))
                .collect();
            let refs: Vec<&Tensor> = parts.iter().map(|(_, t)| t).collect();
            let out = Tensor::concat(&refs, p("dim"));
            (parts, out)
        }
        "index_select" | "gather" => {
            let a = leaf("in0");
            let index = ints(st, "in1");
            let out = if op == "gather" {
                let shape = st.tensor("in1").unwrap().shape().to_vec();
                a.gather(p("dim"), &index, &shape)
            } else {
                a.index_select(p("dim"), &index)
            };
            (vec![("in0".into(), a)], out)
        }
        "transpose" | "reshape" | "sum" | "mean" | "softmax" | "gelu" | "silu" | "rope"
        | "repeat_interleave" => {
            let a = leaf("in0");
            let out = match op {
                "transpose" => a.transpose(p("dim0"), p("dim1")),
                "reshape" => a.reshape(&usize_vec("shape")),
                "sum" => a.sum(),
                "mean" => a.mean(),
                "softmax" => a.softmax(),
                "silu" => a.silu(),
                "rope" => a.rope(params["base"].as_f64().unwrap() as f32, p("pos0")),
                "repeat_interleave" => a.repeat_interleave(p("dim"), p("reps")),
                _ => a.gelu(),
            };
            (vec![("in0".into(), a)], out)
        }
        "rmsnorm" => {
            let (x, w) = (leaf("in0"), leaf("in1"));
            let eps = params["eps"].as_f64().unwrap_or(1e-5) as f32;
            let out = x.rmsnorm(&w, eps);
            (vec![("in0".into(), x), ("in1".into(), w)], out)
        }
        "gqa_attention" => {
            // q [B,H,T,D], k/v [B,KV,T,D]: RoPE on q and k, kv heads repeated, causal attention
            let (q, k, v) = (leaf("in0"), leaf("in1"), leaf("in2"));
            let (h, kv) = (q.shape()[1], k.shape()[1]);
            let d = *q.shape().last().unwrap() as f32;
            let base = params["base"].as_f64().unwrap() as f32;
            let out = q
                .rope(base, 0)
                .matmul(&k.rope(base, 0).repeat_interleave(1, h / kv).transpose(2, 3))
                .causal_softmax(1.0 / d.sqrt())
                .matmul(&v.repeat_interleave(1, h / kv));
            (
                vec![("in0".into(), q), ("in1".into(), k), ("in2".into(), v)],
                out,
            )
        }
        "layernorm" => {
            let (x, w, b) = (leaf("in0"), leaf("in1"), leaf("in2"));
            let eps = params["eps"].as_f64().unwrap_or(1e-5) as f32;
            let out = x.layernorm(&w, &b, eps);
            (
                vec![("in0".into(), x), ("in1".into(), w), ("in2".into(), b)],
                out,
            )
        }
        "embedding" => {
            let ids_t = st.tensor("in0").unwrap();
            let table = leaf("in1");
            let out = table.embedding(&ints(st, "in0"), ids_t.shape());
            (vec![("in1".into(), table)], out)
        }
        "cross_entropy" => {
            let logits = leaf("in0");
            let out = logits.cross_entropy(&ints(st, "in1"));
            (vec![("in0".into(), logits)], out)
        }
        "cross_entropy_masked" => {
            // the file stores PyTorch's signed ignore_index (-100); ferrite takes any usize sentinel
            let ignore = params["ignore_index"].as_i64().unwrap();
            let targets: Vec<usize> = st
                .values("in1")
                .unwrap()
                .iter()
                .map(|&x| {
                    if x as i64 == ignore {
                        usize::MAX
                    } else {
                        x as usize
                    }
                })
                .collect();
            let logits = leaf("in0");
            let out = logits.cross_entropy_masked(&targets, usize::MAX);
            (vec![("in0".into(), logits)], out)
        }
        "causal_attention" => {
            let (q, k, v) = (leaf("in0"), leaf("in1"), leaf("in2"));
            let d = *q.shape().last().unwrap() as f32;
            let out = q
                .matmul(&k.transpose(2, 3))
                .causal_softmax(1.0 / d.sqrt())
                .matmul(&v);
            (
                vec![("in0".into(), q), ("in1".into(), k), ("in2".into(), v)],
                out,
            )
        }
        other => panic!("unknown op {other}"),
    }
}

/// Files in the golden directory that are not op cases (no `op` metadata) and are checked
/// elsewhere: gpt2_124m_logits (make_gpt2_logits.py) by ferrite-nn/tests/gpt2_weights.rs.
const NON_OP_FILES: &[&str] = &["gpt2_124m_logits"];

/// Whole-model cases, listed in the manifest but run by ferrite-nn/tests/gpt.rs.
fn is_model_case(op: &str) -> bool {
    op.starts_with("gpt_") || op.starts_with("llama_")
}

/// MANIFEST.txt: `<case> <op>` per line, `#` comments.
fn manifest() -> BTreeMap<String, String> {
    let path = golden_dir().join("MANIFEST.txt");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}. The golden files and their manifest are committed; regenerate with \
             reference/make_golden.py",
            path.display()
        )
    });
    let mut cases = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(case), Some(op), None) = (parts.next(), parts.next(), parts.next()) else {
            panic!(
                "MANIFEST.txt line {}: expected `<case> <op>`, got {line:?}",
                i + 1
            );
        };
        assert!(
            cases.insert(case.to_string(), op.to_string()).is_none(),
            "MANIFEST.txt lists {case} twice"
        );
    }
    assert!(!cases.is_empty(), "MANIFEST.txt lists no cases");
    cases
}

#[test]
fn all_ops_match_pytorch() {
    check_all(Device::Cpu);
}

#[cfg(feature = "cuda")]
#[test]
fn all_ops_match_pytorch_on_gpu() {
    check_all(Device::Cuda(0));
}

fn check_all(device: Device) {
    let dir = golden_dir();
    let entries = std::fs::read_dir(&dir).unwrap_or_else(|e| {
        panic!(
            "golden directory {} is unreadable ({e}); it is committed, regenerate it with \
             reference/make_golden.py",
            dir.display()
        )
    });
    let listed = manifest();
    let runs_here = |op: &str| device == Device::Cpu || !CPU_ONLY_OPS.contains(&op);
    let expected: BTreeSet<&str> = listed
        .iter()
        .filter(|(_, op)| !is_model_case(op) && runs_here(op.as_str()))
        .map(|(case, _)| case.as_str())
        .collect();
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    files.sort();
    let mut ran = BTreeSet::new();
    let mut skipped = Vec::new();
    for path in files {
        let st = SafeTensors::load(&path)
            .unwrap_or_else(|e| panic!("{}: cannot load: {e}", path.display()));
        let case = path.file_stem().unwrap().to_string_lossy().to_string();
        let op = st.metadata.get("op").cloned().unwrap_or_default();
        if op.is_empty() {
            assert!(
                NON_OP_FILES.contains(&case.as_str()),
                "{case}: golden file without an `op` that no test knows about"
            );
            skipped.push(format!("{case} (no op; ferrite-nn/tests/gpt2_weights.rs)"));
            continue;
        }
        match listed.get(&case) {
            Some(want) => assert_eq!(want, &op, "{case}: op differs from MANIFEST.txt"),
            None => panic!("{case}: not in MANIFEST.txt (stale file? regenerate the goldens)"),
        }
        if is_model_case(&op) {
            skipped.push(format!("{case} ({op}; ferrite-nn/tests/gpt.rs)"));
            continue;
        }
        if !runs_here(op.as_str()) {
            skipped.push(format!("{case} ({op} has no GPU implementation)"));
            continue;
        }
        let params: Value = st
            .metadata
            .get("params")
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or(Value::Null);
        let (inputs, out) = run(&op, &params, &st, device);
        assert_eq!(out.device(), device, "{case}: output on the wrong device");
        let w_out = compare(
            &case,
            "out",
            &out.to_vec(),
            st.values("out").unwrap(),
            &tolerance(&st, "out"),
        );
        out.backward_with(st.values("grad_out").unwrap());
        let mut w_grad = 0.0f32;
        for (name, t) in &inputs {
            let gname = format!("grad_{name}");
            let want = st
                .values(&gname)
                .unwrap_or_else(|| panic!("{case}: golden file has no {gname}"));
            let got = t
                .grad()
                .unwrap_or_else(|| panic!("{case}: no gradient for {name}"));
            w_grad = w_grad.max(compare(&case, &gname, &got, want, &tolerance(&st, &gname)));
        }
        eprintln!(
            "{case:>32}  ok on {device}  (worst error / allowed: out {w_out:.2}, grads {w_grad:.2})"
        );
        ran.insert(case);
    }
    for s in &skipped {
        eprintln!("{s:>32}  skipped here");
    }
    let ran: BTreeSet<&str> = ran.iter().map(String::as_str).collect();
    let missing: Vec<&&str> = expected.difference(&ran).collect();
    assert!(
        missing.is_empty(),
        "golden cases listed in MANIFEST.txt that did not run (file missing?): {missing:?}"
    );
    assert_eq!(ran, expected);
    eprintln!(
        "{} golden cases matched PyTorch on {device} (all {} op cases in MANIFEST.txt that run there)",
        ran.len(),
        expected.len()
    );
}
