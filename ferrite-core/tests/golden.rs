//! Every op against PyTorch: replay each reference/golden/*.safetensors case (format in
//! reference/GOLDEN_FORMAT.md), compare the forward output and every input gradient.

use std::path::PathBuf;

use ferrite_core::Tensor;
use ferrite_core::safetensors::SafeTensors;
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

/// Run one case. Returns the inputs that should receive gradients plus the output.
fn run(op: &str, params: &Value, st: &SafeTensors) -> (Vec<(String, Tensor)>, Tensor) {
    let leaf = |n: &str| {
        st.tensor(n)
            .unwrap_or_else(|| panic!("missing {n}"))
            .requires_grad()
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
        "add" | "mul" | "matmul" => {
            let (a, b) = (leaf("in0"), leaf("in1"));
            let out = match op {
                "add" => a.add(&b),
                "mul" => a.mul(&b),
                _ => a.matmul(&b),
            };
            (vec![("in0".into(), a), ("in1".into(), b)], out)
        }
        "transpose" | "reshape" | "sum" | "mean" | "softmax" | "gelu" => {
            let a = leaf("in0");
            let out = match op {
                "transpose" => a.transpose(p("dim0"), p("dim1")),
                "reshape" => a.reshape(&usize_vec("shape")),
                "sum" => a.sum(),
                "mean" => a.mean(),
                "softmax" => a.softmax(),
                _ => a.gelu(),
            };
            (vec![("in0".into(), a)], out)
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

#[test]
fn all_ops_match_pytorch() {
    let dir = golden_dir();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        eprintln!(
            "SKIP: {} not generated yet (run reference/make_golden.py)",
            dir.display()
        );
        return;
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    files.sort();
    let mut checked = 0;
    for path in files {
        let st = SafeTensors::load(&path).unwrap();
        let case = path.file_stem().unwrap().to_string_lossy().to_string();
        let op = st.metadata.get("op").cloned().unwrap_or_default();
        if op.is_empty() || op.starts_with("gpt_") {
            // whole-model cases: gpt_* in ferrite-nn/tests/gpt.rs, and files with no op
            // (gpt2_124m_logits, made by make_gpt2_logits.py) in ferrite-nn/tests/gpt2_weights.rs
            continue;
        }
        let params: Value = st
            .metadata
            .get("params")
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or(Value::Null);
        let (inputs, out) = run(&op, &params, &st);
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
            let Some(want) = st.values(&gname) else {
                continue;
            };
            let got = t
                .grad()
                .unwrap_or_else(|| panic!("{case}: no gradient for {name}"));
            w_grad = w_grad.max(compare(&case, &gname, &got, want, &tolerance(&st, &gname)));
        }
        eprintln!("{case:>32}  ok  (worst error / allowed: out {w_out:.2}, grads {w_grad:.2})");
        checked += 1;
    }
    eprintln!("{checked} golden cases matched PyTorch");
}
