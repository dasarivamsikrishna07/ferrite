//! Minimal safetensors reader/writer (F32 only): used for golden tests and checkpoints.
//!
//! Format: 8-byte little-endian header length N, then N bytes of JSON
//! `{"name": {"dtype": "F32", "shape": [..], "data_offsets": [start, end]}, "__metadata__": {..}}`,
//! then the raw little-endian tensor bytes.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::Tensor;

pub struct SafeTensors {
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pub metadata: BTreeMap<String, String>,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

impl SafeTensors {
    pub fn load(path: impl AsRef<Path>) -> io::Result<SafeTensors> {
        let bytes = fs::read(path)?;
        SafeTensors::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> io::Result<SafeTensors> {
        SafeTensors::parse_filtered(bytes, |_| true)
    }

    /// Load only the tensors whose name passes `keep`. Skipped tensors are not decoded and their
    /// dtype is not checked (e.g. Hugging Face GPT-2 files also hold the attention-mask buffers,
    /// which are not parameters).
    pub fn load_filtered(
        path: impl AsRef<Path>,
        keep: impl Fn(&str) -> bool,
    ) -> io::Result<SafeTensors> {
        let path = path.as_ref();
        let bytes = fs::read(path)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        SafeTensors::parse_filtered(&bytes, keep)
    }

    /// [`SafeTensors::parse`] keeping only the tensors whose name passes `keep`.
    pub fn parse_filtered(bytes: &[u8], keep: impl Fn(&str) -> bool) -> io::Result<SafeTensors> {
        if bytes.len() < 8 {
            return Err(bad("file too short"));
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: Value =
            serde_json::from_slice(bytes.get(8..8 + n).ok_or_else(|| bad("truncated header"))?)
                .map_err(|e| bad(format!("header JSON: {e}")))?;
        let data = &bytes[8 + n..];
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, info) in header
            .as_object()
            .ok_or_else(|| bad("header is not an object"))?
        {
            if name == "__metadata__" {
                for (k, v) in info.as_object().into_iter().flatten() {
                    metadata.insert(k.clone(), v.as_str().unwrap_or_default().to_string());
                }
                continue;
            }
            if !keep(name) {
                continue;
            }
            let dtype = info["dtype"].as_str().unwrap_or("");
            if dtype != "F32" {
                return Err(bad(format!(
                    "{name}: dtype {dtype} is not supported; ferrite reads F32 only \
                     (re-save the file as float32)"
                )));
            }
            let shape: Vec<usize> = info["shape"]
                .as_array()
                .ok_or_else(|| bad("shape"))?
                .iter()
                .map(|d| d.as_u64().unwrap_or(0) as usize)
                .collect();
            let off = info["data_offsets"]
                .as_array()
                .ok_or_else(|| bad("data_offsets"))?;
            let (s, e) = (
                off[0].as_u64().unwrap_or(0) as usize,
                off[1].as_u64().unwrap_or(0) as usize,
            );
            let raw = data
                .get(s..e)
                .ok_or_else(|| bad(format!("{name}: offsets out of range")))?;
            let (words, rest) = raw.as_chunks::<4>();
            if !rest.is_empty() {
                return Err(bad(format!("{name}: byte length is not a multiple of 4")));
            }
            let values: Vec<f32> = words.iter().map(|&w| f32::from_le_bytes(w)).collect();
            if values.len() != shape.iter().product::<usize>() {
                return Err(bad(format!(
                    "{name}: {} values for shape {shape:?}",
                    values.len()
                )));
            }
            tensors.insert(name.clone(), (shape, values));
        }
        Ok(SafeTensors { tensors, metadata })
    }

    /// A tensor by name as a leaf `Tensor` (no grad).
    pub fn tensor(&self, name: &str) -> Option<Tensor> {
        self.tensors
            .get(name)
            .map(|(s, v)| Tensor::from_vec(v.clone(), s))
    }

    pub fn values(&self, name: &str) -> Option<&[f32]> {
        self.tensors.get(name).map(|(_, v)| v.as_slice())
    }
}

/// Write named tensors (+ string metadata) to `path`. Tensors on a GPU are copied to the host
/// first (a failed copy is returned as an error), so a file never depends on where the tensors
/// lived: a checkpoint written from a GPU run loads on the CPU and vice versa.
pub fn save(
    path: impl AsRef<Path>,
    tensors: &[(&str, &Tensor)],
    metadata: &[(&str, &str)],
) -> io::Result<()> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        let m: Map<String, Value> = metadata
            .iter()
            .map(|(k, v)| (k.to_string(), json!(v)))
            .collect();
        header.insert("__metadata__".into(), Value::Object(m));
    }
    let mut body: Vec<u8> = Vec::new();
    for (name, t) in tensors {
        let start = body.len();
        if t.device().is_cuda() {
            for v in t.try_to_vec().map_err(io::Error::other)? {
                body.extend_from_slice(&v.to_le_bytes());
            }
        } else {
            for v in t.data().iter() {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }
        header.insert(
            name.to_string(),
            json!({
                "dtype": "F32", "shape": t.shape(), "data_offsets": [start, body.len()],
            }),
        );
    }
    let mut h = serde_json::to_vec(&Value::Object(header)).map_err(io::Error::other)?;
    while h.len() % 8 != 0 {
        h.push(b' '); // spec: header may be padded with spaces for alignment
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(body);
    fs::write(path, out)
}
