//! Minimal safetensors reader/writer: F32 tensors for golden tests and checkpoints
//! ([`SafeTensors`], [`save`]), and raw F32 / I8 / U8 tensors for quantized models
//! ([`RawTensor`], [`load_raw`], [`save_raw`]).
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

/// Element types [`load_raw`] and [`save_raw`] handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    I8,
    U8,
}

impl Dtype {
    /// The safetensors name (`"F32"`, `"I8"`, `"U8"`).
    pub fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "F32",
            Dtype::I8 => "I8",
            Dtype::U8 => "U8",
        }
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::I8 | Dtype::U8 => 1,
        }
    }

    fn parse(name: &str) -> Option<Dtype> {
        match name {
            "F32" => Some(Dtype::F32),
            "I8" => Some(Dtype::I8),
            "U8" => Some(Dtype::U8),
            _ => None,
        }
    }
}

/// One tensor as its dtype, shape and little-endian bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct RawTensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl RawTensor {
    /// An F32 tensor.
    pub fn f32(shape: &[usize], values: &[f32]) -> RawTensor {
        RawTensor {
            dtype: Dtype::F32,
            shape: shape.to_vec(),
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    /// The values of an F32 tensor, `None` for another dtype.
    pub fn to_f32(&self) -> Option<Vec<f32>> {
        (self.dtype == Dtype::F32).then(|| {
            self.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&w| f32::from_le_bytes(w))
                .collect()
        })
    }
}

/// A file's tensors by name plus its `__metadata__`.
pub struct RawFile {
    pub tensors: BTreeMap<String, RawTensor>,
    pub metadata: BTreeMap<String, String>,
}

/// Only the `__metadata__` of a safetensors file, reading just its header (to tell a file's kind
/// before loading hundreds of megabytes of tensors).
pub fn load_metadata(path: impl AsRef<Path>) -> io::Result<BTreeMap<String, String>> {
    use std::io::Read;
    let path = path.as_ref();
    let ctx = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display()));
    let mut f = fs::File::open(path).map_err(ctx)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(ctx)?;
    let n = usize::try_from(u64::from_le_bytes(len)).map_err(|_| bad("header too large"))?;
    let file_len = f.metadata().map_err(ctx)?.len();
    if n as u64 > file_len.saturating_sub(8) {
        return Err(bad(format!("{}: truncated header", path.display())));
    }
    let mut header = vec![0u8; n];
    f.read_exact(&mut header).map_err(ctx)?;
    let header: Value =
        serde_json::from_slice(&header).map_err(|e| bad(format!("header JSON: {e}")))?;
    let mut metadata = BTreeMap::new();
    if let Some(m) = header.get("__metadata__") {
        for (k, v) in m
            .as_object()
            .ok_or_else(|| bad("__metadata__ is not an object"))?
        {
            let v = v
                .as_str()
                .ok_or_else(|| bad(format!("metadata {k} is not a string")))?;
            metadata.insert(k.clone(), v.to_string());
        }
    }
    Ok(metadata)
}

/// Read a safetensors file whose tensors are F32, I8 or U8, without converting anything.
///
/// Every header entry is checked (it never panics on a malformed file): the dtype is one of the
/// three, the shape's element count times the dtype size equals the byte range, offsets lie inside
/// the data, and metadata values are strings.
pub fn load_raw(path: impl AsRef<Path>) -> io::Result<RawFile> {
    let path = path.as_ref();
    let bytes =
        fs::read(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    parse_raw(&bytes)
}

/// [`load_raw`] from bytes.
pub fn parse_raw(bytes: &[u8]) -> io::Result<RawFile> {
    let len_bytes: [u8; 8] = bytes
        .get(..8)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| bad("file too short"))?;
    let n = usize::try_from(u64::from_le_bytes(len_bytes)).map_err(|_| bad("header too large"))?;
    let end = n.checked_add(8).ok_or_else(|| bad("header too large"))?;
    let header: Value =
        serde_json::from_slice(bytes.get(8..end).ok_or_else(|| bad("truncated header"))?)
            .map_err(|e| bad(format!("header JSON: {e}")))?;
    let data = &bytes[end..];
    let mut tensors = BTreeMap::new();
    let mut metadata = BTreeMap::new();
    for (name, info) in header
        .as_object()
        .ok_or_else(|| bad("header is not an object"))?
    {
        if name == "__metadata__" {
            for (k, v) in info
                .as_object()
                .ok_or_else(|| bad("__metadata__ is not an object"))?
            {
                let v = v
                    .as_str()
                    .ok_or_else(|| bad(format!("metadata {k} is not a string")))?;
                metadata.insert(k.clone(), v.to_string());
            }
            continue;
        }
        let dtype_name = info["dtype"].as_str().unwrap_or("");
        let dtype = Dtype::parse(dtype_name).ok_or_else(|| {
            bad(format!(
                "{name}: dtype {dtype_name:?} is not supported (F32, I8 or U8)"
            ))
        })?;
        let shape = info["shape"]
            .as_array()
            .ok_or_else(|| bad(format!("{name}: no shape")))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .and_then(|d| usize::try_from(d).ok())
                    .ok_or_else(|| bad(format!("{name}: bad shape entry {d}")))
            })
            .collect::<io::Result<Vec<usize>>>()?;
        let off = info["data_offsets"]
            .as_array()
            .filter(|o| o.len() == 2)
            .ok_or_else(|| bad(format!("{name}: data_offsets must be [start, end]")))?;
        let at = |i: usize| {
            off[i]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| bad(format!("{name}: bad data offset")))
        };
        let (s, e) = (at(0)?, at(1)?);
        let raw = data
            .get(s..e)
            .ok_or_else(|| bad(format!("{name}: offsets {s}..{e} out of range")))?;
        let want = shape
            .iter()
            .try_fold(dtype.size(), |a, &d| a.checked_mul(d))
            .ok_or_else(|| bad(format!("{name}: shape {shape:?} overflows")))?;
        if raw.len() != want {
            return Err(bad(format!(
                "{name}: {} bytes for {} {shape:?} ({want} expected)",
                raw.len(),
                dtype.name()
            )));
        }
        tensors.insert(
            name.clone(),
            RawTensor {
                dtype,
                shape,
                bytes: raw.to_vec(),
            },
        );
    }
    Ok(RawFile { tensors, metadata })
}

/// Write raw tensors (+ string metadata) to `path`, in the given order. Any reader of the
/// safetensors format can open the file (F32 / I8 / U8 are standard dtypes).
pub fn save_raw(
    path: impl AsRef<Path>,
    tensors: &[(&str, &RawTensor)],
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
        let want = t.shape.iter().product::<usize>() * t.dtype.size();
        if t.bytes.len() != want {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{name}: {} bytes for shape {:?}", t.bytes.len(), t.shape),
            ));
        }
        if header.contains_key(*name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("tensor {name} listed twice"),
            ));
        }
        let start = body.len();
        body.extend_from_slice(&t.bytes);
        header.insert(
            name.to_string(),
            json!({
                "dtype": t.dtype.name(), "shape": t.shape, "data_offsets": [start, body.len()],
            }),
        );
    }
    let mut h = serde_json::to_vec(&Value::Object(header)).map_err(io::Error::other)?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(body);
    fs::write(path, out)
}

#[cfg(test)]
mod raw_tests {
    use super::*;

    #[test]
    fn raw_round_trip_and_malformed_headers() {
        let dir = std::env::temp_dir().join(format!("ferrite-raw-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("raw.safetensors");
        let a = RawTensor::f32(&[2, 2], &[1.0, -2.5, 3.0, 0.0]);
        let b = RawTensor {
            dtype: Dtype::I8,
            shape: vec![3],
            bytes: vec![0x81, 0, 0x7F],
        };
        let c = RawTensor {
            dtype: Dtype::U8,
            shape: vec![1, 2],
            bytes: vec![0x88, 0x1F],
        };
        save_raw(&path, &[("a", &a), ("b", &b), ("c", &c)], &[("k", "v")]).unwrap();
        let f = load_raw(&path).unwrap();
        assert_eq!(f.tensors["a"], a);
        assert_eq!(f.tensors["b"], b);
        assert_eq!(f.tensors["c"], c);
        assert_eq!(f.metadata["k"], "v");
        assert_eq!(load_metadata(&path).unwrap()["k"], "v");
        assert_eq!(a.to_f32().unwrap(), vec![1.0, -2.5, 3.0, 0.0]);
        assert!(b.to_f32().is_none());
        // the F32 reader still reads the F32 part of a file it can fully read
        save_raw(&path, &[("a", &a)], &[]).unwrap();
        assert_eq!(
            SafeTensors::load(&path).unwrap().values("a").unwrap()[1],
            -2.5
        );

        let file = |header: &str, body: &[u8]| {
            let mut v = (header.len() as u64).to_le_bytes().to_vec();
            v.extend_from_slice(header.as_bytes());
            v.extend_from_slice(body);
            v
        };
        for h in [
            r#"{"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#,
            r#"{"x":{"dtype":"U8","shape":[3],"data_offsets":[0,2]}}"#,
            r#"{"x":{"dtype":"U8","shape":[2],"data_offsets":[0,9]}}"#,
            r#"{"x":{"dtype":"U8","shape":[2],"data_offsets":[0]}}"#,
            r#"{"x":{"dtype":"U8","shape":[-2],"data_offsets":[0,2]}}"#,
            r#"{"__metadata__":{"k":1}}"#,
            r#"[1]"#,
        ] {
            assert!(parse_raw(&file(h, &[0, 0])).is_err(), "{h}");
        }
        assert!(parse_raw(&[1, 2, 3]).is_err());
        let mut huge = u64::MAX.to_le_bytes().to_vec();
        huge.extend_from_slice(b"{}");
        assert!(parse_raw(&huge).is_err());
        assert!(
            save_raw(
                &path,
                &[(
                    "x",
                    &RawTensor {
                        dtype: Dtype::U8,
                        shape: vec![3],
                        bytes: vec![0]
                    }
                )],
                &[]
            )
            .is_err()
        );
        fs::remove_dir_all(&dir).ok();
    }
}
