//! The dataset manifest: `manifest.json` in the dataset directory.
//!
//! ```json
//! {
//!   "format": "ferrite-data", "version": 1,
//!   "dtype": "u16",                       // "u16" (vocab <= 65536) or "u32"
//!   "vocab_size": 4096,
//!   "eos_id": 4095,                       // appended after every document; null if none
//!   "separator": "<|endoftext|>",         // document separator in the source text; null if none
//!   "tokenizer": { "file": "tokenizer.json", "sha256": "…" },
//!   "sources": [ { "path": "…/train.txt", "bytes": 2227753162, "sha256": "…", "split": "train" } ],
//!   "val_every": 0,                       // 0, or: every Nth document of the train source went to val
//!   "splits": {
//!     "train": { "tokens": 123, "documents": 4,
//!                "shards": [ { "file": "train_000000.bin", "tokens": 123, "sha256": "…" } ] },
//!     "val":   { "tokens": 45, "documents": 1, "shards": [ … ] }
//!   }
//! }
//! ```
//!
//! * `tokenizer.sha256` is the SHA-256 of the tokenizer's ferrite-tok JSON (`Tokenizer::to_json`),
//!   which is also the exact content of `tokenizer.file`. A tokenizer whose JSON hashes
//!   differently is a different tokenizer (see [`Manifest::check_tokenizer`]).
//! * `sources[].sha256` is the SHA-256 of the source text file, computed while it was read.
//! * shard `sha256` is the SHA-256 of the shard payload (see [`crate::shard`]).
//!
//! The manifest is written last (atomically, via a `.tmp` file), so a directory with a manifest
//! is a complete dataset.

use std::path::Path;

use serde_json::{Map, Value, json};

use crate::shard::{Dtype, ShardInfo};
use crate::{Error, Result};

pub const FORMAT: &str = "ferrite-data";
pub const VERSION: u64 = 1;
pub const FILE_NAME: &str = "manifest.json";

/// A source text file that was tokenized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    /// `"train"`, `"val"` or `"train+val"` (when val documents were held out of this file).
    pub split: String,
}

/// One split (train or val).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Split {
    pub tokens: u64,
    pub documents: u64,
    pub shards: Vec<ShardInfo>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub dtype: Dtype,
    pub vocab_size: usize,
    pub eos_id: Option<u32>,
    pub separator: Option<String>,
    pub tokenizer_file: String,
    pub tokenizer_sha256: String,
    pub sources: Vec<Source>,
    pub val_every: u64,
    pub train: Split,
    pub val: Split,
}

impl Manifest {
    pub fn to_json(&self) -> String {
        let split = |s: &Split| {
            json!({
                "tokens": s.tokens,
                "documents": s.documents,
                "shards": s.shards.iter().map(|sh| json!({
                    "file": sh.file, "tokens": sh.tokens, "sha256": sh.sha256,
                })).collect::<Vec<_>>(),
            })
        };
        let v = json!({
            "format": FORMAT,
            "version": VERSION,
            "dtype": self.dtype.name(),
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
            "separator": self.separator,
            "tokenizer": { "file": self.tokenizer_file, "sha256": self.tokenizer_sha256 },
            "sources": self.sources.iter().map(|s| json!({
                "path": s.path, "bytes": s.bytes, "sha256": s.sha256, "split": s.split,
            })).collect::<Vec<_>>(),
            "val_every": self.val_every,
            "splits": { "train": split(&self.train), "val": split(&self.val) },
        });
        // serde_json cannot fail on a Value built from strings and integers
        serde_json::to_string_pretty(&v).unwrap_or_default()
    }

    /// Parse and validate the structure (not the shard files; see [`crate::Dataset::open`]).
    pub fn from_json(s: &str) -> Result<Manifest> {
        let v: Value = serde_json::from_str(s)
            .map_err(|e| Error(format!("manifest is not valid JSON: {e}")))?;
        let root = v
            .as_object()
            .ok_or_else(|| Error("manifest: top level is not an object".into()))?;
        if root.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Err(Error(format!("manifest: \"format\" is not \"{FORMAT}\"")));
        }
        match root.get("version").and_then(Value::as_u64) {
            Some(VERSION) => {}
            other => {
                return Err(Error(format!(
                    "manifest: version {other:?}, this build reads version {VERSION}"
                )));
            }
        }
        let dtype = Dtype::parse(str_field(root, "dtype")?)?;
        let vocab_size = u64_field(root, "vocab_size")? as usize;
        if vocab_size == 0 {
            return Err(Error("manifest: vocab_size is 0".into()));
        }
        if vocab_size as u64 - 1 > dtype.max_id() {
            return Err(Error(format!(
                "manifest: vocab_size {vocab_size} does not fit dtype {} (max id {})",
                dtype.name(),
                dtype.max_id()
            )));
        }
        let eos_id = match root.get("eos_id") {
            None | Some(Value::Null) => None,
            Some(x) => {
                let id = x
                    .as_u64()
                    .ok_or_else(|| Error(format!("manifest: eos_id {x} is not an integer")))?;
                if id >= vocab_size as u64 {
                    return Err(Error(format!(
                        "manifest: eos_id {id} is outside the vocabulary ({vocab_size})"
                    )));
                }
                Some(id as u32)
            }
        };
        let separator = match root.get("separator") {
            None | Some(Value::Null) => None,
            Some(x) => Some(
                x.as_str()
                    .ok_or_else(|| Error("manifest: separator is not a string".into()))?
                    .to_string(),
            ),
        };
        let tok = obj_field(root, "tokenizer")?;
        let tokenizer_file = str_field(tok, "file")?.to_string();
        let tokenizer_sha256 = hash_field(tok, "sha256", "tokenizer")?;
        let sources = root
            .get("sources")
            .and_then(Value::as_array)
            .ok_or_else(|| Error("manifest: missing \"sources\" array".into()))?
            .iter()
            .map(|s| {
                let o = s
                    .as_object()
                    .ok_or_else(|| Error("manifest: a source is not an object".into()))?;
                Ok(Source {
                    path: str_field(o, "path")?.to_string(),
                    bytes: u64_field(o, "bytes")?,
                    sha256: hash_field(o, "sha256", "source")?,
                    split: str_field(o, "split")?.to_string(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let val_every = root.get("val_every").and_then(Value::as_u64).unwrap_or(0);
        let splits = obj_field(root, "splits")?;
        let split = |name: &str| -> Result<Split> {
            let o = obj_field(splits, name)?;
            let shards = o
                .get("shards")
                .and_then(Value::as_array)
                .ok_or_else(|| Error(format!("manifest: split {name} has no \"shards\" array")))?
                .iter()
                .map(|s| {
                    let so = s.as_object().ok_or_else(|| {
                        Error(format!("manifest: a {name} shard is not an object"))
                    })?;
                    let file = str_field(so, "file")?.to_string();
                    if file.contains(['/', '\\']) || file == ".." {
                        return Err(Error(format!(
                            "manifest: shard file {file:?} must be a plain file name in the dataset directory"
                        )));
                    }
                    Ok(ShardInfo {
                        file,
                        tokens: u64_field(so, "tokens")?,
                        sha256: hash_field(so, "sha256", "shard")?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let tokens = u64_field(o, "tokens")?;
            let sum: u64 = shards.iter().map(|s| s.tokens).sum();
            if sum != tokens {
                return Err(Error(format!(
                    "manifest: split {name} says {tokens} tokens but its shards hold {sum}"
                )));
            }
            Ok(Split {
                tokens,
                documents: u64_field(o, "documents")?,
                shards,
            })
        };
        Ok(Manifest {
            dtype,
            vocab_size,
            eos_id,
            separator,
            tokenizer_file,
            tokenizer_sha256,
            sources,
            val_every,
            train: split("train")?,
            val: split("val")?,
        })
    }

    pub fn load(dir: &Path) -> Result<Manifest> {
        let p = dir.join(FILE_NAME);
        let s = std::fs::read_to_string(&p).map_err(|e| {
            Error(format!(
                "{}: {e} (is this a dataset directory built by `ferrite-train tokenize`?)",
                p.display()
            ))
        })?;
        Manifest::from_json(&s).map_err(|e| Error(format!("{}: {}", p.display(), e.0)))
    }

    /// Write `dir/manifest.json` atomically.
    pub fn save(&self, dir: &Path) -> Result<()> {
        let p = dir.join(FILE_NAME);
        let tmp = dir.join(format!("{FILE_NAME}.tmp"));
        std::fs::write(&tmp, self.to_json())?;
        std::fs::rename(&tmp, &p)?;
        Ok(())
    }

    /// Error unless `tok` is the tokenizer this dataset was built with (same SHA-256 of its JSON).
    pub fn check_tokenizer(&self, tok: &ferrite_tok::Tokenizer) -> Result<()> {
        let h = crate::tokenizer_sha256(tok);
        if h != self.tokenizer_sha256 {
            return Err(Error(format!(
                "tokenizer mismatch: the dataset was built with tokenizer sha256 {}, this \
                 tokenizer is {h}. Token ids would mean different text; use the dataset's own \
                 {} or re-tokenize.",
                self.tokenizer_sha256, self.tokenizer_file
            )));
        }
        if tok.vocab_size() != self.vocab_size {
            return Err(Error(format!(
                "tokenizer has {} ids, the dataset {}",
                tok.vocab_size(),
                self.vocab_size
            )));
        }
        Ok(())
    }

    /// A short identity for checkpoints: SHA-256 of the shard hashes and the tokenizer hash.
    pub fn fingerprint(&self) -> String {
        let mut h = crate::sha256::Sha256::new();
        h.update(self.tokenizer_sha256.as_bytes());
        for (tag, s) in [("train", &self.train), ("val", &self.val)] {
            h.update(tag.as_bytes());
            for sh in &s.shards {
                h.update(sh.sha256.as_bytes());
                h.update(&sh.tokens.to_le_bytes());
            }
        }
        h.hex()
    }
}

fn obj_field<'a>(o: &'a Map<String, Value>, k: &str) -> Result<&'a Map<String, Value>> {
    o.get(k)
        .and_then(Value::as_object)
        .ok_or_else(|| Error(format!("manifest: missing object \"{k}\"")))
}

fn str_field<'a>(o: &'a Map<String, Value>, k: &str) -> Result<&'a str> {
    o.get(k)
        .and_then(Value::as_str)
        .ok_or_else(|| Error(format!("manifest: missing string \"{k}\"")))
}

fn u64_field(o: &Map<String, Value>, k: &str) -> Result<u64> {
    o.get(k)
        .and_then(Value::as_u64)
        .ok_or_else(|| Error(format!("manifest: missing non-negative integer \"{k}\"")))
}

fn hash_field(o: &Map<String, Value>, k: &str, what: &str) -> Result<String> {
    let h = str_field(o, k)?;
    if h.len() != 64
        || !h
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(Error(format!(
            "manifest: {what} {k} {h:?} is not 64 lowercase hex characters"
        )));
    }
    Ok(h.to_string())
}
