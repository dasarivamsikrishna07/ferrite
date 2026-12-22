//! Loading the real GPT-2 vocabulary, and ferrite-tok's own JSON format.
//!
//! **GPT-2 / Hugging Face files.** `vocab.json` maps token strings (bytes written with the
//! [`crate::bytes`] printable mapping, e.g. `"Ġthe"`) to ids. `merges.txt` has a
//! `#version` header and then one merge per line, `"Ġ t"`, in rank order. The merged token is
//! the concatenation of the two strings, so its id is `vocab["Ġt"]`.
//!
//! **ferrite-tok JSON** (`format: "ferrite-tok", version: 1`):
//!
//! ```json
//! {
//!   "format": "ferrite-tok", "version": 1, "pretokenizer": "gpt2",
//!   "vocab":   { "a": 97, "Ġthe": 262, ... },   // printable-mapped bytes -> id (non-special)
//!   "merges":  [[116, 104, 256], ...],          // [left, right, result] in rank order
//!   "special_tokens": { "<|endoftext|>": 50256 }
//! }
//! ```
//!
//! Storing the result id of each merge (instead of re-deriving it from the vocab like GPT-2)
//! makes the file self-checking: [`Tokenizer::from_parts`] verifies `result == left ++ right`.

use std::path::Path;

use serde_json::{Map, Value, json};

use crate::bytes::{
    bytes_to_token_string, bytes_to_unicode, token_string_to_bytes, unicode_to_bytes,
};
use crate::{Error, Merge, Result, Tokenizer};

/// GPT-2's only special token.
pub const GPT2_ENDOFTEXT: &str = "<|endoftext|>";

impl Tokenizer {
    /// Loads GPT-2's tokenizer from Hugging Face-format `vocab.json` and `merges.txt`.
    pub fn from_gpt2_files(
        vocab_json: impl AsRef<Path>,
        merges_txt: impl AsRef<Path>,
    ) -> Result<Self> {
        let vocab = std::fs::read_to_string(vocab_json)?;
        let merges = std::fs::read_to_string(merges_txt)?;
        Self::from_gpt2_str(&vocab, &merges)
    }

    /// Like [`Tokenizer::from_gpt2_files`], from the file contents.
    pub fn from_gpt2_str(vocab_json: &str, merges_txt: &str) -> Result<Self> {
        let vocab: Map<String, Value> = serde_json::from_str(vocab_json)?;
        let inv = unicode_to_bytes();
        let mut tokens: Vec<Option<Vec<u8>>> = vec![None; vocab.len()];
        let mut special = None;
        for (s, id) in &vocab {
            let id = id
                .as_u64()
                .filter(|&i| (i as usize) < tokens.len())
                .ok_or_else(|| Error(format!("bad id for {s:?}")))? as usize;
            if s == GPT2_ENDOFTEXT {
                special = Some(id as u32);
            }
            let bytes = token_string_to_bytes(s, &inv)
                .ok_or_else(|| Error(format!("token {s:?} uses chars outside the byte mapping")))?;
            if tokens[id].replace(bytes).is_some() {
                return Err(Error(format!("id {id} used twice")));
            }
        }
        let tokens: Vec<Vec<u8>> = tokens
            .into_iter()
            .enumerate()
            .map(|(i, t)| t.ok_or_else(|| Error(format!("vocab has no id {i}"))))
            .collect::<Result<_>>()?;

        let mut merges = Vec::new();
        for (lineno, line) in merges_txt.lines().enumerate() {
            if line.starts_with("#version") || line.trim().is_empty() {
                continue;
            }
            let (l, r) = line
                .split_once(' ')
                .ok_or_else(|| Error(format!("merges.txt line {}: no space", lineno + 1)))?;
            let get = |s: &str| {
                vocab
                    .get(s)
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .ok_or_else(|| {
                        Error(format!(
                            "merges.txt line {}: {s:?} not in vocab",
                            lineno + 1
                        ))
                    })
            };
            merges.push(Merge {
                left: get(l)?,
                right: get(r)?,
                id: get(&format!("{l}{r}"))?,
            });
        }
        let specials = special
            .map(|id| (GPT2_ENDOFTEXT.to_string(), id))
            .into_iter()
            .collect();
        Tokenizer::from_parts(tokens, merges, specials)
    }

    /// Serializes to ferrite-tok JSON (see module docs).
    pub fn to_json(&self) -> String {
        let table = bytes_to_unicode();
        let special_ids: std::collections::HashSet<u32> =
            self.special_tokens().iter().map(|s| s.1).collect();
        let mut vocab = Map::new();
        for id in 0..self.vocab_size() as u32 {
            if !special_ids.contains(&id) {
                let s = bytes_to_token_string(self.token_bytes(id).unwrap(), &table);
                vocab.insert(s, json!(id));
            }
        }
        let merges: Vec<Value> = self
            .merges()
            .iter()
            .map(|m| json!([m.left, m.right, m.id]))
            .collect();
        let mut specials = Map::new();
        for (s, id) in self.special_tokens() {
            specials.insert(s.clone(), json!(id));
        }
        let v = json!({
            "format": "ferrite-tok",
            "version": 1,
            "pretokenizer": "gpt2",
            "vocab": vocab,
            "merges": merges,
            "special_tokens": specials,
        });
        serde_json::to_string(&v).expect("json values serialize")
    }

    /// Parses ferrite-tok JSON.
    pub fn from_json(s: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(s)?;
        if v["format"] != "ferrite-tok" || v["version"] != 1 {
            return Err(Error("not a ferrite-tok v1 file".into()));
        }
        if v["pretokenizer"] != "gpt2" {
            return Err(Error("unsupported pretokenizer".into()));
        }
        let field = |k: &str| v.get(k).ok_or_else(|| Error(format!("missing field {k}")));
        let as_id = |x: &Value| {
            x.as_u64()
                .and_then(|i| u32::try_from(i).ok())
                .ok_or_else(|| Error(format!("bad id {x}")))
        };
        let vocab = field("vocab")?
            .as_object()
            .ok_or_else(|| Error("vocab: not an object".into()))?;
        let specials_obj = field("special_tokens")?
            .as_object()
            .ok_or_else(|| Error("special_tokens: not an object".into()))?;
        let n = vocab.len() + specials_obj.len();
        let mut tokens: Vec<Option<Vec<u8>>> = vec![None; n];
        let mut put = |id: u32, bytes: Vec<u8>| -> Result<()> {
            let slot = tokens
                .get_mut(id as usize)
                .ok_or_else(|| Error(format!("id {id} out of range")))?;
            if slot.replace(bytes).is_some() {
                return Err(Error(format!("id {id} used twice")));
            }
            Ok(())
        };
        let inv = unicode_to_bytes();
        for (s, id) in vocab {
            let bytes =
                token_string_to_bytes(s, &inv).ok_or_else(|| Error(format!("bad token {s:?}")))?;
            put(as_id(id)?, bytes)?;
        }
        let mut specials = Vec::new();
        for (s, id) in specials_obj {
            let id = as_id(id)?;
            put(id, s.as_bytes().to_vec())?;
            specials.push((s.clone(), id));
        }
        let tokens = tokens
            .into_iter()
            .enumerate()
            .map(|(i, t)| t.ok_or_else(|| Error(format!("no token for id {i}"))))
            .collect::<Result<Vec<_>>>()?;
        let merges = field("merges")?
            .as_array()
            .ok_or_else(|| Error("merges: not an array".into()))?
            .iter()
            .map(|m| match m.as_array().map(Vec::as_slice) {
                Some([l, r, id]) => Ok(Merge {
                    left: as_id(l)?,
                    right: as_id(r)?,
                    id: as_id(id)?,
                }),
                _ => Err(Error(format!("bad merge {m}"))),
            })
            .collect::<Result<Vec<_>>>()?;
        Tokenizer::from_parts(tokens, merges, specials)
    }

    /// Writes ferrite-tok JSON to `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.to_json())?;
        Ok(())
    }

    /// Reads ferrite-tok JSON from `path`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }
}
