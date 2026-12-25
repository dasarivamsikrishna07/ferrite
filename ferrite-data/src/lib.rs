//! ferrite-data: tokenized training data for ferrite.
//!
//! * [`build`](mod@build) streams text files through a ferrite-tok tokenizer into binary token
//!   shards ([`shard`]) and writes a [`manifest`] describing them (dtype, vocab size, tokenizer
//!   hash, source hashes, document separator, EOS id, train/val split).
//! * [`Dataset`] opens a dataset directory and checks it against the manifest.
//! * [`Sampler`] draws `[B, T+1]` windows as a pure function of `(seed, step, row)`, so training
//!   resumes bit-identically from a two-number [`SamplerState`].
//!
//! A dataset directory:
//!
//! ```text
//! manifest.json        see [`manifest`]
//! tokenizer.json       the tokenizer (ferrite-tok JSON) the ids belong to
//! train_000000.bin …   train shards (see [`shard`])
//! val_000000.bin …     validation shards
//! ```

pub mod build;
pub mod dataset;
pub mod manifest;
pub mod sampler;
pub mod sha256;
pub mod shard;

pub use build::{BuildOptions, BuildReport, build, sample_documents};
pub use dataset::{Dataset, SplitData, Which};
pub use manifest::Manifest;
pub use sampler::{Sampler, SamplerState};
pub use shard::Dtype;

/// File name of the tokenizer copy inside a dataset directory.
pub const TOKENIZER_FILE: &str = "tokenizer.json";

/// A ferrite-data error: a message meant for the person running the command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// SHA-256 (hex) of a tokenizer's ferrite-tok JSON: the tokenizer identity stored in manifests.
pub fn tokenizer_sha256(tok: &ferrite_tok::Tokenizer) -> String {
    sha256::sha256_hex(tok.to_json().as_bytes())
}
