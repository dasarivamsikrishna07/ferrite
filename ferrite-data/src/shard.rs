//! Binary token shards.
//!
//! A shard is one file: a 32-byte header followed by the tokens, little-endian.
//!
//! | bytes  | contents                                              |
//! |--------|-------------------------------------------------------|
//! | 0..8   | magic `b"FERRTOK\0"`                                  |
//! | 8..12  | format version, u32 LE (= 1)                          |
//! | 12..16 | bytes per token, u32 LE: 2 (`u16`) or 4 (`u32`)       |
//! | 16..24 | number of tokens, u64 LE                              |
//! | 24..32 | reserved, zero                                        |
//! | 32..   | the tokens                                            |
//!
//! The manifest records each shard's token count and the SHA-256 of its **payload** (the bytes
//! after the header), which the writer computes while streaming.
//!
//! Shards are written to `<name>.tmp` and renamed when complete, so an interrupted run never
//! leaves a truncated shard with a final name.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::sha256::Sha256;
use crate::{Error, Result};

pub const MAGIC: [u8; 8] = *b"FERRTOK\0";
pub const VERSION: u32 = 1;
pub const HEADER_LEN: u64 = 32;

/// How token ids are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    U16,
    U32,
}

impl Dtype {
    /// `u16` when every id fits (vocab ≤ 65536), else `u32`.
    pub fn for_vocab(vocab_size: usize) -> Dtype {
        if vocab_size <= 1 << 16 {
            Dtype::U16
        } else {
            Dtype::U32
        }
    }

    pub fn bytes(self) -> usize {
        match self {
            Dtype::U16 => 2,
            Dtype::U32 => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Dtype::U16 => "u16",
            Dtype::U32 => "u32",
        }
    }

    pub fn parse(s: &str) -> Result<Dtype> {
        match s {
            "u16" => Ok(Dtype::U16),
            "u32" => Ok(Dtype::U32),
            o => Err(Error(format!(
                "unknown dtype {o:?} (expected \"u16\" or \"u32\")"
            ))),
        }
    }

    /// Largest id this dtype can store.
    pub fn max_id(self) -> u64 {
        match self {
            Dtype::U16 => u16::MAX as u64,
            Dtype::U32 => u32::MAX as u64,
        }
    }
}

fn header(dtype: Dtype, tokens: u64) -> [u8; HEADER_LEN as usize] {
    let mut h = [0u8; HEADER_LEN as usize];
    h[0..8].copy_from_slice(&MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&(dtype.bytes() as u32).to_le_bytes());
    h[16..24].copy_from_slice(&tokens.to_le_bytes());
    h
}

/// Parsed shard header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub dtype: Dtype,
    pub tokens: u64,
}

/// Read and check a shard's header and its file length.
pub fn read_header(path: &Path) -> Result<Header> {
    let mut f = File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let len = f.metadata()?.len();
    let mut h = [0u8; HEADER_LEN as usize];
    f.read_exact(&mut h).map_err(|_| {
        Error(format!(
            "{}: {len} bytes, shorter than the {HEADER_LEN}-byte shard header",
            path.display()
        ))
    })?;
    if h[0..8] != MAGIC {
        return Err(Error(format!(
            "{}: not a ferrite token shard (bad magic)",
            path.display()
        )));
    }
    let u32_at = |i: usize| u32::from_le_bytes([h[i], h[i + 1], h[i + 2], h[i + 3]]);
    let version = u32_at(8);
    if version != VERSION {
        return Err(Error(format!(
            "{}: shard format version {version}, this build reads version {VERSION}",
            path.display()
        )));
    }
    let dtype = match u32_at(12) {
        2 => Dtype::U16,
        4 => Dtype::U32,
        b => {
            return Err(Error(format!(
                "{}: {b} bytes per token in the header (expected 2 or 4)",
                path.display()
            )));
        }
    };
    let mut t = [0u8; 8];
    t.copy_from_slice(&h[16..24]);
    let tokens = u64::from_le_bytes(t);
    let expect = tokens
        .checked_mul(dtype.bytes() as u64)
        .and_then(|b| b.checked_add(HEADER_LEN))
        .ok_or_else(|| {
            Error(format!(
                "{}: token count {tokens} overflows",
                path.display()
            ))
        })?;
    if len != expect {
        return Err(Error(format!(
            "{}: file is {len} bytes, but the header promises {tokens} {} tokens ({expect} bytes); \
             the shard is truncated or corrupt",
            path.display(),
            dtype.name()
        )));
    }
    Ok(Header { dtype, tokens })
}

/// What a finished shard looks like (goes into the manifest).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardInfo {
    /// File name, relative to the dataset directory.
    pub file: String,
    pub tokens: u64,
    /// SHA-256 of the payload (the bytes after the header), lowercase hex.
    pub sha256: String,
}

/// Streams tokens into one shard file.
pub struct ShardWriter {
    out: BufWriter<File>,
    tmp: PathBuf,
    path: PathBuf,
    file: String,
    dtype: Dtype,
    tokens: u64,
    hash: Sha256,
    bytes: Vec<u8>,
}

impl ShardWriter {
    /// Start `dir/file` (written as `dir/file.tmp` until [`ShardWriter::finish`]).
    pub fn create(dir: &Path, file: &str, dtype: Dtype) -> Result<ShardWriter> {
        let path = dir.join(file);
        let tmp = dir.join(format!("{file}.tmp"));
        let f = File::create(&tmp).map_err(|e| Error(format!("{}: {e}", tmp.display())))?;
        let mut out = BufWriter::with_capacity(1 << 20, f);
        out.write_all(&header(dtype, 0))?;
        Ok(ShardWriter {
            out,
            tmp,
            path,
            file: file.to_string(),
            dtype,
            tokens: 0,
            hash: Sha256::new(),
            bytes: Vec::new(),
        })
    }

    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    /// Append tokens. Errors (writing nothing) if an id does not fit the dtype.
    pub fn push(&mut self, ids: &[u32]) -> Result<()> {
        self.bytes.clear();
        match self.dtype {
            Dtype::U16 => {
                for &id in ids {
                    let v = u16::try_from(id)
                        .map_err(|_| Error(format!("token id {id} does not fit a u16 shard")))?;
                    self.bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            Dtype::U32 => {
                for &id in ids {
                    self.bytes.extend_from_slice(&id.to_le_bytes());
                }
            }
        }
        self.hash.update(&self.bytes);
        self.out.write_all(&self.bytes)?;
        self.tokens += ids.len() as u64;
        Ok(())
    }

    /// Write the final header, flush, and rename into place.
    pub fn finish(self) -> Result<ShardInfo> {
        let mut f = self
            .out
            .into_inner()
            .map_err(|e| Error(format!("flushing {}: {}", self.tmp.display(), e.error())))?;
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&header(self.dtype, self.tokens))?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&self.tmp, &self.path)
            .map_err(|e| Error(format!("renaming {}: {e}", self.tmp.display())))?;
        Ok(ShardInfo {
            file: self.file,
            tokens: self.tokens,
            sha256: self.hash.hex(),
        })
    }
}

/// Random access to one shard's tokens (header already validated).
pub struct ShardReader {
    file: Mutex<File>,
    path: PathBuf,
    pub dtype: Dtype,
    pub tokens: u64,
}

impl ShardReader {
    /// Open a shard, checking its header against the expected dtype and token count.
    pub fn open(path: &Path, dtype: Dtype, tokens: u64) -> Result<ShardReader> {
        let h = read_header(path)?;
        if h.dtype != dtype {
            return Err(Error(format!(
                "{}: shard stores {} tokens, the manifest says {}",
                path.display(),
                h.dtype.name(),
                dtype.name()
            )));
        }
        if h.tokens != tokens {
            return Err(Error(format!(
                "{}: shard holds {} tokens, the manifest says {tokens}",
                path.display(),
                h.tokens
            )));
        }
        Ok(ShardReader {
            file: Mutex::new(File::open(path)?),
            path: path.to_path_buf(),
            dtype,
            tokens,
        })
    }

    /// Append tokens `[offset, offset + len)` to `out`.
    pub fn read(&self, offset: u64, len: usize, out: &mut Vec<u32>) -> Result<()> {
        if offset + len as u64 > self.tokens {
            return Err(Error(format!(
                "{}: read of {len} tokens at {offset} is past the end ({} tokens)",
                self.path.display(),
                self.tokens
            )));
        }
        let w = self.dtype.bytes();
        let mut buf = vec![0u8; len * w];
        {
            let mut f = self
                .file
                .lock()
                .map_err(|_| Error("shard file lock poisoned".into()))?;
            f.seek(SeekFrom::Start(HEADER_LEN + offset * w as u64))?;
            f.read_exact(&mut buf)?;
        }
        match self.dtype {
            Dtype::U16 => out.extend(
                buf.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c) as u32),
            ),
            Dtype::U32 => out.extend(
                buf.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c)),
            ),
        }
        Ok(())
    }

    /// All tokens of the shard.
    pub fn read_all(&self) -> Result<Vec<u32>> {
        let mut v = Vec::with_capacity(self.tokens as usize);
        self.read(0, self.tokens as usize, &mut v)?;
        Ok(v)
    }

    /// SHA-256 of the payload, streamed.
    pub fn payload_sha256(&self) -> Result<String> {
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(HEADER_LEN))?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        Ok(h.hex())
    }
}
