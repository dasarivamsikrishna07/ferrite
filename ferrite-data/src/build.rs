//! Tokenize text files into shards plus a manifest, streaming.
//!
//! The source is read in blocks (64 MiB by default) on a reader thread, which also hashes it and
//! splits it into documents; the main thread encodes each block's documents in parallel (rayon,
//! one word-cache encoder per group of documents) and appends the ids to the shard writers.
//! Memory use is a few blocks, independent of the file size.
//!
//! **Documents.** With a separator (TinyStories: the line `<|endoftext|>`), the text is split on
//! every occurrence of the separator string, each document is trimmed of leading and trailing
//! whitespace, empty documents are dropped, and each remaining document is encoded as ordinary
//! text (special-token strings inside it are *not* turned into special ids) followed by the EOS
//! id, if one is configured. Without a separator the whole file is one token stream with no EOS;
//! it is still read in blocks, cut only at a lone `\n` between two visible ASCII characters (both
//! sides of such a newline are pre-token boundaries, so the cut cannot change the encoding).
//!
//! **Splits.** Either a separate validation file (`val_input`; TinyStories ships one), or
//! `val_every = N`: document `i` (0-based, in file order) of the train input goes to the
//! validation split when `i % N == N - 1`, so 1 in N documents is held out and no document is in
//! both. Both can be combined.
//!
//! Invalid UTF-8 is replaced with U+FFFD; the number of read blocks that needed it is
//! [`BuildReport::lossy_blocks`] (0 for TinyStories V2).

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

use ferrite_tok::Tokenizer;
use rayon::prelude::*;

use crate::manifest::{Manifest, Source, Split};
use crate::sha256::Sha256;
use crate::shard::{Dtype, ShardInfo, ShardWriter};
use crate::{Error, Result};

/// How to build a dataset.
#[derive(Clone, Debug)]
pub struct BuildOptions {
    pub train_input: PathBuf,
    /// A separate validation text file.
    pub val_input: Option<PathBuf>,
    /// Hold out every Nth document of `train_input` for validation (0 = none).
    pub val_every: u64,
    /// Document separator in the source text (None: the file is one stream).
    pub separator: Option<String>,
    /// Special token appended after every document (must exist in the tokenizer).
    pub eos_token: Option<String>,
    /// Maximum tokens per shard file.
    pub shard_tokens: u64,
    /// Bytes read per block.
    pub block_bytes: usize,
}

impl BuildOptions {
    pub fn new(train_input: impl Into<PathBuf>) -> BuildOptions {
        BuildOptions {
            train_input: train_input.into(),
            val_input: None,
            val_every: 0,
            separator: Some(ferrite_tok::io::GPT2_ENDOFTEXT.to_string()),
            eos_token: Some(ferrite_tok::io::GPT2_ENDOFTEXT.to_string()),
            shard_tokens: 100_000_000,
            block_bytes: 64 << 20,
        }
    }
}

/// What a build did, with timings.
#[derive(Clone, Debug)]
pub struct BuildReport {
    pub manifest: Manifest,
    pub bytes_read: u64,
    pub secs: f64,
    /// Read blocks that held invalid UTF-8 (replaced with U+FFFD).
    pub lossy_blocks: u64,
}

impl BuildReport {
    pub fn mb_per_s(&self) -> f64 {
        self.bytes_read as f64 / 1e6 / self.secs.max(1e-9)
    }
}

/// One block of documents from a [`DocReader`].
pub struct Block {
    pub docs: Vec<String>,
    /// Index (in the file) of `docs[0]`.
    pub first_doc: u64,
    pub lossy: u64,
}

/// Reads a text file as blocks of documents (see the module docs for the splitting rules).
pub struct DocReader {
    file: File,
    path: PathBuf,
    sep: Option<Vec<u8>>,
    block: usize,
    buf: Vec<u8>,
    eof: bool,
    hash: Sha256,
    bytes: u64,
    docs: u64,
}

impl DocReader {
    pub fn open(path: &Path, separator: Option<&str>, block_bytes: usize) -> Result<DocReader> {
        if separator == Some("") {
            return Err(Error("the document separator must not be empty".into()));
        }
        let file = File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Ok(DocReader {
            file,
            path: path.to_path_buf(),
            sep: separator.map(|s| s.as_bytes().to_vec()),
            block: block_bytes.max(1 << 10),
            buf: Vec::new(),
            eof: false,
            hash: Sha256::new(),
            bytes: 0,
            docs: 0,
        })
    }

    pub fn bytes_read(&self) -> u64 {
        self.bytes
    }

    /// SHA-256 of everything read so far (the whole file once [`DocReader::next_block`] has
    /// returned `None`).
    pub fn sha256(&self) -> String {
        self.hash.clone().hex()
    }

    fn fill(&mut self) -> Result<()> {
        let start = self.buf.len();
        self.buf.resize(start + self.block, 0);
        let mut got = 0;
        while got < self.block {
            let n = self
                .file
                .read(&mut self.buf[start + got..])
                .map_err(|e| Error(format!("reading {}: {e}", self.path.display())))?;
            if n == 0 {
                self.eof = true;
                break;
            }
            got += n;
        }
        self.buf.truncate(start + got);
        self.hash.update(&self.buf[start..]);
        self.bytes += got as u64;
        Ok(())
    }

    /// Position just after which the buffer can be cut, if any.
    fn cut_point(&self) -> Option<(usize, usize)> {
        let b = &self.buf;
        match &self.sep {
            Some(sep) => {
                if b.len() < sep.len() {
                    return None;
                }
                // last occurrence: cut before it, resume after it
                (0..=b.len() - sep.len())
                    .rev()
                    .find(|&i| b[i] == sep[0] && b[i..i + sep.len()] == sep[..])
                    .map(|i| (i, i + sep.len()))
            }
            None => (2..b.len())
                .rev()
                .find(|&i| {
                    b[i - 1] == b'\n' && b[i - 2].is_ascii_graphic() && b[i].is_ascii_graphic()
                })
                .map(|i| (i, i)),
        }
    }

    /// The next block of documents, or `None` at the end of the file.
    pub fn next_block(&mut self) -> Result<Option<Block>> {
        loop {
            if self.eof && self.buf.is_empty() {
                return Ok(None);
            }
            if !self.eof {
                self.fill()?;
            }
            let (text, rest) = if self.eof {
                (std::mem::take(&mut self.buf), Vec::new())
            } else {
                match self.cut_point() {
                    Some((end, resume)) => {
                        let rest = self.buf[resume..].to_vec();
                        self.buf.truncate(end);
                        (std::mem::take(&mut self.buf), rest)
                    }
                    None => continue, // one document longer than the buffer: read more
                }
            };
            self.buf = rest;
            let mut lossy = 0;
            let text = match String::from_utf8(text) {
                Ok(s) => s,
                Err(e) => {
                    lossy += 1;
                    String::from_utf8_lossy(e.as_bytes()).into_owned()
                }
            };
            let first_doc = self.docs;
            let docs: Vec<String> = match &self.sep {
                Some(sep) => {
                    // the separator is valid UTF-8 (it came from a &str), so cutting there kept
                    // every document's bytes intact
                    let sep = String::from_utf8_lossy(sep).into_owned();
                    text.split(sep.as_str())
                        .map(str::trim)
                        .filter(|d| !d.is_empty())
                        .map(str::to_string)
                        .collect()
                }
                None if text.is_empty() => Vec::new(),
                // one stream: the chunk is not a document; counted once at the end
                None => vec![text],
            };
            if self.sep.is_some() {
                self.docs += docs.len() as u64;
            }
            if docs.is_empty() && !self.eof {
                continue;
            }
            return Ok(Some(Block {
                docs,
                first_doc,
                lossy,
            }));
        }
    }
}

/// Read up to about `max_bytes` of documents from the start of `path` (for tokenizer training).
/// Stops at the first block boundary past `max_bytes`, so whole documents are returned.
pub fn sample_documents(
    path: &Path,
    separator: Option<&str>,
    max_bytes: u64,
) -> Result<Vec<String>> {
    let block = (max_bytes as usize).clamp(1 << 10, 64 << 20);
    let mut r = DocReader::open(path, separator, block)?;
    let mut docs = Vec::new();
    let mut total = 0u64;
    while let Some(b) = r.next_block()? {
        for d in b.docs {
            if total >= max_bytes {
                return Ok(docs);
            }
            total += d.len() as u64;
            docs.push(d);
        }
        if total >= max_bytes {
            break;
        }
    }
    Ok(docs)
}

/// Writes one split as a sequence of shards of at most `max_tokens` tokens.
struct SplitWriter<'a> {
    dir: &'a Path,
    prefix: &'static str,
    dtype: Dtype,
    max_tokens: u64,
    current: Option<ShardWriter>,
    shards: Vec<ShardInfo>,
    tokens: u64,
    documents: u64,
}

impl<'a> SplitWriter<'a> {
    fn new(dir: &'a Path, prefix: &'static str, dtype: Dtype, max_tokens: u64) -> Self {
        SplitWriter {
            dir,
            prefix,
            dtype,
            max_tokens: max_tokens.max(1),
            current: None,
            shards: Vec::new(),
            tokens: 0,
            documents: 0,
        }
    }

    fn push(&mut self, mut ids: &[u32]) -> Result<()> {
        while !ids.is_empty() {
            let name = format!("{}_{:06}.bin", self.prefix, self.shards.len());
            let w = match &mut self.current {
                Some(w) => w,
                slot @ None => slot.insert(ShardWriter::create(self.dir, &name, self.dtype)?),
            };
            let room = (self.max_tokens - w.tokens()) as usize;
            let n = room.min(ids.len());
            w.push(&ids[..n])?;
            self.tokens += n as u64;
            ids = &ids[n..];
            if w.tokens() >= self.max_tokens {
                self.close_current()?;
            }
        }
        Ok(())
    }

    fn close_current(&mut self) -> Result<()> {
        if let Some(w) = self.current.take() {
            self.shards.push(w.finish()?);
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Split> {
        self.close_current()?;
        Ok(Split {
            tokens: self.tokens,
            documents: self.documents,
            shards: self.shards,
        })
    }
}

/// Encode documents in parallel; returns one id vector per document, EOS appended.
fn encode_docs(tok: &Tokenizer, docs: &[&str], eos: Option<u32>) -> Vec<Vec<u32>> {
    if docs.is_empty() {
        return Vec::new();
    }
    let group = docs.len().div_ceil(rayon::current_num_threads() * 4).max(1);
    let groups: Vec<Vec<Vec<u32>>> = docs
        .par_chunks(group)
        .map(|g| {
            let mut enc = tok.encoder();
            g.iter()
                .map(|d| {
                    let mut v = Vec::with_capacity(d.len() / 3 + 1);
                    enc.encode_into(d, &mut v, false);
                    v.extend(eos);
                    v
                })
                .collect()
        })
        .collect();
    groups.into_iter().flatten().collect()
}

/// Read `path` on a background thread and hand each block to `f`, in order. Returns
/// (bytes read, sha256).
fn stream_blocks(
    path: &Path,
    separator: Option<&str>,
    block_bytes: usize,
    mut f: impl FnMut(Block) -> Result<()>,
) -> Result<(u64, String)> {
    let mut reader = DocReader::open(path, separator, block_bytes)?;
    std::thread::scope(|s| {
        let (tx, rx) = mpsc::sync_channel::<Result<Block>>(2);
        let handle = s.spawn(move || {
            loop {
                match reader.next_block() {
                    Ok(Some(b)) => {
                        if tx.send(Ok(b)).is_err() {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
            reader
        });
        let mut result = Ok(());
        for b in rx {
            match b.and_then(&mut f) {
                Ok(()) => {}
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        // the receiver is dropped here (loop ended), so the reader stops at its next send
        let reader = handle
            .join()
            .map_err(|_| Error("the reader thread panicked".into()))?;
        result.map(|()| (reader.bytes_read(), reader.sha256()))
    })
}

/// Tokenize `opts.train_input` (and `opts.val_input`) into `out_dir`: shards, `tokenizer.json`
/// and `manifest.json`. `out_dir` is created if needed.
pub fn build(tok: &Tokenizer, opts: &BuildOptions, out_dir: &Path) -> Result<BuildReport> {
    let t0 = Instant::now();
    if opts.val_every > 0 && opts.separator.is_none() {
        return Err(Error(
            "val_every holds out documents, but without a separator the file has no documents"
                .into(),
        ));
    }
    if opts.val_input.is_none() && opts.val_every == 0 {
        return Err(Error(
            "no validation data: give a separate validation file or hold out every Nth document"
                .into(),
        ));
    }
    let eos = match &opts.eos_token {
        None => None,
        Some(name) => Some(tok.special_token_id(name).ok_or_else(|| {
            Error(format!(
                "the tokenizer has no special token {name:?} to use as end-of-document; its \
                 special tokens are {:?}",
                tok.special_tokens()
                    .iter()
                    .map(|s| &s.0)
                    .collect::<Vec<_>>()
            ))
        })?),
    };
    std::fs::create_dir_all(out_dir).map_err(|e| Error(format!("{}: {e}", out_dir.display())))?;
    let vocab = tok.vocab_size();
    let dtype = Dtype::for_vocab(vocab);
    let tok_json = tok.to_json();
    let tok_sha = crate::sha256::sha256_hex(tok_json.as_bytes());
    std::fs::write(out_dir.join(crate::TOKENIZER_FILE), &tok_json)?;

    let mut train = SplitWriter::new(out_dir, "train", dtype, opts.shard_tokens);
    let mut val = SplitWriter::new(out_dir, "val", dtype, opts.shard_tokens);
    let sep = opts.separator.as_deref();
    let mut lossy = 0u64;
    let mut sources = Vec::new();
    let mut total_bytes = 0u64;

    // ---- the train input (possibly holding out every Nth document) ----
    let n = opts.val_every;
    let mut stream_docs = 0u64;
    let (bytes, sha) = stream_blocks(&opts.train_input, sep, opts.block_bytes, |b| {
        lossy += b.lossy;
        let docs: Vec<&str> = b.docs.iter().map(String::as_str).collect();
        let ids = encode_docs(tok, &docs, eos);
        if sep.is_none() {
            stream_docs = 1;
            for v in &ids {
                train.push(v)?;
            }
            return Ok(());
        }
        for (k, v) in ids.iter().enumerate() {
            let i = b.first_doc + k as u64;
            let w = if n > 0 && i % n == n - 1 {
                &mut val
            } else {
                &mut train
            };
            w.push(v)?;
            w.documents += 1;
        }
        Ok(())
    })?;
    if sep.is_none() {
        train.documents = stream_docs;
    }
    total_bytes += bytes;
    sources.push(Source {
        path: opts.train_input.display().to_string(),
        bytes,
        sha256: sha,
        split: if n > 0 { "train+val" } else { "train" }.into(),
    });

    // ---- a separate validation file ----
    if let Some(vp) = &opts.val_input {
        let mut any = false;
        let (bytes, sha) = stream_blocks(vp, sep, opts.block_bytes, |b| {
            lossy += b.lossy;
            let docs: Vec<&str> = b.docs.iter().map(String::as_str).collect();
            for v in encode_docs(tok, &docs, eos) {
                val.push(&v)?;
                if sep.is_some() {
                    val.documents += 1;
                }
                any = true;
            }
            Ok(())
        })?;
        if sep.is_none() && any {
            val.documents += 1;
        }
        total_bytes += bytes;
        sources.push(Source {
            path: vp.display().to_string(),
            bytes,
            sha256: sha,
            split: "val".into(),
        });
    }

    let train = train.finish()?;
    let val = val.finish()?;
    if train.tokens == 0 {
        return Err(Error("the train split is empty".into()));
    }
    if val.tokens == 0 {
        return Err(Error("the validation split is empty".into()));
    }
    let manifest = Manifest {
        dtype,
        vocab_size: vocab,
        eos_id: eos,
        separator: opts.separator.clone(),
        tokenizer_file: crate::TOKENIZER_FILE.into(),
        tokenizer_sha256: tok_sha,
        sources,
        val_every: n,
        train,
        val,
    };
    manifest.save(out_dir)?;
    Ok(BuildReport {
        manifest,
        bytes_read: total_bytes,
        secs: t0.elapsed().as_secs_f64(),
        lossy_blocks: lossy,
    })
}
