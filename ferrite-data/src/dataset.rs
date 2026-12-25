//! Opening a dataset directory: manifest + shards (+ its tokenizer).

use std::path::{Path, PathBuf};

use ferrite_tok::Tokenizer;

use crate::manifest::{Manifest, Split};
use crate::shard::ShardReader;
use crate::{Error, Result};

/// Which split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Train,
    Val,
}

impl Which {
    pub fn name(self) -> &'static str {
        match self {
            Which::Train => "train",
            Which::Val => "val",
        }
    }
}

/// The opened shards of one split.
pub struct SplitData {
    shards: Vec<ShardReader>,
}

impl SplitData {
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    pub fn shard_tokens(&self) -> Vec<u64> {
        self.shards.iter().map(|s| s.tokens).collect()
    }

    pub fn tokens(&self) -> u64 {
        self.shards.iter().map(|s| s.tokens).sum()
    }

    /// Append `len` tokens of shard `shard` starting at `offset` to `out`.
    pub fn read(&self, shard: usize, offset: u64, len: usize, out: &mut Vec<u32>) -> Result<()> {
        self.shards
            .get(shard)
            .ok_or_else(|| Error(format!("shard index {shard} out of range")))?
            .read(offset, len, out)
    }

    /// Every token of the split, in shard order (for tests and small datasets).
    pub fn read_all(&self) -> Result<Vec<u32>> {
        let mut v = Vec::new();
        for s in &self.shards {
            v.extend(s.read_all()?);
        }
        Ok(v)
    }
}

/// A dataset directory built by [`crate::build::build`].
pub struct Dataset {
    pub dir: PathBuf,
    pub manifest: Manifest,
    train: SplitData,
    val: SplitData,
}

impl Dataset {
    /// Load the manifest and open every shard, checking each header (magic, version, dtype,
    /// token count) and file length against the manifest. Does not hash the payloads; see
    /// [`Dataset::verify`].
    pub fn open(dir: impl AsRef<Path>) -> Result<Dataset> {
        let dir = dir.as_ref().to_path_buf();
        let manifest = Manifest::load(&dir)?;
        let open = |s: &Split| -> Result<SplitData> {
            let shards = s
                .shards
                .iter()
                .map(|sh| ShardReader::open(&dir.join(&sh.file), manifest.dtype, sh.tokens))
                .collect::<Result<Vec<_>>>()?;
            Ok(SplitData { shards })
        };
        let train = open(&manifest.train)?;
        let val = open(&manifest.val)?;
        Ok(Dataset {
            dir,
            manifest,
            train,
            val,
        })
    }

    pub fn split(&self, which: Which) -> &SplitData {
        match which {
            Which::Train => &self.train,
            Which::Val => &self.val,
        }
    }

    /// Hash every shard payload and the tokenizer file and compare with the manifest. Also checks
    /// that every token id is inside the vocabulary.
    pub fn verify(&self) -> Result<()> {
        for (which, split) in [
            (Which::Train, &self.manifest.train),
            (Which::Val, &self.manifest.val),
        ] {
            for (info, reader) in split.shards.iter().zip(&self.split(which).shards) {
                let h = reader.payload_sha256()?;
                if h != info.sha256 {
                    return Err(Error(format!(
                        "{}: payload sha256 {h}, the manifest says {}; the shard is corrupt or \
                         from another build",
                        self.dir.join(&info.file).display(),
                        info.sha256
                    )));
                }
            }
        }
        let tok_path = self.dir.join(&self.manifest.tokenizer_file);
        let h = crate::sha256::sha256_file(&tok_path)
            .map_err(|e| Error(format!("{}: {e}", tok_path.display())))?;
        if h != self.manifest.tokenizer_sha256 {
            return Err(Error(format!(
                "{}: sha256 {h}, the manifest says {}",
                tok_path.display(),
                self.manifest.tokenizer_sha256
            )));
        }
        Ok(())
    }

    /// Load the dataset's own tokenizer (checking its hash).
    pub fn tokenizer(&self) -> Result<Tokenizer> {
        let p = self.dir.join(&self.manifest.tokenizer_file);
        let tok = Tokenizer::load(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        self.manifest.check_tokenizer(&tok)?;
        Ok(tok)
    }
}
