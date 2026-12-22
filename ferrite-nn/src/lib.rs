//! ferrite-nn: a GPT-2 architecture, AdamW and training utilities built on ferrite-core.

pub mod checkpoint;
pub mod gpt;
pub mod hf;
pub mod kv_cache;
pub mod optim;

pub use gpt::{Config, Gpt};
pub use kv_cache::KvCache;
pub use optim::{AdamW, clip_grad_norm, cosine_lr};
