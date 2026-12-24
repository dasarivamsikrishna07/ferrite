//! ferrite-nn: a GPT-2 architecture (with switchable Llama-style upgrades: RMSNorm, RoPE, SwiGLU,
//! grouped-query attention, bias-free Linear layers), AdamW and training utilities built on ferrite-core.

pub mod checkpoint;
pub mod gpt;
pub mod hf;
pub mod kv_cache;
pub mod optim;

pub use gpt::{Arch, Config, Gpt, Mlp, Norm, Pos, ROPE_BASE};
pub use kv_cache::KvCache;
pub use optim::{AdamW, NonFiniteGrad, clip_grad_norm, cosine_lr};
