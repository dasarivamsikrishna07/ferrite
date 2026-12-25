//! ferrite-nn: a GPT-2 architecture (with switchable Llama-style upgrades: RMSNorm, RoPE, SwiGLU,
//! grouped-query attention, bias-free Linear layers), AdamW and training utilities built on ferrite-core.
//!
//! The model is assembled from [`layers`] ([`Linear`], [`Embedding`], norms, attention, MLPs),
//! each a [`Module`] that lists its named parameters; [`Module::freeze`] freezes parameters by
//! name prefix (see [`module`]).

pub mod checkpoint;
pub mod gpt;
pub mod hf;
pub mod kv_cache;
pub mod layers;
pub mod lora;
pub mod module;
pub mod optim;
pub mod sft;

pub use gpt::{Arch, Block, Config, Gpt, Mlp, Norm, Pos, ROPE_BASE};
pub use kv_cache::KvCache;
pub use layers::{
    CausalSelfAttention, Embedding, FeedForward, GeluMlp, LayerNorm, Linear, NormLayer, RmsNorm,
    SwiGluMlp,
};
pub use lora::{LoraAdapter, LoraConfig, LoraTarget};
pub use module::Module;
pub use optim::{AdamW, NonFiniteGrad, clip_grad_norm, cosine_lr};
pub use sft::IGNORE_INDEX;
