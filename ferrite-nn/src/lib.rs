//! ferrite-nn: a GPT-2 architecture (with switchable Llama-style upgrades: RMSNorm, RoPE, SwiGLU,
//! grouped-query attention, bias-free Linear layers), AdamW and training utilities built on ferrite-core.
//!
//! The model is assembled from [`layers`] ([`Linear`], [`Embedding`], norms, attention, MLPs),
//! each a [`Module`] that lists its named parameters; [`Module::freeze`] freezes parameters by
//! name prefix (see [`module`]).
//!
//! Inference: [`Gpt::generate_with`] / [`Gpt::stream`] (one sequence, streaming) and
//! [`Gpt::generate_batch`] / [`Gpt::stream_batch`] (many sequences of different lengths on a
//! [`BatchKvCache`]) take a [`SamplingConfig`] (temperature, top-k, top-p, repetition penalty,
//! stop tokens, seed); see [`generation`] and [`sampling`].
//!
//! Parameter-efficient fine-tuning: [`lora`] attaches LoRA / RSLoRA adapters to chosen layers of a
//! [`Gpt`] ([`Gpt::add_lora`]), merges them back and saves adapter-only files; [`sft`] builds
//! loss-masked prompt/response examples for supervised fine-tuning ([`Gpt::loss_masked`]).

pub mod checkpoint;
pub mod generation;
pub mod gpt;
pub mod hf;
pub mod kv_cache;
pub mod layers;
pub mod lora;
pub mod module;
pub mod optim;
pub mod sampling;
pub mod sft;

pub use generation::{BatchStream, FinishReason, GenerateError, Generation, TokenStream};
pub use gpt::{Arch, Block, Config, Gpt, Mlp, Norm, Pos, ROPE_BASE};
pub use kv_cache::{BatchKvCache, KvCache};
pub use layers::{
    CausalSelfAttention, Embedding, FeedForward, GeluMlp, LayerNorm, Linear, NormLayer, RmsNorm,
    SwiGluMlp,
};
pub use lora::{LoraAdapter, LoraConfig, LoraTarget};
pub use module::Module;
pub use optim::{AdamW, NonFiniteGrad, clip_grad_norm, cosine_lr};
pub use sampling::{SampleRng, SamplingConfig};
pub use sft::IGNORE_INDEX;
