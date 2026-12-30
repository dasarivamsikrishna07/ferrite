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
//! stop tokens, seed); see [`generation`] and [`sampling`]. [`speculative`] decodes one sequence
//! with a small draft model proposing tokens that the target verifies in one pass, with exactly
//! the target's output distribution (token-for-token identical output when greedy).
//!
//! Quantized CPU inference: [`QuantGpt`] ([`quant`]) holds weight-only INT8 / INT4 matrices, runs
//! the same KV-cache generation API (both implement [`Decoder`]) and saves to its own safetensors
//! format; [`eval::perplexity`] scores any [`Decoder`] on a token sequence.
//!
//! Parameter-efficient fine-tuning: [`lora`] attaches LoRA / RSLoRA adapters to chosen layers of a
//! [`Gpt`] ([`Gpt::add_lora`]), merges them back and saves adapter-only files; [`sft`] builds
//! loss-masked prompt/response examples for supervised fine-tuning ([`Gpt::loss_masked`]).
//!
//! Mixed precision (fp16 GEMMs on a GPU, `ferrite_core::precision`): [`amp`] holds the dynamic
//! [`LossScaler`]; [`clip_grad_norm_scaled`] unscales and clips the gradients in one pass.

pub mod amp;
pub mod checkpoint;
pub mod eval;
pub mod generation;
pub mod gpt;
pub mod hf;
pub mod kv_cache;
pub mod layers;
pub mod lora;
pub mod module;
pub mod optim;
pub mod quant;
pub mod sampling;
pub mod sft;
pub mod speculative;

pub use amp::{LossScaler, ScaleChange};
pub use generation::{BatchStream, FinishReason, GenerateError, Generation, TokenStream};
pub use gpt::{Arch, Block, Config, Gpt, Mlp, Norm, Pos, ROPE_BASE};
pub use kv_cache::{BatchKvCache, Decoder, KvCache};
pub use layers::{
    CausalSelfAttention, Embedding, FeedForward, GeluMlp, LayerNorm, Linear, NormLayer, RmsNorm,
    SwiGluMlp,
};
pub use lora::{LoraAdapter, LoraConfig, LoraTarget};
pub use module::Module;
pub use optim::{AdamW, NonFiniteGrad, clip_grad_norm, clip_grad_norm_scaled, cosine_lr};
pub use quant::{QuantGpt, QuantSpec};
pub use sampling::{SampleRng, SamplingConfig};
pub use sft::IGNORE_INDEX;
pub use speculative::{SpecStats, SpecStream};
