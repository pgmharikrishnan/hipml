// SPDX-License-Identifier: Apache-2.0
//! Host-side foundation for hipml: tensors, deterministic RNG, reference kernels
//! and the parity harness.
//!
//! No external crates. Every kernel in `hipml-kernels` has a reference
//! implementation here with the same signature and the same memory layout, so a
//! device result can be compared against it directly.

pub mod attention;
pub mod attn_parity;
pub mod cache;
pub mod chat;
pub mod chat_request;
pub mod config;
pub mod delta;
pub mod gen;
pub mod gguf;
pub mod gguf_value;
pub mod gguf_write;
pub mod hook;
pub mod json;
pub mod kv;
pub mod looped;
pub mod loopfold;
pub mod loopload;
pub mod loopw;
pub mod mat;
pub mod mmap;
pub mod model;
pub mod moe;
pub mod mtp;
pub mod ops;
pub mod parity;
pub mod parity_kv;
pub mod prefill_parity;
pub mod prefix_cache;
pub mod quant;
pub mod quant_parity;
pub mod rng;
pub mod safetensors;
pub mod synth;
pub mod tensor;
pub mod tokenizer;
pub mod tool_json;
pub mod unicode_tables;

pub use kv::KvDtype;
pub use parity::{compare, OpCase, Stats, Tol};
pub use rng::Rng;
pub use tensor::Tensor;
