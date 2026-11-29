// SPDX-License-Identifier: Apache-2.0
//! `hipml loop-import`: the calibrated MTP head, safetensors to GGUF.
//!
//! The looped checkpoint ships `model-mtp.safetensors` (BF16, 15 tensors).
//! hipml's drafter is GGUF-driven on both the CPU reference and the engine, so
//! the head is converted once instead of growing a second loader:
//!
//! ```text
//! hipml loop-import --mtp model-mtp.safetensors --out loop-mtp.gguf
//! hipml serve --gguf ... --loop-passes 3 --loop-adapter ckpt.safetensors \
//!             --loop-mtp loop-mtp.gguf
//! ```
//!
//! The payload is copied byte for byte under the names the inline `blk.64`
//! block already uses, so `Model::load_sidecar` accepts it unchanged (it widens
//! BF16 to F32 where a kernel has no BF16 body). A tensor the file should have
//! but does not is reported by name rather than skipped.

use std::io::Write;

use hipml_core::gguf::Gguf;
use hipml_core::gguf_write::{write_gguf, WTensor};
use hipml_core::quant::TensorType;
use hipml_core::safetensors::{Dtype, SafeTensors};

/// `(safetensors name, GGUF name)`, in the order the write-up lists them.
const MAP: [(&str, &str); 15] = [
    ("mtp.fc.weight", "blk.64.nextn.eh_proj.weight"),
    (
        "mtp.pre_fc_norm_embedding.weight",
        "blk.64.nextn.enorm.weight",
    ),
    ("mtp.pre_fc_norm_hidden.weight", "blk.64.nextn.hnorm.weight"),
    ("mtp.norm.weight", "blk.64.nextn.shared_head_norm.weight"),
    (
        "mtp.layers.0.input_layernorm.weight",
        "blk.64.attn_norm.weight",
    ),
    (
        "mtp.layers.0.post_attention_layernorm.weight",
        "blk.64.post_attention_norm.weight",
    ),
    (
        "mtp.layers.0.self_attn.q_proj.weight",
        "blk.64.attn_q.weight",
    ),
    (
        "mtp.layers.0.self_attn.k_proj.weight",
        "blk.64.attn_k.weight",
    ),
    (
        "mtp.layers.0.self_attn.v_proj.weight",
        "blk.64.attn_v.weight",
    ),
    (
        "mtp.layers.0.self_attn.o_proj.weight",
        "blk.64.attn_output.weight",
    ),
    (
        "mtp.layers.0.self_attn.q_norm.weight",
        "blk.64.attn_q_norm.weight",
    ),
    (
        "mtp.layers.0.self_attn.k_norm.weight",
        "blk.64.attn_k_norm.weight",
    ),
    (
        "mtp.layers.0.mlp.gate_proj.weight",
        "blk.64.ffn_gate.weight",
    ),
    ("mtp.layers.0.mlp.up_proj.weight", "blk.64.ffn_up.weight"),
    (
        "mtp.layers.0.mlp.down_proj.weight",
        "blk.64.ffn_down.weight",
    ),
];

pub fn run(args: &[String]) -> i32 {
    let mut mtp = String::new();
    let mut out = String::new();
    let mut i = 0;
    while i < args.len() {
        let need = |i: usize| -> Result<&str, String> {
            args.get(i + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("{} needs a value", args[i]))
        };
        match args[i].as_str() {
            "--mtp" => {
                mtp = need(i).unwrap_or_default().to_string();
                i += 2;
            }
            "--out" => {
                out = need(i).unwrap_or_default().to_string();
                i += 2;
            }
            "--help" | "-h" => break,
            other => {
                eprintln!("loop-import: unknown flag {other}");
                return 2;
            }
        }
    }
    if mtp.is_empty() || out.is_empty() {
        println!("usage: hipml loop-import --mtp <model-mtp.safetensors> --out <loop-mtp.gguf>");
        return 2;
    }
    match convert(&mtp, &out) {
        Ok(n) => {
            println!("wrote {out} ({n} tensors)");
            0
        }
        Err(e) => {
            eprintln!("loop-import: {e}");
            1
        }
    }
}

fn convert(mtp: &str, out: &str) -> Result<usize, String> {
    let st = SafeTensors::open(mtp).map_err(|e| format!("{mtp}: {e}"))?;
    let mut tensors = Vec::with_capacity(MAP.len());
    for (src, dst) in MAP {
        let e = st
            .entry(src)
            .map_err(|_| format!("{mtp}: missing tensor {src}"))?;
        let ty = match e.dtype {
            Dtype::Bf16 => TensorType::BF16,
            Dtype::F32 => TensorType::F32,
            other => {
                return Err(format!(
                    "{src}: dtype {other:?} has no GGUF equivalent here (BF16/F32 only)"
                ))
            }
        };
        let raw = st.raw(src).map_err(|e| format!("{src}: {e}"))?;
        tensors.push(WTensor {
            name: dst.to_string(),
            shape: e.shape.clone(),
            ty,
            data: raw,
        });
    }
    // No metadata: the drafter reads these tensors by name only.
    write_gguf(out, &[], &tensors).map_err(|e| format!("{out}: {e}"))?;
    // Read it back with the engine's own reader, so a writer bug fails here and
    // not at the first drafter step.
    let mut g = Gguf::open(out).map_err(|e| format!("{out}: {e}"))?;
    for (_, dst) in MAP {
        g.read_tensor(dst).map_err(|e| format!("{out}: {e}"))?;
    }
    std::io::stdout().flush().ok();
    Ok(tensors.len())
}
