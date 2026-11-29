// SPDX-License-Identifier: Apache-2.0
//! Synthetic fixtures for the looped parity cases: a tiny Qwen3.5-shaped GGUF
//! and a matching adapter safetensors, both generated deterministically.
//!
//! The shapes are miniature (`D = 64`, `head_dim = 16`) but the layer count and
//! the full-attention mask are the real ones, because the looped retrofit is
//! defined in absolute layer indices 24..40 and 40..52.

use std::io::{self, Write};
use std::path::Path;

use crate::gguf_write::{write_gguf, WTensor, WVal};
use crate::loopw::{LoopConfig, CORE_END, CORE_START, SITES, SLOTS};
use crate::quant::TensorType;
use crate::rng::Rng;

/// Miniature model dimensions.
pub const D: usize = 64;
pub const N_LAYER: usize = 64;
pub const N_FF: usize = 96;
pub const N_HEAD: usize = 4;
pub const N_KV: usize = 2;
pub const HEAD_DIM: usize = 16;
pub const N_VOCAB: usize = 64;
pub const SSM_CONV: usize = 4;
pub const SSM_STATE: usize = 8;
pub const SSM_GROUPS: usize = 2;
pub const SSM_DT: usize = 2;
pub const SSM_INNER: usize = SSM_DT * SSM_STATE;

fn conv_channels() -> usize {
    SSM_STATE * SSM_GROUPS * 2 + (SSM_INNER / SSM_DT) * SSM_DT
}

fn head_v() -> usize {
    SSM_INNER / SSM_DT
}

/// `(i + 1) % 4 != 0`: the stock Qwen3.8 mask, full attention on 3, 7, ... 63.
pub fn is_recr(i: usize) -> bool {
    (i + 1) % 4 != 0
}

struct Tensors {
    out: Vec<(String, Vec<u64>, Vec<f32>)>,
}

impl Tensors {
    fn new() -> Tensors {
        Tensors { out: Vec::new() }
    }

    fn mat(&mut self, name: &str, rows: usize, cols: usize, rng: &mut Rng, scale: f32) {
        let data = (0..rows * cols).map(|_| rng.uniform() * scale).collect();
        self.out
            .push((name.to_string(), vec![rows as u64, cols as u64], data));
    }

    fn vec1(&mut self, name: &str, n: usize, value: f32) {
        self.out
            .push((name.to_string(), vec![n as u64], vec![value; n]));
    }
}

/// Write the tiny model. Returns the path.
pub fn write_model(path: impl AsRef<Path>) -> io::Result<()> {
    let mut rng = Rng::new(0x5EED_1931);
    let mut t = Tensors::new();
    t.mat("token_embd.weight", N_VOCAB, D, &mut rng, 0.2);
    t.vec1("output_norm.weight", D, 1.0);
    t.mat("output.weight", N_VOCAB, D, &mut rng, 0.2);
    for i in 0..N_LAYER {
        t.vec1(&format!("blk.{i}.attn_norm.weight"), D, 1.0);
        t.vec1(&format!("blk.{i}.post_attention_norm.weight"), D, 1.0);
        t.mat(&format!("blk.{i}.ffn_gate.weight"), N_FF, D, &mut rng, 0.15);
        t.mat(&format!("blk.{i}.ffn_up.weight"), N_FF, D, &mut rng, 0.15);
        t.mat(&format!("blk.{i}.ffn_down.weight"), D, N_FF, &mut rng, 0.15);
        if is_recr(i) {
            let ch = conv_channels();
            t.mat(&format!("blk.{i}.attn_qkv.weight"), ch, D, &mut rng, 0.15);
            t.mat(
                &format!("blk.{i}.attn_gate.weight"),
                SSM_INNER,
                D,
                &mut rng,
                0.15,
            );
            t.mat(
                &format!("blk.{i}.ssm_alpha.weight"),
                SSM_DT,
                D,
                &mut rng,
                0.15,
            );
            t.mat(
                &format!("blk.{i}.ssm_beta.weight"),
                SSM_DT,
                D,
                &mut rng,
                0.15,
            );
            t.mat(
                &format!("blk.{i}.ssm_out.weight"),
                D,
                SSM_INNER,
                &mut rng,
                0.15,
            );
            t.vec1(&format!("blk.{i}.ssm_conv1d.weight"), SSM_CONV * ch, 0.1);
            t.vec1(&format!("blk.{i}.ssm_dt.bias"), SSM_DT, 0.0);
            t.vec1(&format!("blk.{i}.ssm_a"), SSM_DT, -0.5);
            t.vec1(&format!("blk.{i}.ssm_norm.weight"), head_v(), 1.0);
        } else {
            t.mat(
                &format!("blk.{i}.attn_q.weight"),
                N_HEAD * HEAD_DIM * 2,
                D,
                &mut rng,
                0.15,
            );
            t.mat(
                &format!("blk.{i}.attn_k.weight"),
                N_KV * HEAD_DIM,
                D,
                &mut rng,
                0.15,
            );
            t.mat(
                &format!("blk.{i}.attn_v.weight"),
                N_KV * HEAD_DIM,
                D,
                &mut rng,
                0.15,
            );
            t.mat(
                &format!("blk.{i}.attn_output.weight"),
                D,
                N_HEAD * HEAD_DIM,
                &mut rng,
                0.15,
            );
            t.vec1(&format!("blk.{i}.attn_q_norm.weight"), HEAD_DIM, 1.0);
            t.vec1(&format!("blk.{i}.attn_k_norm.weight"), HEAD_DIM, 1.0);
        }
    }

    let mask: Vec<bool> = (0..N_LAYER).map(is_recr).collect();
    let kv = vec![
        ("general.architecture".into(), WVal::Str("qwen35".into())),
        ("qwen35.block_count".into(), WVal::U32(N_LAYER as u32)),
        ("qwen35.embedding_length".into(), WVal::U32(D as u32)),
        ("qwen35.feed_forward_length".into(), WVal::U32(N_FF as u32)),
        (
            "qwen35.attention.head_count".into(),
            WVal::U32(N_HEAD as u32),
        ),
        (
            "qwen35.attention.head_count_kv".into(),
            WVal::U32(N_KV as u32),
        ),
        (
            "qwen35.attention.key_length".into(),
            WVal::U32(HEAD_DIM as u32),
        ),
        (
            "qwen35.attention.layer_norm_rms_epsilon".into(),
            WVal::F32(1e-6),
        ),
        ("qwen35.rope.freq_base".into(), WVal::F32(10_000.0)),
        (
            "qwen35.rope.dimension_count".into(),
            WVal::U32(HEAD_DIM as u32),
        ),
        (
            "qwen35.attention.recurrent_layers".into(),
            WVal::ArrBool(mask),
        ),
        ("qwen35.ssm.conv_kernel".into(), WVal::U32(SSM_CONV as u32)),
        ("qwen35.ssm.state_size".into(), WVal::U32(SSM_STATE as u32)),
        (
            "qwen35.ssm.group_count".into(),
            WVal::U32(SSM_GROUPS as u32),
        ),
        ("qwen35.ssm.time_step_rank".into(), WVal::U32(SSM_DT as u32)),
        ("qwen35.ssm.inner_size".into(), WVal::U32(SSM_INNER as u32)),
        ("qwen35.context_length".into(), WVal::U32(512)),
    ];
    let payloads: Vec<Vec<u8>> = t
        .out
        .iter()
        .map(|(_, _, data)| {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            bytes
        })
        .collect();
    let wt: Vec<WTensor<'_>> = t
        .out
        .iter()
        .zip(&payloads)
        .map(|((name, shape, _), data)| WTensor {
            name: name.clone(),
            shape: shape.clone(),
            ty: TensorType::F32,
            data,
        })
        .collect();
    write_gguf(path, &kv, &wt)?;
    Ok(())
}

/// Write an adapter checkpoint matching `lc` for the miniature model. `gain`
/// scales every tensor: 0 writes a checkpoint that must be an exact identity,
/// 1 a realistic non-zero one.
pub fn write_adapter(path: impl AsRef<Path>, lc: &LoopConfig, gain: f32) -> io::Result<()> {
    let mut rng = Rng::new(0xA0D9_1931);
    let mut t = Tensors::new();
    let r = lc.lora_rank;
    let rm = lc.mixer_rank;
    let re = lc.entry_rank;
    t.vec1("workspace_entry.norm_s.weight", D, 1.0);
    t.vec1("workspace_entry.norm_a.weight", D, 1.0);
    t.mat("workspace_entry.entry_a", re, 2 * D, &mut rng, 0.1 * gain);
    t.mat("workspace_entry.entry_b", D, re, &mut rng, 0.1 * gain);
    for name in ["workspace_entry.g_state_base", "workspace_entry.g_mix_base"] {
        t.vec1(name, D, 0.05 * gain);
    }
    for name in [
        "workspace_entry.g_state_pass",
        "workspace_entry.g_state_rem",
        "workspace_entry.g_mix_pass",
        "workspace_entry.g_mix_rem",
    ] {
        t.mat(name, SLOTS, D, &mut rng, 0.01 * gain);
    }
    for i in 0..(CORE_END - CORE_START) {
        let p = format!("core_steps.{i}.mixer.");
        t.vec1(&format!("{p}norm.weight"), D, 1.0);
        t.mat(&format!("{p}mix_a"), rm, D, &mut rng, 0.1 * gain);
        t.mat(&format!("{p}mix_b"), D, rm, &mut rng, 0.1 * gain);
        t.vec1(&format!("{p}gamma"), D, 0.05 * gain);
        t.vec1(&format!("{p}delta_kappa"), D, 0.05 * gain);
        for name in ["gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"] {
            t.mat(&format!("{p}{name}"), SLOTS, D, &mut rng, 0.01 * gain);
        }
        write_sites(
            &mut t,
            &mut rng,
            &format!("core_steps.{i}.layer"),
            r,
            gain,
            true,
        );
    }
    for j in 0..lc.coda_lora_layers {
        write_sites(&mut t, &mut rng, &format!("coda.{j}"), r, gain, false);
    }
    write_safetensors(path, &t.out)
}

fn write_sites(t: &mut Tensors, rng: &mut Rng, pfx: &str, r: usize, gain: f32, gated: bool) {
    for site in SITES {
        let n_in = match site {
            crate::hook::Site::MlpDown => N_FF,
            crate::hook::Site::AttnO => N_HEAD * HEAD_DIM,
            crate::hook::Site::SsmOut => SSM_INNER,
            _ => D,
        };
        let n_out = match site {
            crate::hook::Site::MlpUp => N_FF,
            crate::hook::Site::AttnQ => N_HEAD * HEAD_DIM * 2,
            crate::hook::Site::AttnK | crate::hook::Site::AttnV => N_KV * HEAD_DIM,
            crate::hook::Site::SsmQkv => conv_channels(),
            crate::hook::Site::SsmBeta | crate::hook::Site::SsmAlpha => SSM_DT,
            _ => D,
        };
        t.mat(
            &format!("{pfx}.{}.lora_a", site.name()),
            r,
            n_in,
            rng,
            0.1 * gain,
        );
        t.mat(
            &format!("{pfx}.{}.lora_b", site.name()),
            n_out,
            r,
            rng,
            0.1 * gain,
        );
        if gated {
            t.mat(
                &format!("{pfx}.{}.pass_delta", site.name()),
                SLOTS,
                r,
                rng,
                0.05 * gain,
            );
            t.mat(
                &format!("{pfx}.{}.rem_delta", site.name()),
                SLOTS,
                r,
                rng,
                0.05 * gain,
            );
        }
    }
}

/// Write a safetensors file from `(name, shape, f32 data)` triples.
pub fn write_safetensors(
    path: impl AsRef<Path>,
    tensors: &[(String, Vec<u64>, Vec<f32>)],
) -> io::Result<()> {
    let mut header = String::from("{");
    let mut blob = Vec::new();
    for (i, (name, shape, data)) in tensors.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let start = blob.len();
        for v in data {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{}]}}",
            dims.join(","),
            blob.len()
        ));
    }
    header.push('}');
    let mut f = std::fs::File::create(path)?;
    f.write_all(&(header.len() as u64).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    f.write_all(&blob)?;
    Ok(())
}
