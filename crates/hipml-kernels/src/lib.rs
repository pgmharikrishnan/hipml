// SPDX-License-Identifier: Apache-2.0
//! The kernel manifest: the one table that maps an op to its HIP entry point and
//! launch geometry.
//!
//! Adding a kernel means adding a `.hip` source, a reference in `hipml-core`, a
//! parity case, and a row here. The CLI walks this table, so nothing can be
//! launched that is not also testable.

use std::path::PathBuf;

pub mod attn_gpu;
pub mod attn_ops;
#[cfg(feature = "hip")]
pub mod kvbench;
pub mod launch;
#[cfg(feature = "hip")]
pub mod ssm;
#[cfg(feature = "hip")]
mod ssm_batch_ops;
#[cfg(feature = "hip")]
mod ssm_chunk;
#[cfg(feature = "hip")]
mod ssm_cols;
#[cfg(feature = "hip")]
#[path = "ssm_cols_rows.rs"]
mod ssm_cols_rows;
#[cfg(feature = "hip")]
pub mod ssm_launch;
#[cfg(feature = "hip")]
mod ssm_ops;
#[cfg(feature = "hip")]
mod ssm_rows;

pub use attn_gpu::AttnLayer;
#[cfg(feature = "hip")]
pub mod launch_kv;
pub use launch::Launcher;
#[cfg(feature = "hip")]
pub use launch::MOE_TOP_K_MAX;
/// Values one block of the embedding row-gather kernel covers. Not feature
/// gated: the loader's row arithmetic is host code and the probe checks it
/// without a device.
pub use launch::ROW_BLOCK_VALUES;
#[cfg(feature = "hip")]
pub use launch::{
    gemm_rows_f32, prefill_entry_for_half, prefill_gu_entry, prefill_has_gu, prefill_has_silu,
    prefill_has_xhalf, prefill_resident, prefill_resident_gu, prefill_resident_half,
    prefill_resident_silu, prefill_resident_slices, prefill_resident_split_half,
    prefill_should_split, prefill_split_scratch_cap, prefill_xhalf,
};
#[cfg(feature = "hip")]
pub use launch::{
    gemv_job_kind, gemv_job_tiles, moe_prefill_kind, moe_prefill_padding, row_kind, GemvJob,
    ReadJob, MOE_PREFILL_ROWS, MOE_PREFILL_THREADS, MOE_PREFILL_TILES, MOE_PREFILL_TOKENS,
};
pub use launch::{
    prefill_entry_for, prefill_half, prefill_path, prefill_slices, prefill_v2,
    q5_tile_prefill_enabled, set_prefill_half, set_prefill_path, PrefillPath,
};
#[cfg(feature = "hip")]
pub use launch::{
    GEMV_B_IQ3S, GEMV_B_IQ4NL, GEMV_B_IQ4XS, GEMV_B_Q3K, GEMV_B_Q4K, GEMV_B_Q5K, GEMV_B_Q6K,
    GEMV_B_Q80,
};
#[cfg(feature = "hip")]
pub use launch::{GEMV_JOB_IQ4XS, GEMV_JOB_Q4K, GEMV_JOB_Q5K, GEMV_JOB_Q6K, GEMV_JOB_Q80};

/// Every resident weight format the batched decode can serve: `_b` kind id,
/// the GEMV entry that reads its blocks, and its matrix kind.
///
/// This is the one list. `batch_kind_for`, `batch_kind_entry`,
/// `batch_kind_gemv` and the batched launch's own entry lookup are all derived
/// from it, so a format is added here once and cannot half-exist.
#[cfg(feature = "hip")]
pub const BATCH_RESIDENT: [(i32, &str, hipml_core::mat::Kind); 8] = [
    (launch::GEMV_B_Q4K, "gemv_q4_k", hipml_core::mat::Kind::Q4K),
    (launch::GEMV_B_Q6K, "gemv_q6_k", hipml_core::mat::Kind::Q6K),
    (launch::GEMV_B_Q5K, "gemv_q5_k", hipml_core::mat::Kind::Q5K),
    (launch::GEMV_B_Q80, "gemv_q8_0", hipml_core::mat::Kind::Q8_0),
    (
        launch::GEMV_B_IQ4XS,
        "gemv_iq4_xs",
        hipml_core::mat::Kind::IQ4XS,
    ),
    (
        launch::GEMV_B_IQ4NL,
        "gemv_iq4_nl",
        hipml_core::mat::Kind::IQ4NL,
    ),
    (launch::GEMV_B_Q3K, "gemv_q3_k", hipml_core::mat::Kind::Q3K),
    (
        launch::GEMV_B_IQ3S,
        "gemv_iq3_s",
        hipml_core::mat::Kind::IQ3S,
    ),
];

/// The batched-GEMV kind for a resident matrix kind, when one exists.
#[cfg(feature = "hip")]
pub fn batch_kind_for(kind: hipml_core::mat::Kind) -> Option<i32> {
    BATCH_RESIDENT
        .iter()
        .find(|(_, _, k)| *k == kind)
        .map(|(id, _, _)| *id)
}

/// Without the `hip` feature no batched kernel exists.
#[cfg(not(feature = "hip"))]
pub fn batch_kind_for(_kind: hipml_core::mat::Kind) -> Option<i32> {
    None
}

/// The batched-GEMV kind for a resident GEMV entry name.
#[cfg(feature = "hip")]
pub fn batch_kind_entry(entry: &str) -> Option<i32> {
    BATCH_RESIDENT
        .iter()
        .find(|(_, e, _)| *e == entry)
        .map(|(id, _, _)| *id)
}

/// Without the `hip` feature no batched kernel exists.
#[cfg(not(feature = "hip"))]
pub fn batch_kind_entry(_entry: &str) -> Option<i32> {
    None
}

/// The resident GEMV entry a batched kind was built from.
#[cfg(feature = "hip")]
pub fn batch_kind_gemv(kind: i32) -> Option<&'static str> {
    BATCH_RESIDENT
        .iter()
        .find(|(id, _, _)| *id == kind)
        .map(|(_, e, _)| *e)
}

/// Whether the opt-in WMMA skinny verify path is on (`HIPML_SKINNY=1`).
/// Cached: the verify pass asks once per projection.
pub fn skinny_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HIPML_SKINNY").is_some())
}

thread_local! {
    static EXACT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While the returned guard lives, batched GEMVs on this thread take the
/// exact `_b` kernels even when `HIPML_BATCH_SKINNY` is set. The MTP verify
/// holds one: its R columns are a batch, and the server sets the batch flag
/// process-wide, so at drafts 3 (R = 4) it would otherwise switch to the
/// non-bit-identical tile and stop matching plain greedy.
pub fn exact_scope() -> ExactScope {
    ExactScope(EXACT.with(|e| e.replace(true)))
}

/// Whether an [`exact_scope`] is active on this thread.
pub fn exact_forced() -> bool {
    EXACT.with(|e| e.get())
}

pub struct ExactScope(bool);

impl Drop for ExactScope {
    fn drop(&mut self) {
        EXACT.with(|e| e.set(self.0));
    }
}

/// How a kernel is gridded.
#[derive(Clone, Copy, Debug)]
pub enum KernelKind {
    /// One block per row of the first dimension.
    PerRow { block: u32 },
    /// One block per `rows` output rows, with the x k-tile staged in shared
    /// memory. The kernel's `ROW_TILE`/`BLOCK` defines must match.
    RowTile { rows: u32, block: u32 },
    /// One block per `rows` output rows x `tokens` prompt tokens, dequantising
    /// the weight tile once into shared. The kernel's geometry defines must
    /// match.
    Prefill { rows: u32, tokens: u32, block: u32 },
    /// One warp (or one block) per head.
    PerHead { block: u32 },
    /// One block per head, sized to `head_dim` at launch.
    PerHeadOnDim,
    /// One block per (KV head, contiguous split of positions), 32 * GQA-group
    /// threads. Paired with a reduce kernel, launched from the same arm.
    KvSplit,
    /// 1-D coverage of `n` elements.
    Linear { block: u32 },
    /// Several launches end to end (one whole SSM layer).
    Composite,
    /// Split-K grid sized by the launcher (sequence slices x KV heads).
    SplitK,
    /// No device kernel: this op stays on the host by design.
    HostOnly(&'static str),
}

/// One entry in the manifest.
#[derive(Clone, Copy, Debug)]
pub struct KernelSpec {
    /// Op name, matching the parity case and the reference function.
    pub name: &'static str,
    /// Entry point inside the code object.
    pub entry: &'static str,
    pub kind: KernelKind,
}

pub const KERNELS: &[KernelSpec] = &[
    KernelSpec {
        name: "gemv_f32",
        entry: "gemv_f32",
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "gemv_q4_k",
        entry: "gemv_q4_k",
        // Two rows per warp, 8 warps: 16 rows per block, 16-value lanes,
        // K_TILE 2048 in shared.
        kind: KernelKind::RowTile {
            rows: 16,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_q6_k",
        entry: "gemv_q6_k",
        // Two rows per warp, 8 warps: 16 rows per block, 8-value lanes (Q6_K
        // has more quant bytes per value than Q4_K), K_TILE 2048 in shared.
        kind: KernelKind::RowTile {
            rows: 16,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_q5_k",
        entry: "gemv_q5_k",
        // One row per warp, like gemv_q4_k_r1: Q5_K only appears as a
        // 5120-row ffn_down, and 320 blocks leaves the machine under-occupied.
        kind: KernelKind::RowTile {
            rows: 8,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_q4_k_u4",
        entry: "gemv_q4_k_u4",
        // Same geometry as _r1, one 128-bit load per 16 values instead of four
        // dwords. A/B entry for the load-issue hypothesis.
        kind: KernelKind::RowTile {
            rows: 8,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_q4_k_nt",
        entry: "gemv_q4_k_nt",
        // `_r1` geometry with a streaming (sc1) 128-bit payload load.
        kind: KernelKind::RowTile {
            rows: 8,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_q4_k_split",
        entry: "gemv_q4_k_split",
        // grid.y = splits; the launcher sizes it.
        kind: KernelKind::RowTile {
            rows: 8,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_split_reduce",
        entry: "gemv_split_reduce",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "gemv_q4_k_r1",
        entry: "gemv_q4_k_r1",
        // One row per warp: 8 rows per block, twice the grid of the two-row
        // entry and the same arithmetic.
        kind: KernelKind::RowTile {
            rows: 8,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_q6_k_r1",
        entry: "gemv_q6_k_r1",
        kind: KernelKind::RowTile {
            rows: 8,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_q8_0",
        entry: "gemv_q8_0",
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "gemv_iq4_xs",
        entry: "gemv_iq4_xs",
        // Same geometry as gemv_q4_k: two rows per warp, 16 rows per block,
        // 16-value lanes, K_TILE 2048 in shared.
        kind: KernelKind::RowTile {
            rows: 16,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_iq4_nl",
        entry: "gemv_iq4_nl",
        // Q8_0-style 32-value blocks with the same row tile.
        kind: KernelKind::RowTile {
            rows: 16,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_q3_k",
        entry: "gemv_q3_k",
        // Same geometry as gemv_q4_k: two rows per warp, 16 rows per block,
        // 16-value lanes, K_TILE 2048 in shared.
        kind: KernelKind::RowTile {
            rows: 16,
            block: 256,
        },
    },
    KernelSpec {
        name: "gemv_iq3_s",
        entry: "gemv_iq3_s",
        kind: KernelKind::RowTile {
            rows: 16,
            block: 256,
        },
    },
    // WP33 WMMA skinny GEMM: `R <= 16` activation rows in one weights pass.
    // `rows` must equal the kernel's PWS_RT (32), block its PWS_THREADS (128);
    // a mismatch silently halves the grid.
    KernelSpec {
        name: "gemm_skinny_q4_k",
        entry: "gemm_skinny_q4_k",
        kind: KernelKind::RowTile {
            rows: 32,
            block: 128,
        },
    },
    KernelSpec {
        name: "gemm_skinny_q6_k",
        entry: "gemm_skinny_q6_k",
        kind: KernelKind::RowTile {
            rows: 32,
            block: 128,
        },
    },
    KernelSpec {
        name: "gemm_skinny_q8_0",
        entry: "gemm_skinny_q8_0",
        kind: KernelKind::RowTile {
            rows: 32,
            block: 128,
        },
    },
    // The dynamic-quant formats (Unsloth UD). Same tile and geometry; the
    // weight staging goes through `pf_dequant8` for their block layouts.
    KernelSpec {
        name: "gemm_skinny_q5_k",
        entry: "gemm_skinny_q5_k",
        kind: KernelKind::RowTile {
            rows: 32,
            block: 128,
        },
    },
    KernelSpec {
        name: "gemm_skinny_iq4_xs",
        entry: "gemm_skinny_iq4_xs",
        kind: KernelKind::RowTile {
            rows: 32,
            block: 128,
        },
    },
    KernelSpec {
        name: "gemm_skinny_iq4_nl",
        entry: "gemm_skinny_iq4_nl",
        kind: KernelKind::RowTile {
            rows: 32,
            block: 128,
        },
    },
    KernelSpec {
        name: "gemm_skinny_q3_k",
        entry: "gemm_skinny_q3_k",
        kind: KernelKind::RowTile {
            rows: 32,
            block: 128,
        },
    },
    KernelSpec {
        name: "gemm_skinny_iq3_s",
        entry: "gemm_skinny_iq3_s",
        kind: KernelKind::RowTile {
            rows: 32,
            block: 128,
        },
    },
    KernelSpec {
        name: "dequant_q4_k_f32",
        entry: "dequant_q4_k_f32",
        // One 256-thread block per Q4_K super-block, one output value per thread.
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "dequant_q6_k_f32",
        entry: "dequant_q6_k_f32",
        // Same geometry for the Q6_K embedding rows of a UD dynamic quant.
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "dequant_row_any",
        entry: "dequant_row_any",
        // One 256-thread block per 256-value unit of one row; `kind` selects
        // the format, so one entry covers every decoder the engine has.
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "embed_row_any",
        entry: "embed_row_any",
        // The same decode with the row index read from the captured step
        // buffer, so the graph's embed needs no host argument.
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "embed_row_idx",
        entry: "embed_row_idx",
        // The same decode with the row index in a buffer of its own: the MTP
        // draft chain's argmax feeds the next draft's lookup on the device.
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "prefill_f32",
        entry: "prefill_f32",
        // Raw-f32 sibling of prefill_q4_k (the SSM alpha/beta projections):
        // 256 tokens x 64 rows. RR=2 gives 32 row groups, so 1024 threads: the
        // 48-row tail would otherwise leave most of the card idle.
        kind: KernelKind::Prefill {
            rows: 64,
            tokens: 256,
            block: 1024,
        },
    },
    KernelSpec {
        name: "prefill_q4_k",
        entry: "prefill_q4_k",
        // 256 tokens x 64 rows per block, 256 threads, 8x8 microtile; the
        // weight tile is dequantised once into shared for all 256 tokens.
        kind: KernelKind::Prefill {
            rows: 64,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q6_k",
        entry: "prefill_q6_k",
        // Same 256-token tile as Q4_K: 8x8 microtile, 32-value k-tiles.
        kind: KernelKind::Prefill {
            rows: 64,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q5_k",
        entry: "prefill_q5_k",
        // Same 256-token tile as Q4_K, whose scale/min packing Q5_K shares.
        kind: KernelKind::Prefill {
            rows: 64,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q8_0",
        entry: "prefill_q8_0",
        kind: KernelKind::Prefill {
            rows: 64,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_iq4_xs",
        entry: "prefill_iq4_xs",
        kind: KernelKind::Prefill {
            rows: 64,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_iq4_nl",
        entry: "prefill_iq4_nl",
        kind: KernelKind::Prefill {
            rows: 64,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q3_k",
        entry: "prefill_q3_k",
        kind: KernelKind::Prefill {
            rows: 64,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_iq3_s",
        entry: "prefill_iq3_s",
        kind: KernelKind::Prefill {
            rows: 64,
            tokens: 256,
            block: 256,
        },
    },
    // Packed-fp16 compute path: half weights and activations in shared, f32
    // accumulators, `v_dot2_f32_f16` in the inner loop. 128 output rows per
    // block, 512 threads.
    KernelSpec {
        name: "prefill_q4_k_h",
        entry: "prefill_q4_k_h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 512,
        },
    },
    KernelSpec {
        name: "prefill_q6_k_h",
        entry: "prefill_q6_k_h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 512,
        },
    },
    KernelSpec {
        name: "prefill_q8_0_h",
        entry: "prefill_q8_0_h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 512,
        },
    },
    KernelSpec {
        name: "prefill_halfw_h",
        entry: "prefill_halfw_h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 512,
        },
    },
    // Matrix-unit path (gfx12 `wmma_f32_16x16x16_f16`): 256 tokens x 128 output
    // rows per block, 512 threads, f32 accumulators, f32 epilogue.
    KernelSpec {
        name: "prefill_q4_k_w",
        entry: "prefill_q4_k_w",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 512,
        },
    },
    KernelSpec {
        name: "prefill_q6_k_w",
        entry: "prefill_q6_k_w",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 512,
        },
    },
    KernelSpec {
        name: "prefill_q8_0_w",
        entry: "prefill_q8_0_w",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 512,
        },
    },
    KernelSpec {
        name: "prefill_halfw_w",
        entry: "prefill_halfw_w",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 512,
        },
    },
    // Occupancy shape (WP32): 128 tokens x 64 rows, 256 threads, 4
    // accumulators per warp. 84 VGPRs, three blocks per CU instead of one.
    // The geometry must match the PWW2_* defines in `prefill_wmma2.hip`.
    KernelSpec {
        name: "prefill_q4_k_w2",
        entry: "prefill_q4_k_w2",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q6_k_w2",
        entry: "prefill_q6_k_w2",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q8_0_w2",
        entry: "prefill_q8_0_w2",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q5_k_w2",
        entry: "prefill_q5_k_w2",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_halfw_w2",
        entry: "prefill_halfw_w2",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q4_k_w2h",
        entry: "prefill_q4_k_w2h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q6_k_w2h",
        entry: "prefill_q6_k_w2h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q8_0_w2h",
        entry: "prefill_q8_0_w2h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q5_k_w2h",
        entry: "prefill_q5_k_w2h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_iq4_xs_w2h",
        entry: "prefill_iq4_xs_w2h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_iq4_nl_w2h",
        entry: "prefill_iq4_nl_w2h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q3_k_w2h",
        entry: "prefill_q3_k_w2h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_iq3_s_w2h",
        entry: "prefill_iq3_s_w2h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_halfw_w2h",
        entry: "prefill_halfw_w2h",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    // The ffn's fused gate+up pass (`prefill_fuse.inc`): 256 tokens x 64 rows of
    // each matrix per block, 256 threads, one entry per format pair. The entry
    // field is one of them; the launcher picks the pair's own.
    KernelSpec {
        name: "prefill_gu_w2h",
        entry: "prefill_gu_q4_k_q4_k",
        kind: KernelKind::Prefill {
            rows: 64,
            tokens: 256,
            block: 256,
        },
    },
    // Split-K variants (WP36). Same geometry; the launcher runs two ordered
    // k-slices so a wave-starved short prompt gets twice the blocks. The
    // second slice accumulates into the first slice's output.
    KernelSpec {
        name: "prefill_q4_k_w2h_sk",
        entry: "prefill_q4_k_w2h_sk",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q6_k_w2h_sk",
        entry: "prefill_q6_k_w2h_sk",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q8_0_w2h_sk",
        entry: "prefill_q8_0_w2h_sk",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q5_k_w2h_sk",
        entry: "prefill_q5_k_w2h_sk",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_iq4_xs_w2h_sk",
        entry: "prefill_iq4_xs_w2h_sk",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_iq4_nl_w2h_sk",
        entry: "prefill_iq4_nl_w2h_sk",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_q3_k_w2h_sk",
        entry: "prefill_q3_k_w2h_sk",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_iq3_s_w2h_sk",
        entry: "prefill_iq3_s_w2h_sk",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_halfw_w2h_sk",
        entry: "prefill_halfw_w2h_sk",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    // n-slice variant of the same geometry (see `prefill_slices`): the SSM
    // alpha/beta projections are 64 rows wide, so one row tile is 8 blocks and
    // the card idles. Slices stack along `blockIdx.z`.
    KernelSpec {
        name: "prefill_halfw_w2h_sn",
        entry: "prefill_halfw_w2h_sn",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 256,
            block: 256,
        },
    },
    KernelSpec {
        name: "prefill_xhalf",
        entry: "prefill_xhalf",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "gemm_f32",
        entry: "gemm_f32",
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "gemm_rows_f32",
        entry: "gemm_rows_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    // Batched per-slot work (WP37): slot on grid.y, one launch for all slots.
    KernelSpec {
        name: "ssm_gates_b",
        entry: "ssm_gates_b",
        kind: KernelKind::Linear { block: 64 },
    },
    KernelSpec {
        name: "ssm_conv1d_b",
        entry: "ssm_conv1d_b",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "l2norm_b",
        entry: "l2norm_b",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "gdn_ar_b",
        entry: "gdn_ar_b",
        kind: KernelKind::Linear { block: 128 },
    },
    KernelSpec {
        name: "ssm_gate_norm_b",
        entry: "ssm_gate_norm_b",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "gemv_f32_b",
        entry: "gemv_f32_b",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "qg_split_b",
        entry: "qg_split_b",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "head_rmsnorm_b",
        entry: "head_rmsnorm_b",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "mrope_b",
        entry: "mrope_b",
        kind: KernelKind::Linear { block: 32 },
    },
    KernelSpec {
        name: "kv_encode_q8_b",
        entry: "kv_encode_q8_b",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "kv_encode_q4_b",
        entry: "kv_encode_q4_b",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "attn_decode_kv_q8_b",
        entry: "attn_decode_kv_q8_b",
        kind: KernelKind::Linear { block: 192 },
    },
    KernelSpec {
        name: "attn_decode_kv_q4_b",
        entry: "attn_decode_kv_q4_b",
        kind: KernelKind::Linear { block: 192 },
    },
    KernelSpec {
        name: "attn_decode_kv_reduce_b",
        entry: "attn_decode_kv_reduce_b",
        kind: KernelKind::Linear { block: 128 },
    },
    KernelSpec {
        name: "stream_read",
        entry: "stream_read",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "stream_read_jobs",
        entry: "stream_read_jobs",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "stream_shape_w4",
        entry: "stream_shape_w4",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "stream_shape_w16",
        entry: "stream_shape_w16",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "stream_shape_w4_r1",
        entry: "stream_shape_w4_r1",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "stream_shape_flat",
        entry: "stream_shape_flat",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_empty",
        entry: "bw_empty",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v4_o1",
        entry: "bw_flat_v4_o1",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v4_o2",
        entry: "bw_flat_v4_o2",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v4_o4",
        entry: "bw_flat_v4_o4",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v4_o8",
        entry: "bw_flat_v4_o8",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v8_o1",
        entry: "bw_flat_v8_o1",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v8_o2",
        entry: "bw_flat_v8_o2",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v8_o4",
        entry: "bw_flat_v8_o4",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v8_o8",
        entry: "bw_flat_v8_o8",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v16_o1",
        entry: "bw_flat_v16_o1",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v16_o2",
        entry: "bw_flat_v16_o2",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v16_o4",
        entry: "bw_flat_v16_o4",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_flat_v16_o8",
        entry: "bw_flat_v16_o8",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_rows_v4",
        entry: "bw_rows_v4",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_rows_v8",
        entry: "bw_rows_v8",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_rows_v16",
        entry: "bw_rows_v16",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_tile_v4_o1",
        entry: "bw_tile_v4_o1",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_tile_v4_o2",
        entry: "bw_tile_v4_o2",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_tile_v4_o4",
        entry: "bw_tile_v4_o4",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_tile_v8_o1",
        entry: "bw_tile_v8_o1",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_tile_v8_o2",
        entry: "bw_tile_v8_o2",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_tile_v8_o4",
        entry: "bw_tile_v8_o4",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_tile_v16_o1",
        entry: "bw_tile_v16_o1",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_tile_v16_o2",
        entry: "bw_tile_v16_o2",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "bw_tile_v16_o4",
        entry: "bw_tile_v16_o4",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "rmsnorm_f32",
        entry: "rmsnorm_f32",
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "rope_neox_f32",
        entry: "rope_neox_f32",
        kind: KernelKind::PerHead { block: 32 },
    },
    KernelSpec {
        name: "silu_mul_f32",
        entry: "silu_mul_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "softmax_f32",
        entry: "softmax_f32",
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "residual_add_f32",
        entry: "residual_add_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "reduce_slices_f32",
        entry: "reduce_slices_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "attn_decode_f32",
        entry: "attn_decode_f32",
        kind: KernelKind::PerHeadOnDim,
    },
    KernelSpec {
        name: "ssm_conv1d_f32",
        entry: "ssm_conv1d_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "ssm_silu_inplace_f32",
        entry: "ssm_silu_inplace_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "ssm_l2norm_f32",
        entry: "l2norm_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "gdn_ar_f32",
        entry: "gdn_ar_f32",
        kind: KernelKind::PerHead { block: 128 },
    },
    KernelSpec {
        name: "ssm_gate_norm_f32",
        entry: "ssm_gate_norm_f32",
        kind: KernelKind::PerHead { block: 128 },
    },
    KernelSpec {
        name: "ssm_gates_f32",
        entry: "ssm_gates_f32",
        kind: KernelKind::Linear { block: 64 },
    },
    KernelSpec {
        name: "ssm_layer_f32",
        entry: "ssm_layer_f32",
        kind: KernelKind::Composite,
    },
    // Chunked GDN chain: one launch per stage per prompt tile instead of one
    // per token. Grids are set by `SsmGpuLayer::steps_chunk`.
    // Chunked attention chain: four launches per layer per prompt tile.
    KernelSpec {
        name: "qg_split_chunk_f32",
        entry: "qg_split_chunk_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "norm_rope_chunk_f32",
        entry: "norm_rope_chunk_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "kv_append_chunk_f32",
        entry: "kv_append_chunk_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "attn_chunk_f32",
        entry: "attn_chunk_f32",
        kind: KernelKind::PerHeadOnDim,
    },
    KernelSpec {
        name: "attn_chunk_tile_f32",
        entry: "attn_chunk_tile_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "ssm_gates_chunk_f32",
        entry: "ssm_gates_chunk_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "ssm_conv1d_chunk_f32",
        entry: "ssm_conv1d_chunk_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "l2norm_chunk_f32",
        entry: "l2norm_chunk_f32",
        kind: KernelKind::PerHead { block: 128 },
    },
    KernelSpec {
        name: "gdn_chunk_f32",
        entry: "gdn_chunk_f32",
        kind: KernelKind::PerHead { block: 1024 },
    },
    KernelSpec {
        name: "gdn_rows_f32",
        entry: "gdn_rows_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "gate_norm_chunk_f32",
        entry: "gate_norm_chunk_f32",
        kind: KernelKind::PerHead { block: 128 },
    },
    KernelSpec {
        name: "copy_f32",
        entry: "copy_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "attn_decode_pm_f32",
        entry: "attn_decode_f32",
        kind: KernelKind::PerHeadOnDim,
    },
    KernelSpec {
        name: "attn_decode_split_f32",
        entry: "attn_decode_split_f32",
        kind: KernelKind::SplitK,
    },
    KernelSpec {
        name: "attn_reduce_f32",
        entry: "attn_reduce_f32",
        kind: KernelKind::SplitK,
    },
    KernelSpec {
        name: "qg_split_f32",
        entry: "qg_split_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "head_rmsnorm_f32",
        entry: "head_rmsnorm_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "mrope_f32",
        entry: "mrope_f32",
        kind: KernelKind::PerHead { block: 32 },
    },
    KernelSpec {
        name: "q_gate_f32",
        entry: "q_gate_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "kv_append_f32",
        entry: "kv_append_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "kv_encode_q8",
        entry: "kv_encode_q8",
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "kv_encode_q4",
        entry: "kv_encode_q4",
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "kv_encode_bulk_q8",
        entry: "kv_encode_bulk_q8",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "kv_encode_bulk_q4",
        entry: "kv_encode_bulk_q4",
        kind: KernelKind::Linear { block: 256 },
    },
    // One row per case: the op is the pair (partial pass, final fold), and the
    // parity case compares the single index it produces.
    KernelSpec {
        name: "moe_topk_f32",
        entry: "moe_topk_f32",
        // One block: softmax over every expert, k selection passes, then the
        // renormalisation. Proved by `moe-gate --device` against the CPU router.
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "moe_gemv",
        entry: "moe_gemv",
        // grid.y is the top-k rank; the expert id is read on the device, so one
        // launch gathers all k experts. Same row tile as `gemv_jobs`.
        kind: KernelKind::RowTile {
            rows: 8,
            block: 256,
        },
    },
    KernelSpec {
        name: "moe_combine_f32",
        entry: "moe_combine_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "moe_shared_add_f32",
        entry: "moe_shared_add_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "sigmoid_f32",
        entry: "sigmoid_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    // The chunked path. One block per prompt token for the router, one block
    // for the counting sort, one launch for a whole expert bank for the GEMM.
    KernelSpec {
        name: "moe_topk_rows_f32",
        entry: "moe_topk_rows_f32",
        // One block per token: the same body as `moe_topk_f32`, one token's
        // logits per block.
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "moe_bucket_f32",
        entry: "moe_bucket_f32",
        // One block: count, exclusive scan, scatter. The bank is <= 1,024 wide.
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "moe_prefill_gemm",
        entry: "moe_prefill_gemm",
        // grid.y is the expert; each block walks that expert's run of slots in
        // 64-slot tiles. Geometry mirrors `MG_RT`/`MG_THREADS`.
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 64,
            block: 256,
        },
    },
    KernelSpec {
        name: "moe_prefill_gemm_silu",
        entry: "moe_prefill_gemm_silu",
        kind: KernelKind::Prefill {
            rows: 128,
            tokens: 64,
            block: 256,
        },
    },
    KernelSpec {
        name: "moe_combine_rows_f32",
        entry: "moe_combine_rows_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "moe_shared_add_rows_f32",
        entry: "moe_shared_add_rows_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "argmax_f32",
        entry: "argmax_part_f32",
        kind: KernelKind::PerRow { block: 256 },
    },
    KernelSpec {
        name: "argmax_final_f32",
        entry: "argmax_final_f32",
        kind: KernelKind::PerRow { block: 32 },
    },
    KernelSpec {
        name: "sample_top_p_f32",
        entry: "top_p_cdf_f32",
        kind: KernelKind::HostOnly(
            "nucleus walk is one token per step; the sort lands on device at M2",
        ),
    },
    // Quantized-KV decode attention. One row per parity case so the CLI table
    // names the shape that was actually compared; every row launches the same
    // two-kernel pair (decode over splits, then reduce).
    kv_case("attn_decode_kv_q8_hd256_s1", "attn_decode_kv_q8"),
    kv_case("attn_decode_kv_q8_hd256_s37", "attn_decode_kv_q8"),
    kv_case("attn_decode_kv_q8_hd256_s1000", "attn_decode_kv_q8"),
    kv_case("attn_decode_kv_q8_hd256_s4096", "attn_decode_kv_q8"),
    kv_case("attn_decode_kv_q4_hd256_s1", "attn_decode_kv_q4"),
    kv_case("attn_decode_kv_q4_hd256_s37", "attn_decode_kv_q4"),
    kv_case("attn_decode_kv_q4_hd256_s1000", "attn_decode_kv_q4"),
    kv_case("attn_decode_kv_q4_hd256_s4096", "attn_decode_kv_q4"),
    kv_case("attn_decode_kv_q8_hd64_s37", "attn_decode_kv_q8"),
    kv_case("attn_decode_kv_q8_hd64_s1000", "attn_decode_kv_q8"),
    kv_case("attn_decode_kv_q4_hd64_s37", "attn_decode_kv_q4"),
    kv_case("attn_decode_kv_q4_hd64_s1000", "attn_decode_kv_q4"),
    // 100K depth, one head: the code path that the bench uses, compared
    // against the reference. Kept out of `cases()` because the host reference is
    // a second of work; `hipml parity --deep` runs it.
    kv_case("attn_decode_kv_q8_hd256_s100000", "attn_decode_kv_q8"),
    kv_case("attn_decode_kv_q4_hd256_s100000", "attn_decode_kv_q4"),
    // R-column verify: one launch per stage for all of a step's columns. The
    // f32 path is `attn_decode_cols_f32` + `attn_reduce_cols_f32`; the GDN
    // chain is the `*_cols_*` family. They are checked end to end by
    // `column-bench --check`, which compares each verify column against the
    // one-column decode at the same position, bit for bit.
    KernelSpec {
        name: "attn_decode_cols_f32",
        entry: "attn_decode_cols_f32",
        kind: KernelKind::SplitK,
    },
    KernelSpec {
        name: "attn_reduce_cols_f32",
        entry: "attn_reduce_cols_f32",
        kind: KernelKind::SplitK,
    },
    KernelSpec {
        name: "kv_append_cols_f32",
        entry: "kv_append_cols_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "qg_split_cols_f32",
        entry: "qg_split_cols_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "head_rmsnorm_cols_f32",
        entry: "head_rmsnorm_cols_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "mrope_cols_f32",
        entry: "mrope_cols_f32",
        kind: KernelKind::PerHead { block: 32 },
    },
    KernelSpec {
        name: "ssm_gates_cols_f32",
        entry: "ssm_gates_cols_f32",
        kind: KernelKind::Linear { block: 64 },
    },
    KernelSpec {
        name: "ssm_conv1d_cols_f32",
        entry: "ssm_conv1d_cols_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "l2norm_cols_f32",
        entry: "l2norm_cols_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "gdn_cols_f32",
        entry: "gdn_cols_f32",
        kind: KernelKind::PerHead { block: 128 },
    },
    KernelSpec {
        name: "ssm_gate_norm_cols_f32",
        entry: "ssm_gate_norm_cols_f32",
        kind: KernelKind::PerHead { block: 256 },
    },
    KernelSpec {
        name: "lora_down_f32",
        entry: "lora_down_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "lora_up_add_f32",
        entry: "lora_up_add_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "rms_ratio_f32",
        entry: "rms_ratio_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "scale_f32",
        entry: "scale_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "mixer_out_f32",
        entry: "mixer_out_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "entry_out_f32",
        entry: "entry_out_f32",
        kind: KernelKind::Linear { block: 256 },
    },
    KernelSpec {
        name: "loopcd_f32",
        entry: "loopcd_f32",
        kind: KernelKind::Linear { block: 256 },
    },
];

const fn kv_case(name: &'static str, entry: &'static str) -> KernelSpec {
    KernelSpec {
        name,
        entry,
        kind: KernelKind::KvSplit,
    }
}

/// The decode-path variant of a row-tile GEMV.
///
/// One row per warp instead of two: the lane owns the same columns and the
/// reduction tree is unchanged, so the result is bit-identical, but a block
/// covers 8 rows instead of 16 and the grid doubles. Shapes whose row count
/// leaves the machine under-occupied (5120 rows = 320 blocks) stream 14%
/// faster; 17408-row shapes gain ~3%.
pub fn stream_entry(name: &'static str) -> &'static str {
    match name {
        "gemv_q4_k" => "gemv_q4_k_r1",
        "gemv_q6_k" => "gemv_q6_k_r1",
        other => other,
    }
}

/// The skinny-GEMM entry for a resident block format (`None` for formats with
/// no such kernel). `R <= 16` columns, `y[r, :] = W @ x[r, :]`.
///
/// This is the one place a format opts into the tile: the batch launch asks
/// `batch_kind_gemv` for the format and then this table, so adding a format is
/// one entry here plus its kernel and manifest row.
pub fn skinny_entry(name: &str) -> Option<&'static str> {
    Some(match name {
        "gemv_q4_k" | "gemm_skinny_q4_k" => "gemm_skinny_q4_k",
        "gemv_q6_k" | "gemm_skinny_q6_k" => "gemm_skinny_q6_k",
        "gemv_q8_0" | "gemm_skinny_q8_0" => "gemm_skinny_q8_0",
        "gemv_q5_k" | "gemm_skinny_q5_k" => "gemm_skinny_q5_k",
        "gemv_iq4_xs" | "gemm_skinny_iq4_xs" => "gemm_skinny_iq4_xs",
        "gemv_iq4_nl" | "gemm_skinny_iq4_nl" => "gemm_skinny_iq4_nl",
        "gemv_q3_k" | "gemm_skinny_q3_k" => "gemm_skinny_q3_k",
        "gemv_iq3_s" | "gemm_skinny_iq3_s" => "gemm_skinny_iq3_s",
        _ => return None,
    })
}

pub fn spec(name: &str) -> Option<&'static KernelSpec> {
    KERNELS.iter().find(|k| k.name == name)
}

/// Where `build.rs` put the code object, if it compiled one.
pub fn kernel_dir() -> Option<PathBuf> {
    option_env!("HIPML_KERNEL_DIR").map(PathBuf::from)
}

/// The `--offload-arch` the kernels were built for.
pub fn kernel_arch() -> &'static str {
    option_env!("HIPML_KERNEL_ARCH").unwrap_or("not-built")
}

/// Number of ops that have a device kernel.
pub fn device_kernel_count() -> usize {
    KERNELS
        .iter()
        .filter(|k| !matches!(k.kind, KernelKind::HostOnly(_)))
        .count()
}
