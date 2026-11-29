// SPDX-License-Identifier: Apache-2.0
//! The looped adapter checkpoint: configuration, the folded weight set, and the
//! hook views the forward pass borrows.
//!
//! Checkpoint: `v3.1/ckpt_200.safetensors` from
//! `sliderforthewin/Looped-Qwen3.8-27B`, F32, 682 tensors. Every per-pass gate
//! is folded once at load, exactly as the reference `load_from_ckpt` does, so
//! the hot path has no dynamic indexing: a run picks a `T` and reads the
//! matching fold. Loading lives in `loopload.rs`.
//!
//! Every matrix is kept in the checkpoint's own orientation, the same one the
//! device kernels consume:
//!
//! * `a` is `[rank][n_in]` (a row per rank, dotted with the input),
//! * `b` is `[n_out][rank]` (a row per output, dotted with the rank vector),
//! * the folded `b_eff` is `[rank][n_out]`, the only transposed view, because
//!   the CPU hook walks outputs for its in-place add.
//!
//! See `docs/looped.md` for the layout and the numbers.

use crate::config::Config;
use crate::hook::{ProjHook, Site};

/// First core layer.
pub const CORE_START: usize = 24;
/// One past the last core layer.
pub const CORE_END: usize = 40;
/// Rows in the checkpoint's per-pass gate tables. The reference clamps.
pub const SLOTS: usize = 7;
/// Number of coda layers the checkpoint carries adapters for.
pub const CODA_LORA_LAYERS: usize = 12;
/// Every site the looped checkpoint may carry.
pub const SITES: [Site; 10] = [
    Site::AttnQ,
    Site::AttnK,
    Site::AttnV,
    Site::AttnO,
    Site::SsmQkv,
    Site::SsmBeta,
    Site::SsmAlpha,
    Site::SsmOut,
    Site::MlpUp,
    Site::MlpDown,
];

/// Index of a site in [`SITES`].
pub fn site_index(site: Site) -> usize {
    SITES
        .iter()
        .position(|s| *s == site)
        .expect("site in table")
}

/// The runtime knob set. Defaults follow `ckpt_200.json`.
#[derive(Clone, Debug)]
pub struct LoopConfig {
    pub passes: usize,
    pub mixer_rank: usize,
    pub entry_rank: usize,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub coda_lora_layers: usize,
    pub cd_omega: f32,
    /// LoopCD reference: `false` is the checkpoint's `"prev"` (m_{T-2}).
    pub cd_ref_first: bool,
    pub cd_rms_match: bool,
}

impl Default for LoopConfig {
    fn default() -> Self {
        LoopConfig {
            passes: 1,
            mixer_rank: 128,
            entry_rank: 128,
            lora_rank: 16,
            lora_alpha: 32.0,
            coda_lora_layers: CODA_LORA_LAYERS,
            cd_omega: 0.0,
            cd_ref_first: false,
            cd_rms_match: true,
        }
    }
}

impl LoopConfig {
    /// `--loop-passes N`, with LoopCD at the checkpoint's operating point.
    pub fn with_passes(passes: usize) -> LoopConfig {
        LoopConfig {
            passes,
            cd_omega: if passes >= 3 { 0.15 } else { 0.0 },
            ..LoopConfig::default()
        }
    }

    /// Refuse a checkpoint or file that cannot be looped rather than run it
    /// wrong.
    pub fn check(&self, cfg: &Config) -> Result<(), String> {
        if self.passes < 1 || self.passes > SLOTS + 1 {
            return Err(format!("--loop-passes {} outside 1..=8", self.passes));
        }
        if self.passes == 1 {
            return Ok(());
        }
        if cfg.n_layer != 64 {
            return Err(format!(
                "looped adapters were trained for 64 layers, file has {}",
                cfg.n_layer
            ));
        }
        if cfg.n_expert > 0 {
            return Err("looped adapters need the dense 27B file, not a MoE one".to_string());
        }
        if cfg.n_embd != 5120 || cfg.n_ff != 17408 {
            return Err(format!(
                "looped adapters were trained for hidden 5120 / ffn 17408, file has {} / {}",
                cfg.n_embd, cfg.n_ff
            ));
        }
        Ok(())
    }

    /// Clamp a pass index to the checkpoint's slot tables.
    pub fn slot(idx: usize) -> usize {
        idx.min(SLOTS - 1)
    }
}

/// A LoRA pair folded for one `(T, p)` pass, borrowed.
#[derive(Clone, Copy)]
pub struct LoraView<'a> {
    /// `[rank][n_in]`.
    pub a: &'a [f32],
    /// `[rank][n_out]`, `b` already scaled by `gate * alpha/rank`.
    pub b_eff: &'a [f32],
    pub n_in: usize,
    pub n_out: usize,
    pub rank: usize,
}

impl LoraView<'_> {
    /// `y += (x @ a^T) @ b_eff^T`, in place on the projection output.
    pub fn apply(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.n_in);
        debug_assert_eq!(y.len(), self.n_out);
        let mut t = [0.0f32; 64];
        let t = &mut t[..self.rank];
        for (r, tv) in t.iter_mut().enumerate() {
            let row = &self.a[r * self.n_in..(r + 1) * self.n_in];
            *tv = row.iter().zip(x).map(|(w, v)| w * v).sum();
        }
        for (o, yv) in y.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (r, tv) in t.iter().enumerate() {
                acc += self.b_eff[r * self.n_out + o] * tv;
            }
            *yv += acc;
        }
    }
}

/// The sites of one block for one pass.
#[derive(Clone, Copy, Default)]
pub struct BlockHook<'a> {
    sites: [Option<LoraView<'a>>; 10],
}

impl<'a> BlockHook<'a> {
    /// An adapter set from `(site, view)` pairs.
    pub fn from_pairs(pairs: &[(Site, LoraView<'a>)]) -> BlockHook<'a> {
        let mut sites = [None; 10];
        for (site, view) in pairs {
            sites[site_index(*site)] = Some(*view);
        }
        BlockHook { sites }
    }

    pub fn is_empty(&self) -> bool {
        self.sites.iter().all(Option::is_none)
    }
}

impl ProjHook for BlockHook<'_> {
    fn apply(&self, site: Site, x: &[f32], y: &mut [f32]) {
        if let Some(l) = &self.sites[site_index(site)] {
            l.apply(x, y);
        }
    }
}

/// One site's adapter, as stored: `a [rank][n_in]`, `b [n_out][rank]`, plus the
/// rank-wide per-pass gates the fold multiplies into `b`.
pub struct CoreLora {
    pub site: Site,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub n_in: usize,
    pub n_out: usize,
    pub rank: usize,
    /// `SLOTS x rank`; `None` for the coda layers (folded without gates).
    pub pass_delta: Option<Vec<f32>>,
    pub rem_delta: Option<Vec<f32>>,
}

/// The workspace entry's shared tensors. The gates are per `(T, p)`.
pub struct EntryW {
    pub norm_s: Vec<f32>,
    pub norm_a: Vec<f32>,
    /// `[R][2D]`, `entry_a` as stored.
    pub a: Vec<f32>,
    /// `[D][R]`, `entry_b` as stored.
    pub b: Vec<f32>,
    pub rank: usize,
}

/// One core layer's cross-pass mixer and its per-pass gate tables.
pub struct CoreStepW {
    pub norm: Vec<f32>,
    /// `[R][D]`, `mix_a` as stored.
    pub mix_a: Vec<f32>,
    /// `[D][R]`, `mix_b` as stored.
    pub mix_b: Vec<f32>,
    pub rank: usize,
    pub(crate) gamma_base: Vec<f32>,
    pub(crate) gamma_pass: Vec<f32>,
    pub(crate) gamma_rem: Vec<f32>,
    pub(crate) dk_base: Vec<f32>,
    pub(crate) dk_pass: Vec<f32>,
    pub(crate) dk_rem: Vec<f32>,
    pub lora: Vec<CoreLora>,
}

/// A coda block's adapters with their single (ungated) fold.
pub struct CodaBlock {
    pub loras: Vec<CoreLora>,
    pub b_eff: [Option<Vec<f32>>; 10],
}

/// Everything a pass count decides: gate vectors and scaled `b`.
pub struct LoopFold {
    pub passes: usize,
    /// `(T-1) x D`.
    pub entry_gs: Vec<f32>,
    pub entry_gm: Vec<f32>,
    /// `(T-1) x 16 x D`.
    pub mix_g: Vec<f32>,
    pub mix_dk: Vec<f32>,
    /// `(T-1) x 16` blocks, each site-indexed `[rank][n_out]` b_eff.
    pub lora_b: Vec<Vec<[Option<Vec<f32>>; 10]>>,
}

impl LoopFold {
    /// `entry_gs`/`entry_gm` for pass `p` (1-based).
    pub fn entry_gates(&self, p: usize, d: usize) -> (&[f32], &[f32]) {
        let off = (p - 1) * d;
        (&self.entry_gs[off..off + d], &self.entry_gm[off..off + d])
    }

    /// `mix_g`/`mix_dk` for pass `p` at core step `step`.
    pub fn mixer_gates(&self, p: usize, step: usize, d: usize) -> (&[f32], &[f32]) {
        let off = ((p - 1) * 16 + step) * d;
        (&self.mix_g[off..off + d], &self.mix_dk[off..off + d])
    }
}

/// The folded adapter set for one checkpoint.
pub struct LoopWeights {
    pub cfg: LoopConfig,
    pub d: usize,
    pub entry: EntryW,
    /// One per core step (16).
    pub steps: Vec<CoreStepW>,
    /// Layers 40..40+coda, indexed by `layer - 40`.
    pub coda: Vec<CodaBlock>,
    /// One fold per allowed `T`, ascending.
    pub folds: Vec<LoopFold>,
}

impl LoopWeights {
    pub fn fold_for(&self, passes: usize) -> Option<&LoopFold> {
        self.folds.iter().find(|f| f.passes == passes)
    }

    /// The adapters for core step `step` on pass `p` of `fold`.
    pub fn step_hook<'a>(&'a self, fold: &'a LoopFold, p: usize, step: usize) -> BlockHook<'a> {
        let s = &self.steps[step];
        let b = &fold.lora_b[p - 1][step];
        let pairs: Vec<(Site, LoraView<'a>)> = s
            .lora
            .iter()
            .filter_map(|l| {
                let b_eff = b[site_index(l.site)].as_ref()?;
                Some((
                    l.site,
                    LoraView {
                        a: &l.a,
                        b_eff,
                        n_in: l.n_in,
                        n_out: l.n_out,
                        rank: l.rank,
                    },
                ))
            })
            .collect();
        BlockHook::from_pairs(&pairs)
    }

    /// The coda adapters for decoder layer `lid`, empty when it has none.
    pub fn coda_hook(&self, lid: usize) -> BlockHook<'_> {
        let Some(c) = self.coda.get(lid.wrapping_sub(CORE_END)) else {
            return BlockHook::default();
        };
        let pairs: Vec<(Site, LoraView<'_>)> = c
            .loras
            .iter()
            .filter_map(|l| {
                let b_eff = c.b_eff[site_index(l.site)].as_ref()?;
                Some((
                    l.site,
                    LoraView {
                        a: &l.a,
                        b_eff,
                        n_in: l.n_in,
                        n_out: l.n_out,
                        rank: l.rank,
                    },
                ))
            })
            .collect();
        BlockHook::from_pairs(&pairs)
    }
}
