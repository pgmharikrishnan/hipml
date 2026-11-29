// SPDX-License-Identifier: Apache-2.0
//! Projection hooks: the seam a looped adapter plugs into.
//!
//! The base blocks are written once. A hook is called with the block input and
//! the projection's output vector immediately after each projection, so an
//! adapter can add a low-rank delta in place. The stock path passes `None` and
//! pays one branch per projection.
//!
//! Sites are named after the checkpoint's tensors, not after hipml's, because
//! the adapters were trained against those names and the two layouts differ
//! where a fused projection was split (`in_proj_ba` is `beta` + `alpha` here).

/// One projection an adapter may target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    /// `self_attn.q_proj`: q interleaved with its gate, `2 * n_head * head_dim`.
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    /// `linear_attn.in_proj_qkv`: q | k | v, `ssm_conv_channels()`.
    SsmQkv,
    /// `linear_attn.in_proj_b` and `.a`, `ssm_dt_rank()` each.
    SsmBeta,
    SsmAlpha,
    SsmOut,
    /// `mlp.up_proj` only; `gate_proj` carries no adapter in the checkpoint.
    MlpUp,
    MlpDown,
}

impl Site {
    /// The checkpoint's name for this projection, used for loading and errors.
    pub fn name(self) -> &'static str {
        match self {
            Site::AttnQ => "self_attn.q_proj",
            Site::AttnK => "self_attn.k_proj",
            Site::AttnV => "self_attn.v_proj",
            Site::AttnO => "self_attn.o_proj",
            Site::SsmQkv => "linear_attn.in_proj_qkv",
            Site::SsmBeta => "linear_attn.in_proj_b",
            Site::SsmAlpha => "linear_attn.in_proj_a",
            Site::SsmOut => "linear_attn.out_proj",
            Site::MlpUp => "mlp.up_proj",
            Site::MlpDown => "mlp.down_proj",
        }
    }
}

/// A per-block adapter: `apply` adds its delta to `y` for the given projection.
pub trait ProjHook {
    fn apply(&self, site: Site, x: &[f32], y: &mut [f32]);
}
