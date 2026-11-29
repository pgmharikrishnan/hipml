// SPDX-License-Identifier: Apache-2.0
//! The CPU f32 reference for the looped forward pass.
//!
//! Layers 0-23 once, layers 24-39 once, then `T-1` more passes over 24-39 with
//! their own KV rows and GDN state, a workspace entry and a per-layer mixer,
//! LoopCD, then layers 40-63 once with the coda adapters. T=1 is the stock path
//! and never touches an adapter.
//!
//! Specification and numbers: `docs/looped.md`.

use crate::attention::KvState;
use crate::config::Config;
use crate::delta::SsmState;
use crate::hook::ProjHook;
use crate::loopw::{BlockHook, CoreStepW, EntryW, LoopWeights, CORE_END, CORE_START};
use crate::model::{Ffn, Model, State};
use crate::ops::{residual_add_f32, rmsnorm_f32};

/// `mlx.nn.RMSNorm`'s epsilon: the adapter norms are not the model's norms.
const ADAPTER_EPS: f32 = 1e-5;
/// The per-token RMS match inside the entry and LoopCD.
const MATCH_EPS: f32 = 1e-6;

/// Per-pass caches for the core layers, indexed by `layer - CORE_START`.
pub struct PassCache {
    pub kv: Vec<Option<KvState>>,
    pub ssm: Vec<Option<SsmState>>,
}

impl PassCache {
    fn new(cfg: &Config, n_ctx: usize) -> PassCache {
        let width = cfg.n_head_kv * cfg.head_dim;
        let mut kv = Vec::with_capacity(CORE_END - CORE_START);
        let mut ssm = Vec::with_capacity(CORE_END - CORE_START);
        for i in CORE_START..CORE_END {
            if cfg.is_recr[i] {
                kv.push(None);
                ssm.push(Some(SsmState::new(
                    cfg.ssm_d_conv,
                    cfg.ssm_conv_channels(),
                    cfg.ssm_dt_rank,
                    cfg.ssm_head_v(),
                )));
            } else {
                kv.push(Some(KvState::new(n_ctx, width)));
                ssm.push(None);
            }
        }
        PassCache { kv, ssm }
    }
}

/// The base model's state plus one cache per extra pass.
pub struct LoopState {
    pub base: State,
    pub passes: Vec<PassCache>,
}

impl LoopState {
    pub fn new(model: &Model, n_ctx: usize, max_passes: usize) -> LoopState {
        LoopState {
            base: model.new_state(n_ctx),
            passes: (1..max_passes.max(1))
                .map(|_| PassCache::new(&model.cfg, n_ctx))
                .collect(),
        }
    }
}

/// The looped model: the frozen base plus the folded adapter set.
pub struct LoopedModel<'a> {
    pub base: &'a Model,
    pub w: &'a LoopWeights,
}

impl<'a> LoopedModel<'a> {
    pub fn new(base: &'a Model, w: &'a LoopWeights) -> LoopedModel<'a> {
        LoopedModel { base, w }
    }

    /// One token through the looped forward; returns the pre-head hidden state.
    pub fn forward_hidden(
        &self,
        token: u32,
        st: &mut LoopState,
        passes: usize,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.base.cfg;
        if passes > st.passes.len() + 1 {
            return Err(format!(
                "requested {passes} passes, state was built for {}",
                st.passes.len() + 1
            ));
        }
        let fold = if passes > 1 {
            Some(
                self.w
                    .fold_for(passes)
                    .ok_or_else(|| format!("no folded adapters for {passes} passes"))?,
            )
        } else {
            None
        };
        let pos = st.base.pos;
        let mut x = self.base.w.tok_embd.row_f32(token as usize);

        for i in 0..CORE_START.min(cfg.n_layer) {
            let kv = &mut st.base.kv[i];
            let ssm = &mut st.base.ssm[i];
            x = self.layer_step(i, x, kv, ssm, pos, None)?;
        }
        let anchor = x.clone();
        for i in CORE_START..CORE_END {
            let kv = &mut st.base.kv[i];
            let ssm = &mut st.base.ssm[i];
            x = self.layer_step(i, x, kv, ssm, pos, None)?;
        }
        let m0 = x;
        let mut m_prev = m0.clone();
        let mut m_penult = m0.clone();

        if let Some(fold) = fold {
            for p in 1..passes {
                m_penult = m_prev.clone();
                let (gs, gm) = fold.entry_gates(p, self.w.d);
                let mut x = entry_forward(&self.w.entry, gs, gm, &anchor, &m_prev);
                for (step, sw) in self.w.steps.iter().enumerate() {
                    let (g, dk) = fold.mixer_gates(p, step, self.w.d);
                    x = mixer_forward(sw, g, dk, &x, &m_prev);
                    let hook = self.w.step_hook(fold, p, step);
                    let cache = &mut st.passes[p - 1];
                    let i = CORE_START + step;
                    x = self.layer_step(
                        i,
                        x,
                        &mut cache.kv[step],
                        &mut cache.ssm[step],
                        pos,
                        Some(&hook),
                    )?;
                }
                m_prev = x;
            }
            m_prev = loop_cd(&self.w.cfg, passes, m_prev, &m0, &m_penult);
        }

        let mut x = m_prev;
        // T=1 is the shipped model: the reference calls the stock forward and
        // attaches no coda LoRA, so neither does this path.
        let looped = fold.is_some();
        for i in CORE_END..cfg.n_layer {
            let hook = if looped {
                self.w.coda_hook(i)
            } else {
                BlockHook::default()
            };
            let kv = &mut st.base.kv[i];
            let ssm = &mut st.base.ssm[i];
            x = self.layer_step(i, x, kv, ssm, pos, Some(&hook))?;
        }
        st.base.pos += 1;
        Ok(x)
    }

    /// [`LoopedModel::forward_hidden`] plus `output_norm` and the head.
    pub fn forward_token(
        &self,
        token: u32,
        st: &mut LoopState,
        passes: usize,
    ) -> Result<Vec<f32>, String> {
        let x = self.forward_hidden(token, st, passes)?;
        let h = rmsnorm_f32(&x, &self.base.w.output_norm, self.base.cfg.eps);
        Ok(self.base.w.output.gemv(&h))
    }

    /// The stock block body for layer `i`, with an optional adapter hook.
    fn layer_step(
        &self,
        i: usize,
        x: Vec<f32>,
        kv: &mut Option<KvState>,
        ssm: &mut Option<SsmState>,
        pos: usize,
        hook: Option<&dyn ProjHook>,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.base.cfg;
        let l = &self.base.w.layers[i];
        let inp = x;
        let h = rmsnorm_f32(&inp, &l.attn_norm, cfg.eps);
        let block = if let Some(a) = &l.attn {
            let kv = kv
                .as_mut()
                .ok_or("missing KV cache for a full-attention layer")?;
            crate::attention::attn_layer_hooked(a, kv, &h, cfg, pos, hook)
        } else {
            let ssm = ssm
                .as_mut()
                .ok_or("missing SSM state for a recurrent layer")?;
            crate::delta::ssm_layer_hooked(l.ssm.as_ref().unwrap(), ssm, &h, cfg, hook)
        };
        let x1 = residual_add_f32(&block, &inp);
        let t = rmsnorm_f32(&x1, &l.post_norm, cfg.eps);
        let ffn = match &l.ffn {
            Ffn::Dense(f) => f.forward_hooked(&t, hook),
            Ffn::Moe(_) => {
                return Err("looped adapters need the dense 27B file, not a MoE one".to_string())
            }
        };
        Ok(residual_add_f32(&ffn, &x1))
    }
}

/// `y = anchor + gs * (s_hat - anchor) + gm * delta`, all in f32.
pub fn entry_forward(
    e: &EntryW,
    gs: &[f32],
    gm: &[f32],
    anchor: &[f32],
    s_prev: &[f32],
) -> Vec<f32> {
    let d = anchor.len();
    let ns = rmsnorm_f32(s_prev, &e.norm_s, ADAPTER_EPS);
    let na = rmsnorm_f32(anchor, &e.norm_a, ADAPTER_EPS);
    let ratio = rms(s_prev) / rms(&ns);
    let mut cat = Vec::with_capacity(2 * d);
    cat.extend_from_slice(&ns);
    cat.extend_from_slice(&na);
    let t = gemv(&e.a, &cat, e.rank, 2 * d);
    let delta = gemv(&e.b, &t, d, e.rank);
    (0..d)
        .map(|k| {
            let s_hat = ns[k] * ratio;
            anchor[k] + gs[k] * (s_hat - anchor[k]) + gm[k] * delta[k]
        })
        .collect()
}

/// `y = x + dk * x + g * delta`, all in f32.
pub fn mixer_forward(s: &CoreStepW, g: &[f32], dk: &[f32], x: &[f32], m_prev: &[f32]) -> Vec<f32> {
    let d = x.len();
    let u = rmsnorm_f32(m_prev, &s.norm, ADAPTER_EPS);
    let t = gemv(&s.mix_a, &u, s.rank, d);
    let delta = gemv(&s.mix_b, &t, d, s.rank);
    (0..d)
        .map(|k| x[k] + dk[k] * x[k] + g[k] * delta[k])
        .collect()
}

/// LoopCD-Hidden before the coda: `h + w*(h - ref)`, then RMS-matched to `h`.
pub fn loop_cd(
    cfg: &crate::loopw::LoopConfig,
    passes: usize,
    m_prev: Vec<f32>,
    m0: &[f32],
    m_penult: &[f32],
) -> Vec<f32> {
    if passes < 2 || cfg.cd_omega == 0.0 {
        return m_prev;
    }
    let reference = if cfg.cd_ref_first { m0 } else { m_penult };
    let h: Vec<f32> = m_prev
        .iter()
        .zip(reference)
        .map(|(a, b)| a + cfg.cd_omega * (a - b))
        .collect();
    if cfg.cd_rms_match {
        rms_match(&h, &m_prev)
    } else {
        h
    }
}

/// `out[o] = dot(w[o], x)` with `w` row-major `[m][k]`: the adapter matrices'
/// own orientation, and the one the device GEMV consumes.
fn gemv(w: &[f32], x: &[f32], m: usize, k: usize) -> Vec<f32> {
    crate::ops::gemv_f32(w, x, m, k)
}

/// Per-token RMS, the denominator of the reference's `rms_match`.
fn rms(x: &[f32]) -> f32 {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    (mean + MATCH_EPS).sqrt()
}

/// `src * rms(ref) / rms(src)`, per token.
pub fn rms_match(src: &[f32], reference: &[f32]) -> Vec<f32> {
    let s = rms(reference) / rms(src);
    src.iter().map(|v| v * s).collect()
}
