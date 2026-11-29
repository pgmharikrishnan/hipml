// SPDX-License-Identifier: Apache-2.0
//! The load-time fold: per-pass gates and the scaled `b` of every core site.
//!
//! Split out of `loopw.rs` so each file stays about one thing: the weight set
//! there, the arithmetic that turns `(T, p)` into plain f32 matrices here.

use crate::loopw::{site_index, CoreLora, CoreStepW, LoopConfig, LoopFold};

/// The workspace entry's raw gate tables, borrowed for the fold.
pub(crate) struct EntryRaw<'a> {
    pub state_base: &'a [f32],
    pub state_pass: &'a [f32],
    pub state_rem: &'a [f32],
    pub mix_base: &'a [f32],
    pub mix_pass: &'a [f32],
    pub mix_rem: &'a [f32],
}

/// Fold one extra pass of every gate and `b`.
pub(crate) fn fold(
    t: usize,
    lc: &LoopConfig,
    d: usize,
    entry: &EntryRaw<'_>,
    steps: &[CoreStepW],
) -> LoopFold {
    let extra = t - 1;
    let scale = lc.lora_alpha / lc.lora_rank as f32;
    let mut f = LoopFold {
        passes: t,
        entry_gs: vec![0.0; extra * d],
        entry_gm: vec![0.0; extra * d],
        mix_g: vec![0.0; extra * steps.len() * d],
        mix_dk: vec![0.0; extra * steps.len() * d],
        lora_b: Vec::with_capacity(extra),
    };
    for p in 1..t {
        let pi = LoopConfig::slot(p - 1);
        let ri = LoopConfig::slot(t - 1 - p);
        for k in 0..d {
            let gs =
                entry.state_base[k] + entry.state_pass[pi * d + k] + entry.state_rem[ri * d + k];
            f.entry_gs[(p - 1) * d + k] = gs.tanh();
            f.entry_gm[(p - 1) * d + k] =
                entry.mix_base[k] + entry.mix_pass[pi * d + k] + entry.mix_rem[ri * d + k];
        }
        let mut blocks: Vec<[Option<Vec<f32>>; 10]> = Vec::with_capacity(steps.len());
        for (step, s) in steps.iter().enumerate() {
            let off = ((p - 1) * steps.len() + step) * d;
            for k in 0..d {
                f.mix_dk[off + k] = s.dk_base[k] + s.dk_pass[pi * d + k] + s.dk_rem[ri * d + k];
                f.mix_g[off + k] =
                    s.gamma_base[k] + s.gamma_pass[pi * d + k] + s.gamma_rem[ri * d + k];
            }
            let mut sites: [Option<Vec<f32>>; 10] = Default::default();
            for l in &s.lora {
                let gate = l.pass_delta.as_ref().expect("core site has gates");
                let rem = l.rem_delta.as_ref().expect("core site has gates");
                sites[site_index(l.site)] = Some(fold_b(l, scale, Some((gate, rem)), pi, ri));
            }
            blocks.push(sites);
        }
        f.lora_b.push(blocks);
    }
    f
}

/// `b_eff[rank][n_out] = b[out][rank] * scale * gate[r]`. With `gates` present
/// the per-pass row enters the gate; the coda fold passes `None`.
pub fn fold_b(
    l: &CoreLora,
    scale: f32,
    gates: Option<(&[f32], &[f32])>,
    pi: usize,
    ri: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; l.rank * l.n_out];
    for r in 0..l.rank {
        let g = match gates {
            Some((pass, rem)) => 1.0 + pass[pi * l.rank + r] + rem[ri * l.rank + r],
            None => 1.0,
        };
        let s = g * scale;
        for o in 0..l.n_out {
            out[r * l.n_out + o] = l.b[o * l.rank + r] * s;
        }
    }
    out
}
