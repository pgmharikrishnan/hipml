// SPDX-License-Identifier: Apache-2.0
//! The looped forward's device half: the workspace entry, the cross-pass mixer,
//! LoopCD, and the adapter pairs a pass block applies.
//!
//! Split from `loop_run.rs`, which owns the uploads these read.

use hipml_core::hook::Site;
use hipml_hip::Buffer;

use super::loop_run::{FoldDev, LoopGpu, Pair, Stamp};
use super::*;

impl LoopGpu {
    fn fold(&self, passes: usize) -> Option<&FoldDev> {
        self.folds.iter().find(|f| f.passes == passes)
    }

    /// `x = entry(anchor, m_prev)` for pass `p` of `passes`.
    pub fn entry_forward(
        &self,
        l: &Launcher,
        passes: usize,
        p: usize,
        anchor: &Buffer,
        m_prev: &Buffer,
        x: &Buffer,
    ) -> Result<(), String> {
        let fold = self
            .fold(passes)
            .ok_or_else(|| format!("no device adapters for {passes} passes"))?;
        let d = self.d;
        l.rmsnorm_buf(m_prev, &self.entry.norm_s, &self.ns, d, 1e-5)?;
        l.rmsnorm_buf(anchor, &self.entry.norm_a, &self.na, d, 1e-5)?;
        // s_hat = ns * rms(anchor) / rms(ns), per token.
        l.rms_ratio(anchor, &self.ns, &self.ratio, d, 1e-6)?;
        l.scale(&self.ns, &self.ratio, &self.s_hat, d)?;
        self.cat.copy_from_device_on(&self.ns, d, l.stream())?;
        self.na.copy_to_offset_on(&self.cat, d, d, l.stream())?;
        l.gemv_f32_rows(
            &self.entry.a.buf,
            &self.cat,
            &self.t_rank,
            self.entry.a.rows,
            2 * d,
            1,
        )?;
        l.gemv_f32_rows(
            &self.entry.b.buf,
            &self.t_rank,
            &self.delta,
            self.entry.b.rows,
            self.entry.b.cols,
            1,
        )?;
        l.entry_out(
            anchor,
            &self.s_hat,
            &fold.entry_gs[fold.pass(p)],
            &fold.entry_gm[fold.pass(p)],
            &self.delta,
            x,
            d,
        )
    }

    /// `x = x + dk * x + g * delta` for pass `p`, core step `step`.
    pub fn mixer_forward(
        &self,
        l: &Launcher,
        passes: usize,
        p: usize,
        step: usize,
        x: &Buffer,
        m_prev: &Buffer,
    ) -> Result<(), String> {
        let fold = self
            .fold(passes)
            .ok_or_else(|| format!("no device adapters for {passes} passes"))?;
        let s = &self.steps[step];
        let d = self.d;
        l.rmsnorm_buf(m_prev, &s.norm, &self.ns, d, 1e-5)?;
        l.gemv_f32_rows(&s.mix_a.buf, &self.ns, &self.t_rank, s.mix_a.rows, d, 1)?;
        l.gemv_f32_rows(
            &s.mix_b.buf,
            &self.t_rank,
            &self.delta,
            s.mix_b.rows,
            s.mix_b.cols,
            1,
        )?;
        l.mixer_out(
            x,
            &fold.mix_dk[fold.pass(p)][step],
            &fold.mix_g[fold.pass(p)][step],
            &self.delta,
            &self.xg,
            d,
        )?;
        x.copy_from_device_on(&self.xg, d, l.stream())
    }

    /// LoopCD-Hidden: `out = rms_match(x + w*(x - ref), x)`. With `w == 0` this
    /// is a plain copy, which is what `T < 3` wants.
    pub fn loop_cd(
        &self,
        l: &Launcher,
        x: &Buffer,
        reference: &Buffer,
        out: &Buffer,
    ) -> Result<(), String> {
        let d = self.d;
        if self.cfg.cd_omega == 0.0 {
            return out.copy_from_device_on(x, d, l.stream());
        }
        l.loopcd(x, reference, &self.cd_w, &self.xg, d)?;
        if !self.cfg.cd_rms_match {
            return out.copy_from_device_on(&self.xg, d, l.stream());
        }
        l.rms_ratio(x, &self.xg, &self.ratio, d, 1e-6)?;
        l.scale(&self.xg, &self.ratio, out, d)
    }

    /// The attention-side pairs for a core step, or the coda layer.
    pub(super) fn attn_pairs(&self, stamp: Stamp) -> Vec<Pair<'_>> {
        self.pairs(stamp, |s| {
            matches!(s, Site::AttnQ | Site::AttnK | Site::AttnV | Site::AttnO)
        })
    }

    /// The GDN-side pairs for a core step, or the coda layer.
    pub(super) fn ssm_pairs(&self, stamp: Stamp) -> Vec<Pair<'_>> {
        self.pairs(stamp, |s| {
            matches!(
                s,
                Site::SsmQkv | Site::SsmBeta | Site::SsmAlpha | Site::SsmOut
            )
        })
    }

    /// `(up, down)` for the block's FFN.
    pub(super) fn mlp_pairs(&self, stamp: Stamp) -> (Option<Pair<'_>>, Option<Pair<'_>>) {
        let all = self.pairs(stamp, |s| matches!(s, Site::MlpUp | Site::MlpDown));
        let mut up = None;
        let mut down = None;
        for p in all {
            if p.0 == Site::MlpUp {
                up = Some(p);
            } else {
                down = Some(p);
            }
        }
        (up, down)
    }

    fn pairs(&self, stamp: Stamp, keep: impl Fn(Site) -> bool) -> Vec<Pair<'_>> {
        match stamp {
            Stamp::Core { pass, step } => {
                let fold = self.fold(self.cfg.passes).expect("fold for the launch");
                let a = &self.steps[step].a;
                let b = &fold.b[fold.pass(pass)][step];
                a.iter()
                    .filter(|sa| keep(sa.site))
                    .filter_map(|sa| {
                        let sb = b.iter().find(|sb| sb.site == sa.site)?;
                        Some((sa.site, &sa.a, &sb.b, sa.n_in, sb.n_out, self.cfg.lora_rank))
                    })
                    .collect()
            }
            Stamp::Coda { layer } => self
                .coda
                .iter()
                .find(|c| c.layer == layer)
                .map(|c| {
                    c.a.iter()
                        .filter(|sa| keep(sa.site))
                        .filter_map(|sa| {
                            let sb = c.b.iter().find(|sb| sb.site == sa.site)?;
                            Some((sa.site, &sa.a, &sb.b, sa.n_in, sb.n_out, self.cfg.lora_rank))
                        })
                        .collect()
                })
                .unwrap_or_default(),
        }
    }
}
