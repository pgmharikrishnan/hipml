// SPDX-License-Identifier: Apache-2.0
//! The looped retrofit on the device: adapter storage, the workspace entry, the
//! cross-pass mixer and LoopCD.
//!
//! The extra passes are ordinary [`Block`]s appended to the engine's layer list
//! by [`GpuEngine::enable_loop`], so they own their KV rows and GDN state while
//! borrowing the same resident weights as pass 0. This module owns everything
//! else: the folded per-pass gates, the adapter deltas, and the f32 scratch the
//! entry and mixer need.
//!
//! See `docs/looped.md` for the arithmetic and `hipml_core::looped` for the CPU
//! reference this has to match.

use hipml_core::hook::Site;
use hipml_core::loopw::{site_index, LoopConfig, LoopFold, LoopWeights, CORE_END};
use hipml_hip::{Buffer, ByteBuffer};

use super::*;

/// A device matrix in the checkpoint's orientation, laid out for a GEMV.
pub(super) struct MatDev {
    pub(super) buf: ByteBuffer,
    pub(super) rows: usize,
    pub(super) cols: usize,
}

impl MatDev {
    /// `data` is `[rows][cols]` row-major.
    fn upload(data: &[f32], rows: usize, cols: usize) -> Result<MatDev, String> {
        debug_assert_eq!(data.len(), rows * cols);
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(MatDev {
            buf: ByteBuffer::from_host(&bytes)?,
            rows,
            cols,
        })
    }
}

pub(super) struct EntryDev {
    pub(super) norm_s: Buffer,
    pub(super) norm_a: Buffer,
    /// `[R][2D]`.
    pub(super) a: MatDev,
    /// `[D][R]`.
    pub(super) b: MatDev,
}

/// One adapter row: `a` is shared across passes, `b` is per folded pass.
pub(super) struct SiteA {
    pub(super) site: Site,
    /// `[rank][n_in]`.
    pub(super) a: ByteBuffer,
    pub(super) n_in: usize,
}

pub(super) struct SiteB {
    pub(super) site: Site,
    /// `[n_out][rank]`.
    pub(super) b: ByteBuffer,
    pub(super) n_out: usize,
}

pub(super) struct StepDev {
    pub(super) norm: Buffer,
    /// `[R][D]`.
    pub(super) mix_a: MatDev,
    /// `[D][R]`.
    pub(super) mix_b: MatDev,
    pub(super) a: Vec<SiteA>,
}

/// One pass count's gates and folded `b`.
pub(super) struct FoldDev {
    pub(super) passes: usize,
    pub(super) entry_gs: Vec<Buffer>,
    pub(super) entry_gm: Vec<Buffer>,
    /// `[pass][step]`.
    pub(super) mix_g: Vec<Vec<Buffer>>,
    pub(super) mix_dk: Vec<Vec<Buffer>>,
    /// `[pass][step]`, sites parallel to `StepDev::a`.
    pub(super) b: Vec<Vec<Vec<SiteB>>>,
}

impl FoldDev {
    pub(super) fn pass(&self, p: usize) -> usize {
        p - 1
    }
}

pub(super) struct CodaDev {
    pub(super) layer: usize,
    pub(super) a: Vec<SiteA>,
    pub(super) b: Vec<SiteB>,
}

/// A pair in the shape the block kernels take:
/// `(site, lora_a, lora_b, n_in, n_out, rank)`.
pub(super) type Pair<'a> = (Site, &'a ByteBuffer, &'a ByteBuffer, usize, usize, usize);

/// The uploaded adapter set plus its f32 scratch.
pub struct LoopGpu {
    pub cfg: LoopConfig,
    pub(super) d: usize,
    pub(super) entry: EntryDev,
    pub(super) steps: Vec<StepDev>,
    pub(super) coda: Vec<CodaDev>,
    pub(super) folds: Vec<FoldDev>,
    pub(super) ns: Buffer,
    pub(super) na: Buffer,
    pub(super) cat: Buffer,
    pub(super) ratio: Buffer,
    /// `rank`-long, max of the two ranks.
    pub(super) t_rank: Buffer,
    pub(super) delta: Buffer,
    pub(super) s_hat: Buffer,
    /// The gate outputs land here before the in-place copy back.
    pub(super) xg: Buffer,
    /// LoRA rank scratch for the projections.
    pub(super) lora_t: Buffer,
    /// LoopCD's weight as a one-element device buffer, written once.
    pub(super) cd_w: Buffer,
}

impl LoopGpu {
    /// Upload the folded adapters for every pass count in `w.folds`.
    pub fn new(w: &LoopWeights, cfg: &Config) -> Result<LoopGpu, String> {
        let d = cfg.n_embd;
        let rank = w.cfg.lora_rank;
        let entry = EntryDev {
            norm_s: Buffer::from_host(&w.entry.norm_s)?,
            norm_a: Buffer::from_host(&w.entry.norm_a)?,
            a: MatDev::upload(&w.entry.a, w.entry.rank, 2 * d)?,
            b: MatDev::upload(&w.entry.b, d, w.entry.rank)?,
        };
        let mut steps = Vec::with_capacity(w.steps.len());
        for s in &w.steps {
            let a = s
                .lora
                .iter()
                .map(|l| -> Result<SiteA, String> {
                    Ok(SiteA {
                        site: l.site,
                        a: MatDev::upload(&l.a, l.rank, l.n_in)?.buf,
                        n_in: l.n_in,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            steps.push(StepDev {
                norm: Buffer::from_host(&s.norm)?,
                mix_a: MatDev::upload(&s.mix_a, s.rank, d)?,
                mix_b: MatDev::upload(&s.mix_b, d, s.rank)?,
                a,
            });
        }
        let folds = w
            .folds
            .iter()
            .map(|f| upload_fold(f, &steps, d, rank))
            .collect::<Result<Vec<_>, _>>()?;
        let mut coda = Vec::new();
        for (j, c) in w.coda.iter().enumerate() {
            let a = c
                .loras
                .iter()
                .map(|l| -> Result<SiteA, String> {
                    Ok(SiteA {
                        site: l.site,
                        a: MatDev::upload(&l.a, l.rank, l.n_in)?.buf,
                        n_in: l.n_in,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let b = c
                .loras
                .iter()
                .filter_map(|l| {
                    let b_eff = c.b_eff[site_index(l.site)].as_ref()?;
                    // Host `b_eff` is [rank][n_out]; the kernel wants [n_out][rank].
                    let mut t = vec![0.0f32; b_eff.len()];
                    for r in 0..l.rank {
                        for o in 0..l.n_out {
                            t[o * l.rank + r] = b_eff[r * l.n_out + o];
                        }
                    }
                    Some(MatDev::upload(&t, l.n_out, l.rank).map(|m| SiteB {
                        site: l.site,
                        b: m.buf,
                        n_out: l.n_out,
                    }))
                })
                .collect::<Result<Vec<_>, _>>()?;
            coda.push(CodaDev {
                layer: CORE_END + j,
                a,
                b,
            });
        }
        let zeros = |n: usize| Buffer::alloc(n);
        Ok(LoopGpu {
            cfg: w.cfg.clone(),
            d,
            entry,
            steps,
            coda,
            folds,
            ns: zeros(d)?,
            na: zeros(d)?,
            cat: zeros(2 * d)?,
            ratio: zeros(1)?,
            t_rank: zeros(w.cfg.entry_rank.max(w.cfg.mixer_rank))?,
            delta: zeros(d)?,
            s_hat: zeros(d)?,
            xg: zeros(d)?,
            lora_t: zeros(rank.max(1))?,
            cd_w: Buffer::from_host(&[w.cfg.cd_omega])?,
        })
    }
}

/// Which adapter set a block applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stamp {
    /// Extra core pass `pass` (1-based), core step `step` (0..16).
    Core { pass: usize, step: usize },
    /// Coda layer `layer` (40..).
    Coda { layer: usize },
}

fn upload_fold(f: &LoopFold, steps: &[StepDev], d: usize, rank: usize) -> Result<FoldDev, String> {
    let mut out = FoldDev {
        passes: f.passes,
        entry_gs: Vec::with_capacity(f.passes - 1),
        entry_gm: Vec::with_capacity(f.passes - 1),
        mix_g: Vec::with_capacity(f.passes - 1),
        mix_dk: Vec::with_capacity(f.passes - 1),
        b: Vec::with_capacity(f.passes - 1),
    };
    for p in 1..f.passes {
        let (gs, gm) = f.entry_gates(p, d);
        out.entry_gs.push(Buffer::from_host(gs)?);
        out.entry_gm.push(Buffer::from_host(gm)?);
        let mut g_row = Vec::with_capacity(steps.len());
        let mut dk_row = Vec::with_capacity(steps.len());
        let mut b_row = Vec::with_capacity(steps.len());
        for (step, sd) in steps.iter().enumerate() {
            let (g, dk) = f.mixer_gates(p, step, d);
            g_row.push(Buffer::from_host(g)?);
            dk_row.push(Buffer::from_host(dk)?);
            let sites =
                sd.a.iter()
                    .map(|sa| -> Result<SiteB, String> {
                        let b_eff = f.lora_b[p - 1][step][site_index(sa.site)]
                            .as_ref()
                            .ok_or_else(|| {
                                format!("pass {p} step {step}: no folded b for {:?}", sa.site)
                            })?;
                        let n_out = b_eff.len() / rank;
                        // Host `b_eff` is [rank][n_out]; the kernel wants [n_out][rank].
                        let mut t = vec![0.0f32; b_eff.len()];
                        for r in 0..rank {
                            for o in 0..n_out {
                                t[o * rank + r] = b_eff[r * n_out + o];
                            }
                        }
                        let m = MatDev::upload(&t, n_out, rank)?;
                        Ok(SiteB {
                            site: sa.site,
                            b: m.buf,
                            n_out,
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            b_row.push(sites);
        }
        out.mix_g.push(g_row);
        out.mix_dk.push(dk_row);
        out.b.push(b_row);
    }
    Ok(out)
}
