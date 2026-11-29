// SPDX-License-Identifier: Apache-2.0
//! Loading and folding the looped adapter checkpoint. Split out of `loopw.rs`
//! so each file stays readable.

use std::path::Path;

use crate::config::Config;
use crate::loopfold::{fold, fold_b, EntryRaw};
use crate::loopw::{
    site_index, CodaBlock, CoreLora, CoreStepW, EntryW, LoopConfig, LoopFold, LoopWeights, SITES,
    SLOTS,
};
use crate::safetensors::SafeTensors;

impl LoopWeights {
    /// Load the F32 safetensors checkpoint and fold it for every `T` in `ts`
    /// (values below 2 are ignored). No sidecar: 240 MB of F32 is read once.
    pub fn load(
        path: impl AsRef<Path>,
        base: &Config,
        lc: &LoopConfig,
        ts: &[usize],
    ) -> Result<LoopWeights, String> {
        let path = path.as_ref();
        let st = SafeTensors::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let d = base.n_embd;
        let need = |name: &str, shape: &[usize]| -> Result<Vec<f32>, String> {
            let e = st.entry(name).map_err(|e| format!("{name}: {e}"))?;
            if !e
                .shape
                .iter()
                .map(|v| *v as usize)
                .eq(shape.iter().copied())
            {
                return Err(format!("{name}: shape {:?}, expected {shape:?}", e.shape));
            }
            st.f32_vec(name).map_err(|e| format!("{name}: {e}"))
        };
        let rm = lc.mixer_rank;
        let re = lc.entry_rank;

        // Workspace entry: `entry_a` is [R, 2D], `entry_b` is [D, R].
        let entry_a = need("workspace_entry.entry_a", &[re, 2 * d])?;
        let entry_b = need("workspace_entry.entry_b", &[d, re])?;
        let entry = EntryW {
            norm_s: need("workspace_entry.norm_s.weight", &[d])?,
            norm_a: need("workspace_entry.norm_a.weight", &[d])?,
            a: entry_a,
            b: entry_b,
            rank: re,
        };
        let g_state_base = need("workspace_entry.g_state_base", &[d])?;
        let g_state_pass = need("workspace_entry.g_state_pass", &[SLOTS, d])?;
        let g_state_rem = need("workspace_entry.g_state_rem", &[SLOTS, d])?;
        let g_mix_base = need("workspace_entry.g_mix_base", &[d])?;
        let g_mix_pass = need("workspace_entry.g_mix_pass", &[SLOTS, d])?;
        let g_mix_rem = need("workspace_entry.g_mix_rem", &[SLOTS, d])?;
        let raw = EntryRaw {
            state_base: &g_state_base,
            state_pass: &g_state_pass,
            state_rem: &g_state_rem,
            mix_base: &g_mix_base,
            mix_pass: &g_mix_pass,
            mix_rem: &g_mix_rem,
        };

        let mut steps = Vec::with_capacity(crate::loopw::CORE_END - crate::loopw::CORE_START);
        for i in 0..(crate::loopw::CORE_END - crate::loopw::CORE_START) {
            let pfx = format!("core_steps.{i}.mixer.");
            let mix_a = need(&format!("{pfx}mix_a"), &[rm, d])?;
            let mix_b = need(&format!("{pfx}mix_b"), &[d, rm])?;
            steps.push(CoreStepW {
                norm: need(&format!("{pfx}norm.weight"), &[d])?,
                mix_a,
                mix_b,
                rank: rm,
                gamma_base: need(&format!("{pfx}gamma"), &[d])?,
                gamma_pass: need(&format!("{pfx}gamma_pass"), &[SLOTS, d])?,
                gamma_rem: need(&format!("{pfx}gamma_rem"), &[SLOTS, d])?,
                dk_base: need(&format!("{pfx}delta_kappa"), &[d])?,
                dk_pass: need(&format!("{pfx}dkappa_pass"), &[SLOTS, d])?,
                dk_rem: need(&format!("{pfx}dkappa_rem"), &[SLOTS, d])?,
                lora: load_sites(&st, &format!("core_steps.{i}.layer"), lc, true)?,
            });
        }

        let scale = lc.lora_alpha / lc.lora_rank as f32;
        let mut coda = Vec::with_capacity(lc.coda_lora_layers);
        for j in 0..lc.coda_lora_layers {
            let loras = load_sites(&st, &format!("coda.{j}"), lc, false)?;
            let mut b_eff: [Option<Vec<f32>>; 10] = Default::default();
            for l in &loras {
                b_eff[site_index(l.site)] = Some(fold_b(l, scale, None, 0, 0));
            }
            coda.push(CodaBlock { loras, b_eff });
        }

        let mut folds: Vec<LoopFold> = Vec::with_capacity(ts.len());
        for &t in ts {
            if t < 2 {
                continue;
            }
            if t > SLOTS + 1 {
                return Err(format!("--loop-passes {t} outside 1..={}", SLOTS + 1));
            }
            folds.push(fold(t, lc, d, &raw, &steps));
        }

        Ok(LoopWeights {
            cfg: lc.clone(),
            d,
            entry,
            steps,
            coda,
            folds,
        })
    }
}

fn load_sites(
    st: &SafeTensors,
    pfx: &str,
    lc: &LoopConfig,
    gated: bool,
) -> Result<Vec<CoreLora>, String> {
    let mut out = Vec::new();
    let rank = lc.lora_rank;
    for site in SITES {
        let a_name = format!("{pfx}.{}.lora_a", site.name());
        if !st.has(&a_name) {
            continue;
        }
        let a = st.f32_vec(&a_name).map_err(|e| format!("{a_name}: {e}"))?;
        let b_name = format!("{pfx}.{}.lora_b", site.name());
        let b = st.f32_vec(&b_name).map_err(|e| format!("{b_name}: {e}"))?;
        if a.len() % rank != 0 || b.len() % rank != 0 {
            return Err(format!(
                "{pfx}: adapter widths are not multiples of rank {rank}"
            ));
        }
        let n_in = a.len() / rank;
        let (pass_delta, rem_delta) = if gated {
            let p = format!("{pfx}.{}.pass_delta", site.name());
            let r = format!("{pfx}.{}.rem_delta", site.name());
            (
                Some(st.f32_vec(&p).map_err(|e| format!("{p}: {e}"))?),
                Some(st.f32_vec(&r).map_err(|e| format!("{r}: {e}"))?),
            )
        } else {
            (None, None)
        };
        let n_out = b.len() / rank;
        out.push(CoreLora {
            site,
            a,
            b,
            n_in,
            n_out,
            rank,
            pass_delta,
            rem_delta,
        });
    }
    Ok(out)
}
