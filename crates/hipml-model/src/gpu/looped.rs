// SPDX-License-Identifier: Apache-2.0
//! The looped token path: enable it on an engine, set a pass count, and run.
//!
//! Extra passes are appended blocks that borrow the resident base weights and
//! own their KV rows and GDN state, so the looped step below is the stock block
//! body with two differences: the adapter deltas are added between a projection
//! and its consumer, and the pass blocks read their own caches.
//!
//! Phase 1 runs this path eager: the captured token graph replays a fixed launch
//! sequence, so [`GpuEngine::build_token_graph`] refuses a looped engine and the
//! decode loop stays on the eager path. See `docs/looped.md`.

use hipml_core::loopw::{LoopWeights, CORE_END, CORE_START};
use hipml_hip::Buffer;

use super::loop_run::{LoopGpu, Stamp};
use super::*;

impl GpuEngine<'_> {
    /// Whether a looped adapter set is loaded.
    pub fn has_loop(&self) -> bool {
        self.loop_gpu.is_some()
    }

    /// The pass count the next token will use (1 is the stock path).
    pub fn loop_passes(&self) -> usize {
        self.passes
    }

    /// The largest pass count the loaded adapters were folded for.
    pub fn max_loop_passes(&self) -> usize {
        self.pass_blocks.len() + 1
    }

    /// Set the pass count for the next token. Clamped to the folded set; 1 is
    /// stock and always allowed. The per-pass KV and GDN state already exists,
    /// so this costs no allocation and never reloads weights.
    pub fn set_loop_passes(&mut self, passes: usize) -> Result<(), String> {
        if passes <= 1 {
            self.passes = 1;
            return Ok(());
        }
        if self.loop_gpu.is_none() {
            return Err("no --loop-adapter loaded, so the pass count is 1".to_string());
        }
        if passes > self.max_loop_passes() {
            return Err(format!(
                "requested {passes} passes, adapters were folded for at most {}",
                self.max_loop_passes()
            ));
        }
        self.passes = passes;
        Ok(())
    }

    /// Attach the folded adapters and append one set of pass blocks per extra
    /// pass, up to the largest folded `T`. The blocks repeat layers
    /// [`CORE_START`]..[`CORE_END`] and allocate their own caches; every weight
    /// they read is the same resident payload the base blocks use.
    pub fn enable_loop(&mut self, w: &LoopWeights, max_passes: usize) -> Result<(), String> {
        w.cfg.check(&self.cfg)?;
        let model = self.model;
        let cfg = self.cfg.clone();
        let launcher = model.launcher();
        let max = max_passes.max(1);
        let mut appended: Vec<Block<'_>> = Vec::new();
        let mut pass_blocks: Vec<Vec<usize>> = Vec::new();
        for _pass in 1..max {
            let mut row = Vec::with_capacity(CORE_END - CORE_START);
            for i in CORE_START..CORE_END {
                let attn_norm =
                    Buffer::from_host(&model.f32_vec(&format!("blk.{i}.attn_norm.weight"))?)?;
                let post_norm = Buffer::from_host(
                    &model.f32_vec(&format!("blk.{i}.post_attention_norm.weight"))?,
                )?;
                let ffn = Ffn::Dense {
                    gate: Proj::of(model, &format!("blk.{i}.ffn_gate.weight"))?,
                    up: Proj::of(model, &format!("blk.{i}.ffn_up.weight"))?,
                    down: Proj::of(model, &format!("blk.{i}.ffn_down.weight"))?,
                    jobs: None,
                };
                let kind = if cfg.is_recr[i] {
                    BlockKind::Ssm(build_ssm(model, launcher, &cfg, i, false)?)
                } else if let Some(dtype) = self.kv_mode.dtype() {
                    BlockKind::Full {
                        attn: build_attn(model, launcher, &cfg, i, MIRROR_ROWS)?,
                        deep: Some(DeepKv::new(&cfg, self.n_ctx, dtype)?),
                    }
                } else {
                    BlockKind::Full {
                        attn: build_attn(model, launcher, &cfg, i, self.n_ctx)?,
                        deep: None,
                    }
                };
                row.push(self.layers.len() + appended.len());
                appended.push(Block {
                    attn_norm,
                    post_norm,
                    ffn,
                    kind,
                });
            }
            pass_blocks.push(row);
        }
        self.layers.append(&mut appended);
        self.pass_blocks = pass_blocks;
        self.loop_gpu = Some(LoopGpu::new(w, &cfg)?);
        self.passes = w.cfg.passes.min(max);
        Ok(())
    }

    /// One token through the looped forward. `passes == 1` never reaches here.
    pub(super) fn run_token_looped(
        &self,
        token: u32,
        st: &mut GpuState,
        set_step: bool,
        head: bool,
    ) -> Result<(), String> {
        let l = self.model.launcher();
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let pos = st.pos;
        let lp = self
            .loop_gpu
            .as_ref()
            .ok_or_else(|| "looped path without adapters".to_string())?;
        let passes = self.passes;
        if passes < 2 || passes > self.pass_blocks.len() + 1 {
            return Err(format!("pass count {passes} is not enabled"));
        }
        if set_step {
            l.set_step(pos, pos + 1, token as usize)?;
        }
        l.embed_row_dev(self.embed.2, self.embed.0, self.embed.1, &self.x, n)?;

        for i in 0..CORE_START {
            self.step_block_looped(i, None, pos)?;
        }
        self.la_anchor.copy_from_device_on(&self.x, n, l.stream())?;
        for i in CORE_START..CORE_END {
            self.step_block_looped(i, None, pos)?;
        }
        self.la_m0.copy_from_device_on(&self.x, n, l.stream())?;
        self.la_prev.copy_from_device_on(&self.x, n, l.stream())?;

        for p in 1..passes {
            // m_penult is the pass before this one, which LoopCD's `prev` mode
            // uses as its reference.
            self.la_penult
                .copy_from_device_on(&self.la_prev, n, l.stream())?;
            lp.entry_forward(l, passes, p, &self.la_anchor, &self.la_prev, &self.x)?;
            for step in 0..(CORE_END - CORE_START) {
                lp.mixer_forward(l, passes, p, step, &self.x, &self.la_prev)?;
                let idx = self.pass_blocks[p - 1][step];
                self.step_block_looped(idx, Some(Stamp::Core { pass: p, step }), pos)?;
            }
            self.la_prev.copy_from_device_on(&self.x, n, l.stream())?;
        }

        let reference = if lp.cfg.cd_ref_first {
            &self.la_m0
        } else {
            &self.la_penult
        };
        lp.loop_cd(l, &self.la_prev, reference, &self.la_out)?;
        self.x.copy_from_device_on(&self.la_out, n, l.stream())?;

        for i in CORE_END..cfg.n_layer {
            self.step_block_looped(i, Some(Stamp::Coda { layer: i }), pos)?;
        }

        st.pos += 1;
        l.rmsnorm_buf(&self.x, &self.output_norm, &self.final_h, n, cfg.eps)?;
        if !head {
            return Ok(());
        }
        let out = self
            .model
            .tensor(crate::OUTPUT)
            .ok_or_else(|| "model has no output.weight".to_string())?;
        l.run_quant_resident(
            gemv_entry(out.ty())?,
            out.buffer(),
            &self.final_h,
            &self.logits,
            cfg.n_vocab,
            n,
        )
    }

    /// The stock block body with the adapter deltas spliced in. `stamp` selects
    /// the adapter set; `None` is the pass-0 / prelude path.
    fn step_block_looped(
        &self,
        idx: usize,
        stamp: Option<Stamp>,
        pos: usize,
    ) -> Result<(), String> {
        let l = self.model.launcher();
        let cfg = &self.cfg;
        let block = &self.layers[idx];
        let lp = self.loop_gpu.as_ref();
        let (attn_pairs, ssm_pairs, up_pair, down_pair) = match (stamp, lp) {
            (Some(st), Some(lp)) => {
                let (up, down) = lp.mlp_pairs(st);
                (lp.attn_pairs(st), lp.ssm_pairs(st), up, down)
            }
            _ => (Vec::new(), Vec::new(), None, None),
        };
        let lora_t = lp.map(|p| &p.lora_t);

        let block_out: &Buffer = match &block.kind {
            BlockKind::Ssm(s) => {
                l.rmsnorm_buf(&self.x, &block.attn_norm, s.input(), cfg.n_embd, cfg.eps)?;
                s.gemvs()?;
                if !ssm_pairs.is_empty() {
                    s.apply_loras_in(
                        l,
                        s.input(),
                        lora_t.expect("pairs imply adapters"),
                        &ssm_pairs,
                    )?;
                }
                s.recurrent()?;
                s.output_gemv()?;
                if !ssm_pairs.is_empty() {
                    s.apply_loras_out(l, lora_t.expect("pairs imply adapters"), &ssm_pairs)?;
                }
                s.output()
            }
            BlockKind::Full { attn, deep: None } => {
                l.rmsnorm_buf(&self.x, &block.attn_norm, &self.t, cfg.n_embd, cfg.eps)?;
                attn.qkv_gemvs(l, &self.t)?;
                if !attn_pairs.is_empty() {
                    attn.apply_loras_qkv(
                        l,
                        &self.t,
                        lora_t.expect("pairs imply adapters"),
                        &attn_pairs,
                    )?;
                }
                attn.front_only(l)?;
                attn.append_at(l, attn.k_buf().as_ptr(), attn.v_buf().as_ptr())?;
                attn.attention_at(l, attn.q_buf().as_ptr(), attn.attn_out().as_ptr(), pos)?;
                attn.q_gate_only(l)?;
                attn.out_gemv(l)?;
                if !attn_pairs.is_empty() {
                    attn.apply_loras_out(l, lora_t.expect("pairs imply adapters"), &attn_pairs)?;
                }
                attn.output()
            }
            BlockKind::Full {
                attn,
                deep: Some(dk),
            } => {
                l.rmsnorm_buf(&self.x, &block.attn_norm, &self.t, cfg.n_embd, cfg.eps)?;
                attn.qkv_gemvs(l, &self.t)?;
                if !attn_pairs.is_empty() {
                    attn.apply_loras_qkv(
                        l,
                        &self.t,
                        lora_t.expect("pairs imply adapters"),
                        &attn_pairs,
                    )?;
                }
                attn.front_only(l)?;
                l.kv_encode(
                    dk.dtype.id(),
                    attn.k_buf(),
                    attn.v_buf(),
                    &dk.k,
                    &dk.v,
                    cfg.n_head_kv,
                    cfg.head_dim,
                    dk.seq,
                )?;
                deep_attention(l, cfg, attn, dk, pos)?;
                attn.q_gate_only(l)?;
                attn.out_gemv(l)?;
                if !attn_pairs.is_empty() {
                    attn.apply_loras_out(l, lora_t.expect("pairs imply adapters"), &attn_pairs)?;
                }
                attn.output()
            }
        };

        l.residual_buf(&self.x, block_out, &self.x1, cfg.n_embd)?;
        l.rmsnorm_buf(&self.x1, &block.post_norm, &self.t, cfg.n_embd, cfg.eps)?;
        match &block.ffn {
            Ffn::Dense { gate, up, down, .. } => {
                gate.gemv(l, &self.t, &self.gate)?;
                up.gemv(l, &self.t, &self.up)?;
                if let (Some(p), Some(t)) = (up_pair, lora_t) {
                    l.lora_add(&self.t, p.1, p.2, t, &self.up, p.3, p.4, p.5)?;
                }
                l.silu_mul_buf(&self.gate, &self.up, &self.act, cfg.n_ff)?;
                down.gemv(l, &self.act, &self.down)?;
                if let (Some(p), Some(t)) = (down_pair, lora_t) {
                    l.lora_add(&self.act, p.1, p.2, t, &self.down, p.3, p.4, p.5)?;
                }
                l.residual_buf(&self.down, &self.x1, &self.x, cfg.n_embd)
            }
            Ffn::Moe(_) => {
                Err("looped adapters need the dense 27B file, not a MoE one".to_string())
            }
        }
    }
}
