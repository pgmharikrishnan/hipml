// SPDX-License-Identifier: Apache-2.0
//! Chunked prefill: a prompt tile as batched GEMMs instead of N decode steps.
//!
//! The decode graph is one token at a time, so a 512-token prompt streams the
//! whole 15.89 GiB of weights 512 times. Here a chunk of `T` tokens streams them
//! once: every projection becomes a tiled GEMM over the chunk, and only the work
//! that is genuinely sequential in time — the gated-delta-net recurrence, the
//! conv window, rope, the KV append and causal attention — stays per token.
//!
//! ```text
//! xc  = embed(tokens)                         T launches (one row each)
//! per layer:
//!   tc   = rmsnorm_rows(xc, attn_norm)
//!   block = chunk projections + per-token recurrence/attention
//!   x1c  = xc + block;  tc = rmsnorm_rows(x1c, post_attention_norm)  (fused)
//!   act  = silu(gemm(gate, tc)) * gemm(up, tc)
//!   xc   = x1c + gemm(down, act)                                     (+ next norm, fused)
//! logits = lm_head(rmsnorm(last row))
//! ```
//!
//! Numerics: the projections use the tiled prefill GEMM, which accumulates a
//! 32-value k-tile at a time rather than the GEMV's 2,048-value shared tile, so
//! a chunk can differ from the token loop in the last bits. Everything else is
//! the same kernel chain, and the decode path is unchanged: `--prefill-chunk`
//! opts in, the token loop remains the default and the parity reference.

use super::*;
use hipml_hip::Buffer;
use hipml_kernels::ssm::SsmChunk;
use std::time::Instant;

use crate::gpu_weights::{gemv_entry, Proj};
use crate::OUTPUT;

/// Where a chunk's wall time went, measured with one stream sync per stage.
///
/// Only `gpu-bench --prefill-split` asks for it; the ordinary path passes
/// `None` and pays nothing but a branch.
#[derive(Default, Debug)]
pub struct PrefillReport {
    pub embed_ms: f64,
    /// RMS norms, residuals, SwiGLU and the output norm.
    pub elementwise_ms: f64,
    /// Attention q/k/v/o projections.
    pub attn_gemm_ms: f64,
    /// GDN qkv/gate/out projections (alpha/beta are f32 and tiny).
    pub ssm_gemm_ms: f64,
    /// FFN gate/up/down and the SwiGLU between them.
    pub ffn_gemm_ms: f64,
    /// Output norm, `lm_head` and argmax.
    pub final_ms: f64,
    /// The chunked GDN chain (gates, conv, L2, recurrence, gated RMS).
    pub ssm_seq_ms: f64,
    /// Per-token full-attention chain and its output projection.
    pub attn_seq_ms: f64,
    /// The MoE token loop: a mixture-of-experts chunk runs one decode step per
    /// prompt token, so its whole cost lands here rather than in the per-stage
    /// buckets above.
    pub token_loop_ms: f64,
    last: Option<Instant>,
}

impl PrefillReport {
    fn start(&mut self) {
        self.last = Some(Instant::now());
    }

    fn lap(&mut self, l: &hipml_kernels::Launcher, slot: fn(&mut PrefillReport) -> &mut f64) {
        let Some(last) = self.last else { return };
        if l.synchronize().is_ok() {
            let now = Instant::now();
            *slot(self) += now.duration_since(last).as_secs_f64() * 1e3;
            self.last = Some(now);
        }
    }

    pub fn total_ms(&self) -> f64 {
        self.embed_ms
            + self.elementwise_ms
            + self.attn_gemm_ms
            + self.ssm_gemm_ms
            + self.ffn_gemm_ms
            + self.final_ms
            + self.ssm_seq_ms
            + self.attn_seq_ms
            + self.token_loop_ms
    }
}

/// Chunk scratch, one set shared by every layer (layers run in sequence).
pub(crate) struct Chunk {
    /// Residual stream and its two normalised copies, `[T][n_embd]`.
    pub x: Buffer,
    pub x1: Buffer,
    pub t: Buffer,
    /// FFN activations, `[T][n_ff]`.
    pub gate: Buffer,
    pub up: Buffer,
    pub act: Buffer,
    pub down: Buffer,
    /// Gated-delta-net chunk.
    pub ssm: SsmChunk,
    /// Attention chunk: q|gate rows, q, k, v, out, and the layer output.
    pub qg: Buffer,
    pub q: Buffer,
    pub aq_gate: Buffer,
    pub k: Buffer,
    pub v: Buffer,
    pub aout: Buffer,
    pub y: Buffer,
    /// fp16 copy of the activation tile, converted once per projection. Holds
    /// `tokens * max(n_embd, n_ff, ssm inner)` halves, i.e. half that many
    /// 4-byte words.
    pub xh: Buffer,
    /// fp16 activation the fused ffn epilogue writes: `tokens * n_ff` halves.
    /// Separate from `xh` because the launch that writes it is still reading
    /// `xh`, and the two tiles overlap.
    pub acth: Buffer,
    /// Second k-partial for split-K ffn projections. Sized for the largest
    /// `tokens * rows` the split predicate can select at any tile length up to
    /// the chunk capacity (see `prefill_split_scratch_cap`), not for the chunk
    /// alone: a one-token tail at the end of a long prompt still splits the
    /// wide ffn shapes.
    pub sk: Buffer,
    /// Split-K attention partials: `[splits][qslots][n_head][head_dim]` and
    /// `[splits][qslots][n_head][2]`, f32, `qslots` the chunk rounded up to a
    /// 32-query tile. One allocation per engine, reused by every layer.
    pub apart: Buffer,
    pub apart_ml: Buffer,
    /// Key splits the deep chunks use, from `HIPML_ATTN_SPLITS` (default 8,
    /// 1 disables).
    pub attn_splits: usize,
    /// The routed FFN's scratch, present only for a mixture-of-experts model.
    pub moe: Option<super::moe::MoeChunk>,
}

impl Chunk {
    /// `deep` asks for the split-attention scratch: a prompt that never passes
    /// the split gate must not pay to allocate it (the 512-token case is 8x
    /// the partials for no work, and its prefill is under half a second).
    fn new(cfg: &hipml_core::config::Config, tokens: usize, deep: bool) -> Result<Chunk, String> {
        let n = cfg.n_embd;
        let ff = cfg.n_ff;
        let qd = cfg.n_head * cfg.head_dim;
        let w = cfg.n_head_kv * cfg.head_dim;
        let zeros = |len: usize| Buffer::alloc(len);
        let sd = hipml_kernels::ssm::SsmDims::from_config(cfg);
        // The fp16 activation copy must hold the widest tile any projection
        // reads: the ffn tiles, the ssm `out` input and the plain residual.
        let wide = n.max(ff).max(sd.inner());
        // Split-K is chosen per tile, not per prompt: a prompt of 8,193 tokens
        // leaves a one-token final tile, and the wide ffn shapes split there
        // even though the 2,048-token chunk does not. Size the scratch for the
        // worst tile the predicate can select at any length up to the chunk.
        let sk = ::hipml_kernels::prefill_split_scratch_cap(tokens, wide);
        // Split-K attention scratch. `splits` is the env knob; the buffer is
        // capped at 1 GiB so a deep prompt cannot turn it into a residency
        // problem (8 splits of a 2048-token chunk is 403 MiB).
        let qslots = (tokens + 31) / 32 * 32;
        let mut attn_splits = if deep { attn_tile::env_splits() } else { 1 };
        let part_len = |splits: usize| splits * qslots * cfg.n_head * cfg.head_dim;
        while attn_splits > 1 && part_len(attn_splits) * 4 > 1 << 30 {
            attn_splits /= 2;
        }
        Ok(Chunk {
            x: zeros(tokens * n)?,
            x1: zeros(tokens * n)?,
            t: zeros(tokens * n)?,
            gate: zeros(tokens * ff)?,
            up: zeros(tokens * ff)?,
            act: zeros(tokens * ff)?,
            down: zeros(tokens * n)?,
            ssm: SsmChunk::new(&sd, tokens)?,
            qg: zeros(tokens * 2 * qd)?,
            q: zeros(tokens * qd)?,
            aq_gate: zeros(tokens * qd)?,
            k: zeros(tokens * w)?,
            v: zeros(tokens * w)?,
            aout: zeros(tokens * qd)?,
            y: zeros(tokens * n)?,
            xh: zeros((tokens * wide + 1) / 2)?,
            // The fused ffn epilogue writes its fp16 activation here rather
            // than into `xh`, which is still the activation of the launch that
            // produced it.
            acth: zeros((tokens * ff + 1) / 2)?,
            sk: zeros(sk)?,
            apart: zeros(part_len(attn_splits).max(1))?,
            apart_ml: zeros((attn_splits * qslots * cfg.n_head * 2).max(2))?,
            attn_splits,
            moe: match cfg.n_expert {
                0 => None,
                _ => Some(super::moe::MoeChunk::new(cfg, tokens)?),
            },
        })
    }

    fn bytes(&self) -> usize {
        (self.x.len()
            + self.x1.len()
            + self.t.len()
            + self.gate.len()
            + self.up.len()
            + self.act.len()
            + self.down.len()
            + self.qg.len()
            + self.q.len()
            + self.aq_gate.len()
            + self.k.len()
            + self.v.len()
            + self.aout.len()
            + self.y.len()
            + self.xh.len()
            + self.acth.len()
            + self.sk.len()
            + self.apart.len()
            + self.apart_ml.len())
            * 4
            + self.ssm.bytes()
            + self.moe.as_ref().map_or(0, |m| m.bytes())
    }
}

impl<'a> GpuEngine<'a> {
    /// One prefill tile with a caller-owned scratch capacity and the split
    /// decision fixed by the whole prompt, not by the tile length.
    ///
    /// The serving loop never has the whole prompt at once: it hands the
    /// engine a 256-token tile at a time so decode of the running batch can
    /// interleave. `prefill_chunked` derives the split scratch from the total
    /// length, which is right for one call; this entry point takes the same
    /// decision from the scheduler and keeps the scratch at `cap`.
    pub fn prefill_tile(
        &mut self,
        tokens: &[u32],
        st: &mut GpuState,
        cap: usize,
        deep: bool,
    ) -> Result<u32, String> {
        self.prefill_tile_capture(tokens, st, cap, deep, None)
    }

    /// `prefill_tile`, also writing every token's post-norm hidden row at its
    /// absolute position into `capture` (the MTP drafter's prompt input).
    pub fn prefill_tile_capture(
        &mut self,
        tokens: &[u32],
        st: &mut GpuState,
        cap: usize,
        deep: bool,
        capture: Option<&Buffer>,
    ) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("empty prefill tile".to_string());
        }
        let cap = cap.max(tokens.len()).max(1);
        self.ensure_chunk(cap, deep)?;
        self.forward_chunk_capture(tokens, st, &mut None, capture)
    }

    /// Whether a prompt of `tokens` length reaches the split-attention gate.
    /// The serving loop asks once per request so every tile uses one scratch
    /// shape.
    pub fn prefill_wants_deep(tokens: usize) -> bool {
        Self::wants_deep(tokens)
    }

    /// Prefill `tokens` in tiles of `chunk` tokens; returns the id for the last
    /// token, i.e. the first sampled token of the reply.
    pub fn prefill_chunked(
        &mut self,
        tokens: &[u32],
        st: &mut GpuState,
        chunk: usize,
    ) -> Result<u32, String> {
        // Scratch is sized by the chunk, so a short prompt never asks for more.
        let chunk = chunk.min(tokens.len()).max(1);
        let deep = Self::wants_deep(tokens.len());
        self.ensure_chunk(chunk, deep)?;
        let mut rep: Option<PrefillReport> = None;
        let mut last = 0u32;
        for tile in tokens.chunks(chunk) {
            last = self.forward_chunk(tile, st, &mut rep)?;
        }
        Ok(last)
    }

    /// Same prefill, with the time per stage measured by synchronizing between
    /// them. Slower than `prefill_chunked`; this is the breakdown command.
    pub fn prefill_chunked_report(
        &mut self,
        tokens: &[u32],
        st: &mut GpuState,
        chunk: usize,
    ) -> Result<(u32, PrefillReport), String> {
        let chunk = chunk.min(tokens.len()).max(1);
        let deep = Self::wants_deep(tokens.len());
        self.ensure_chunk(chunk, deep)?;
        let mut rep = Some(PrefillReport::default());
        let mut last = 0u32;
        for tile in tokens.chunks(chunk) {
            last = self.forward_chunk(tile, st, &mut rep)?;
        }
        Ok((last, rep.unwrap_or_default()))
    }

    /// Same prefill, but also return the full logit vector for the last prompt
    /// token. The chunked path already computed it in `self.logits`; this is the
    /// diagnostic a cross-engine divergence needs (top-k margin under hipml).
    pub fn prefill_chunked_logits(
        &mut self,
        tokens: &[u32],
        st: &mut GpuState,
        chunk: usize,
    ) -> Result<(u32, Vec<f32>), String> {
        let chunk = chunk.min(tokens.len()).max(1);
        let deep = Self::wants_deep(tokens.len());
        self.ensure_chunk(chunk, deep)?;
        let mut last = 0u32;
        for tile in tokens.chunks(chunk) {
            last = self.forward_chunk(tile, st, &mut None)?;
        }
        let logits = self.logits.to_host()?;
        Ok((last, logits))
    }

    /// Same prefill, but also write every token's post-`output_norm` hidden
    /// state into `capture` at its absolute row. The speculative driver seeds
    /// the MTP drafter from these rows.
    pub fn prefill_chunked_capture(
        &mut self,
        tokens: &[u32],
        st: &mut GpuState,
        chunk: usize,
        capture: &Buffer,
    ) -> Result<u32, String> {
        let chunk = chunk.min(tokens.len()).max(1);
        let deep = Self::wants_deep(tokens.len());
        self.ensure_chunk(chunk, deep)?;
        let mut last = 0u32;
        for tile in tokens.chunks(chunk) {
            last = self.forward_chunk_capture(tile, st, &mut None, Some(capture))?;
        }
        Ok(last)
    }

    /// A mixture-of-experts chunk: the decode path once per token.
    ///
    /// Correct and slow by construction — every prompt token streams the whole
    /// model, 613 MB of expert gather included, instead of the 9.6 MB/token a
    /// bucketed grouped GEMM would read. That is the deferred fast path, and
    /// `docs/notes/moe.md` carries its measured price.
    ///
    /// `capture` still works: `run_token` leaves the post-`output_norm` row in
    /// `final_h`, so each token's row is copied into the capture buffer after
    /// its step. That is what `ppl` reads.
    fn forward_chunk_token_loop(
        &mut self,
        tokens: &[u32],
        st: &mut GpuState,
        rep: &mut Option<PrefillReport>,
        capture: Option<&Buffer>,
    ) -> Result<u32, String> {
        let n = self.cfg.n_embd;
        let pos0 = st.pos;
        let t = Instant::now();
        let n_tok = tokens.len();
        for (i, &id) in tokens.iter().enumerate() {
            // Only the last prompt token needs the vocabulary projection; the
            // others still run `output_norm` so a capture has every row.
            self.run_token(id, st, true, i + 1 == n_tok)?;
            if let Some(cap) = capture {
                let l = self.model.launcher();
                self.final_h
                    .copy_to_offset_on(cap, (pos0 + i) * n, n, l.stream())?;
            }
        }
        if let Some(r) = rep.as_mut() {
            r.token_loop_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        let l = self.model.launcher();
        if !self.ablate.dropped(Stage::Argmax) {
            l.argmax_buf(
                &self.logits,
                &self.arg_v,
                &self.arg_i,
                &self.arg_out,
                self.cfg.n_vocab,
                ARGMAX_PARTS,
            )?;
        }
        l.synchronize()?;
        let bytes = self.arg_out.download_bytes(0, 4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// One chunk through the whole graph. `st.pos` advances by the chunk length.
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        st: &mut GpuState,
        rep: &mut Option<PrefillReport>,
    ) -> Result<u32, String> {
        self.forward_chunk_capture(tokens, st, rep, None)
    }

    fn forward_chunk_capture(
        &mut self,
        tokens: &[u32],
        st: &mut GpuState,
        rep: &mut Option<PrefillReport>,
        capture: Option<&Buffer>,
    ) -> Result<u32, String> {
        let n_tok = tokens.len();
        let pos0 = st.pos;
        if n_tok == 0 {
            return Err("empty chunk".to_string());
        }
        if self.cfg.n_expert > 0 && n_tok < moe_prefill_min_tokens() {
            // A tile this short pads so hard that the bucketed path reads more
            // than the 8-of-256 gather the decode step already does: on
            // `moe-gate`'s 9-token prompt it rounds 72 slots up to 2,624 across
            // 41 experts, 36.4x. The token loop is the fallback, and it is the
            // path `moe-gate` pins. `docs/notes/moe.md` §8.6 has the factors.
            return self.forward_chunk_token_loop(tokens, st, rep, capture);
        }
        let cfg = self.cfg.clone();
        let n = cfg.n_embd;
        let l = self.model.launcher();

        // Scratch is allocated once per engine and reused by every tile: a
        // 150 MiB scratch is ~20 hipMalloc calls, which is most of a short
        // prompt's wall time if it is rebuilt per chunk.
        let (cap, c) = self
            .chunk
            .as_ref()
            .ok_or_else(|| "chunk scratch not allocated".to_string())?;
        if *cap < n_tok {
            return Err(format!("chunk of {n_tok} tokens exceeds scratch {cap}"));
        }
        // The embedding table and the lm head are the model's, not the engine's.
        let embed = self.embed;
        if let Some(r) = rep.as_mut() {
            r.start();
        }
        for (t, &id) in tokens.iter().enumerate() {
            l.embed_row_at(embed.2, embed.0, id as usize, embed.1, &c.x, t * n, n)?;
        }
        if let Some(r) = rep.as_mut() {
            r.lap(l, |r| &mut r.embed_ms);
        }

        // The first layer's input norm has no residual to fold into it (the
        // embedding wrote `x` directly); every later layer's input norm is
        // fused with the residual that produces its input at the bottom of the
        // loop.
        l.rmsnorm_rows(&c.x, &self.layers[0].attn_norm, &c.t, n, cfg.eps, n_tok)?;
        if let Some(r) = rep.as_mut() {
            r.lap(l, |r| &mut r.elementwise_ms);
        }
        for i in 0..layer_limit(self.layers.len()).min(self.cfg.n_layer) {
            let block = &self.layers[i];
            let block_out: &Buffer = match &block.kind {
                BlockKind::Ssm(s) => {
                    s.project_chunk(l, &c.t, &c.xh, &c.ssm, n_tok)?;
                    if let Some(r) = rep.as_mut() {
                        r.lap(l, |r| &mut r.ssm_gemm_ms);
                    }
                    if std::env::var_os("HIPML_TOKEN_STEPS").is_some() {
                        for t in 0..n_tok {
                            s.step_chunk_row(&c.ssm, t)?;
                        }
                    } else {
                        s.steps_chunk(&c.ssm, n_tok)?;
                    }
                    s.out_chunk(l, &c.xh, &c.ssm, n_tok)?;
                    if let Some(r) = rep.as_mut() {
                        r.lap(l, |r| &mut r.ssm_seq_ms);
                    }
                    &c.ssm.out
                }
                BlockKind::Full { attn, deep } => {
                    // One batched GEMM per chunk for q/k/v, then the cache-
                    // dependent attention tile (q8/q4 read in place, or the
                    // row-at-a-time fallback).
                    attn.project_chunk(l, &c.t, &c.xh, &c.qg, &c.k, &c.v, n_tok)?;
                    if let Some(r) = rep.as_mut() {
                        r.lap(l, |r| &mut r.attn_gemm_ms);
                    }
                    attn_tile::attention_tile(l, &cfg, attn, deep.as_ref(), c, pos0, n_tok)?;
                    attn.apply_output_chunk(l, &c.aout, &c.aq_gate, &c.y, n_tok)?;
                    if let Some(r) = rep.as_mut() {
                        r.lap(l, |r| &mut r.attn_seq_ms);
                    }
                    &c.y
                }
            };
            l.residual_rmsnorm_or_pair(
                &c.x,
                block_out,
                &block.post_norm,
                &c.x1,
                &c.t,
                n,
                cfg.eps,
                n_tok,
            )?;
            if let Some(r) = rep.as_mut() {
                r.lap(l, |r| &mut r.elementwise_ms);
            }

            let (ffn_gate, ffn_up, ffn_down) = match &block.ffn {
                Ffn::Dense { gate, up, down, .. } => (gate, up, down),
                Ffn::Moe(m) => {
                    // The routed FFN is its own chunked path: route the tile,
                    // bucket by expert, one grouped GEMM per bank. It writes
                    // `c.down`, which is what the residual below reads.
                    m.forward_chunk(l, c, n_tok)?;
                    if let Some(r) = rep.as_mut() {
                        r.lap(l, |r| &mut r.ffn_gemm_ms);
                    }
                    match self.layers.get(i + 1) {
                        Some(next) => l.residual_rmsnorm_or_pair(
                            &c.down,
                            &c.x1,
                            &next.attn_norm,
                            &c.x,
                            &c.t,
                            n,
                            cfg.eps,
                            n_tok,
                        )?,
                        None => l.residual_buf(&c.down, &c.x1, &c.x, n_tok * n)?,
                    }
                    if let Some(r) = rep.as_mut() {
                        r.lap(l, |r| &mut r.elementwise_ms);
                    }
                    continue;
                }
            };
            if ::hipml_kernels::prefill_v2() {
                // One fp16 copy of the activation tile per projection: the same
                // tile is staged once per output row tile inside the GEMM, so
                // halving its bytes is the cheapest win in the ffn shapes.
                ::hipml_kernels::prefill_xhalf(
                    l.module(),
                    l.stream(),
                    &c.t,
                    &c.xh,
                    n_tok * cfg.n_embd,
                )?;
                // The ffn's gate and up projections are two [n_ff, n_embd]
                // matrices over one activation tile, and the swiGLU needs both
                // values for one output element. The fused launch holds both
                // products in registers, so it stages the tile once and never
                // writes the gate tile. It declines (and the two launches run)
                // when a tensor has no converted-activation tile, the format
                // pair has no instantiation, or the shape is split-K's.
                let acth = if ffn_up.gemm_half_gu(l, ffn_gate, &c.xh, &c.act, &c.acth, n_tok)? {
                    &c.acth
                } else {
                    gemm_v2(l, ffn_gate, &c.t, &c.xh, &c.gate, &c.sk, n_tok)?;
                    // The `up` projection writes the swiGLU activation and its
                    // fp16 copy from its own epilogue, which is where the gate
                    // tile and the output rows already are.
                    if ffn_up.gemm_half_silu(l, &c.xh, &c.gate, &c.act, &c.acth, n_tok)? {
                        &c.acth
                    } else {
                        gemm_v2(l, ffn_up, &c.t, &c.xh, &c.up, &c.sk, n_tok)?;
                        l.silu_mul_buf(&c.gate, &c.up, &c.act, n_tok * cfg.n_ff)?;
                        ::hipml_kernels::prefill_xhalf(
                            l.module(),
                            l.stream(),
                            &c.act,
                            &c.xh,
                            n_tok * cfg.n_ff,
                        )?;
                        &c.xh
                    }
                };
                gemm_v2(l, ffn_down, &c.act, acth, &c.down, &c.sk, n_tok)?;
            } else {
                ffn_gate.gemm(l, &c.t, &c.gate, n_tok)?;
                ffn_up.gemm(l, &c.t, &c.up, n_tok)?;
                l.silu_mul_buf(&c.gate, &c.up, &c.act, n_tok * cfg.n_ff)?;
                ffn_down.gemm(l, &c.act, &c.down, n_tok)?;
            }
            if let Some(r) = rep.as_mut() {
                r.lap(l, |r| &mut r.ffn_gemm_ms);
            }
            // Bottom residual: `x = x1 + down`. When another layer follows,
            // fold its input norm into the same pass; the last layer's `x` is
            // only read by the logits projection, so it stays a bare add.
            match self.layers.get(i + 1) {
                Some(next) => l.residual_rmsnorm_or_pair(
                    &c.down,
                    &c.x1,
                    &next.attn_norm,
                    &c.x,
                    &c.t,
                    n,
                    cfg.eps,
                    n_tok,
                )?,
                None => l.residual_buf(&c.down, &c.x1, &c.x, n_tok * n)?,
            }
            if let Some(r) = rep.as_mut() {
                r.lap(l, |r| &mut r.elementwise_ms);
            }
        }

        // Every row's post-norm hidden state, for the speculative drafter.
        if let Some(cap) = capture {
            let dst =
                unsafe { (cap.as_ptr() as *mut u8).add(pos0 * n * 4) as *mut std::ffi::c_void };
            l.rmsnorm_ptr(c.x.as_ptr(), &self.output_norm, dst, n, cfg.eps, n_tok)?;
        }

        // The chunk's last row is the only one that needs logits.
        let last_row =
            unsafe { (c.x.as_ptr() as *mut u8).add((n_tok - 1) * n * 4) as *mut std::ffi::c_void };
        l.rmsnorm_ptr(
            last_row,
            &self.output_norm,
            self.final_h.as_ptr(),
            n,
            cfg.eps,
            1,
        )?;
        let out = self
            .model
            .tensor(OUTPUT)
            .ok_or_else(|| "model has no output.weight".to_string())?;
        l.run_quant_resident_ptr(
            gemv_entry(out.ty())?,
            out.buffer(),
            self.final_h.as_ptr(),
            self.logits.as_ptr(),
            cfg.n_vocab,
            n,
        )?;
        l.argmax_buf(
            &self.logits,
            &self.arg_v,
            &self.arg_i,
            &self.arg_out,
            cfg.n_vocab,
            ARGMAX_PARTS,
        )?;
        if let Some(r) = rep.as_mut() {
            r.lap(l, |r| &mut r.final_ms);
        }
        l.synchronize()?;
        let bytes = self.arg_out.download_bytes(0, 4)?;
        st.pos += n_tok;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Whether any chunk of a `tokens`-long prompt reaches the split gate.
    /// The last chunk starts at `tokens - 1` when the prompt is one token past
    /// a multiple of the chunk size, so an 8192-token prompt (whose last chunk
    /// starts at 6144) must not allocate the split scratch.
    fn wants_deep(tokens: usize) -> bool {
        attn_tile::split_count(attn_tile::env_splits(), tokens.saturating_sub(1)) > 1
    }

    /// Allocate (or grow) the chunk scratch. Called by `prefill_chunked`.
    fn ensure_chunk(&mut self, tokens: usize, deep: bool) -> Result<(), String> {
        // The chunked graph batches layers 24..39 once; a looped run has to
        // replay them per pass with a workspace entry and a mixer in between.
        // Rather than silently prefilling with the stock forward, refuse.
        if self.passes > 1 {
            return Err(
                "looped runs prefill through the token loop, not the chunked graph".to_string(),
            );
        }
        let have = match &self.chunk {
            Some((cap, c)) => *cap >= tokens && (c.attn_splits > 1) == deep,
            None => false,
        };
        if !have {
            self.chunk = Some((tokens, Chunk::new(&self.cfg, tokens, deep)?));
        }
        Ok(())
    }

    /// Bytes the chunk scratch holds after `prefill_chunked(tokens, ..)`.
    pub fn chunk_bytes(&mut self, tokens: usize) -> usize {
        match self.ensure_chunk(tokens, true) {
            Ok(()) => self.chunk.as_ref().map(|(_, c)| c.bytes()).unwrap_or(0),
            Err(_) => 0,
        }
    }

    /// Whether a tile of `n_tok` prompt tokens takes the bucketed path rather
    /// than the decode loop. The routing gate reports it so a run cannot claim
    /// one path and measure the other.
    pub fn moe_prefill_bucketed(&self, n_tok: usize) -> bool {
        self.cfg.n_expert > 0 && n_tok >= moe_prefill_min_tokens()
    }

    /// Per-expert slot counts of the last routed prefill tile, read back to the
    /// host. This is the routing diagnostic's bucketing table and nothing on
    /// the forward path calls it: `off[e+1] - off[e]` is how many of the
    /// tile's slots selected expert `e`.
    pub fn moe_run_lengths(&self, n_tok: usize) -> Result<Vec<u32>, String> {
        // A prefill does not sync, and the readback is a legacy memcpy that
        // need not wait on the engine's stream: synchronise before reading, or
        // the bucket can be read before `moe_bucket` has run.
        self.model.launcher().synchronize()?;
        let (_, c) = self
            .chunk
            .as_ref()
            .ok_or_else(|| "no chunk scratch: prefill first".to_string())?;
        let mc = c
            .moe
            .as_ref()
            .ok_or_else(|| "not a mixture-of-experts chunk".to_string())?;
        mc.run_lengths(self.cfg.n_expert, n_tok, self.cfg.n_expert_used)
    }
}

/// Below this many prompt tokens a mixture-of-experts chunk takes the decode
/// loop instead of the bucketed path.
///
/// The bucketed path reads each selected expert once per chunk; the token loop
/// reads 8 experts per token. At `T` tokens the chunk's union is
/// `256 * (1 - (1 - 1/256)^(8T))` experts, so the two are equal when the union
/// is `8T` — about 8 tokens — and the bucketing only pays once the union
/// saturates. 64 is where the union is 224 of 256 (87%) and the counting sort
/// is under 1% of the chunk; below it the machinery costs more than it saves.
/// `HIPML_MOE_PREFILL_MIN_TOKENS` overrides it, which is how the routing gate
/// forces the bucketed path onto a 9-token prompt.
fn moe_prefill_min_tokens() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("HIPML_MOE_PREFILL_MIN_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(64)
    })
}

/// One v2-path ffn projection: the fp16-activation GEMM when the format has a
/// converted-tile kernel, else the raw-f32 tile. The F32 case is the loader's
/// expansion of a Q3_K / IQ3_S tensor, and `xf` is the same activation `xh`
/// was converted from.
pub(super) fn gemm_v2(
    l: &Launcher,
    proj: &Proj<'_>,
    xf: &Buffer,
    xh: &Buffer,
    y: &Buffer,
    scratch: &Buffer,
    tokens: usize,
) -> Result<(), String> {
    if proj.has_half() {
        proj.gemm_half(l, xh, xf, y, scratch, tokens)
    } else {
        proj.gemm(l, xf, y, tokens)
    }
}
