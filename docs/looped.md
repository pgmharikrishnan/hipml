# Looped Qwen3.8-27B on hipml

A retrofit that adds recurrent depth to the stock Qwen3.8-27B checkpoint: the
frozen middle of the network runs several times, with small trained adapters
between passes, before the coda and the head. Nothing about the base weights
moves, so the engine still loads one Q4_K_M GGUF and streams the same 15.7 GiB.

Sources, in order of authority:

- reference forward: `jasontitus/loopedqwen`,
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py` and
  `.../layers.py` (the `gated_workspace` variant);
- adapters: `sliderforthewin/Looped-Qwen3.8-27B`, `v3.1/ckpt_200.safetensors`
  (F32, 682 tensors) and its `v3.1/ckpt_200.json`;
- drafter: the same repo, `model-mtp.safetensors` (BF16, 15 tensors);
- write-up: the Tiltas Tech "looped Qwen3.8" project page.

This page is the specification the Rust code follows. Where this page and the
reference code disagree, the reference code wins and this page is the bug.

## Geometry

64 decoder layers, hidden 5120, intermediate 17408, 24 query heads, 4 KV heads,
head dim 256, rope dims 64. Full attention sits on layers 3, 7, ... 63; the
other 48 layers are gated-delta-net. The core is layers 24-39: 4 full-attention
layers (27, 31, 35, 39) and 12 GDN layers.

```text
  layers 0..23    frozen, once          -> anchor
  layers 24..39   pass 0, no adapters   -> m0
  layers 24..39   pass p = 1..T-1       -> each with its own KV + GDN state,
                                           a workspace entry and per-layer mixers
  LoopCD          h <- rms_match(h + w*(h - ref), h)
  layers 40..63   frozen, once, LoRA on 40..51
  output_norm, lm_head
```

`T` is `--loop-passes` (default 1 = stock, valid 1..4). T=1 runs the unmodified
64-layer path and touches no adapter; that is the identity the parity case
pins. The trained checkpoint advertises `num_passes: 4, T_max: 4`; the runtime
default is 3.

## The exact forward

All four passes share the frozen base weights by reference. Only caches,
activations and the adapters below are per-pass. Each pass runs at the same
absolute token positions as pass 0, with its own cache.

```text
x = embed(tok)
for l in 0..23:            x = layer_l(x, state_l)          # stock
anchor = x
x = anchor
for l in 24..39:           x = layer_l(x, state_l)          # stock, no adapters
m0 = x
m_prev = m0
for p in 1..T:
    m_penult = m_prev
    x = workspace_entry_p(anchor, m_prev)
    for i, l in enumerate(24..39):
        x = mixer_{p,i}(x, m_prev)
        x = core_layer_{p,i}(x, state_{p,l})                # own KV/GDN state
    m_prev = x
# LoopCD-Hidden, arXiv:2610.02185
if w != 0:
    ref = m0 if loop_cd_ref == "first" else m_penult
    m_prev = rms_match(m_prev + w * (m_prev - ref), m_prev, eps=1e-6)
x = m_prev
for l in 40..63:           x = layer_l(x, state_l)          # stock + coda LoRA 40..51
logits = lm_head(output_norm(x))
```

In the reference, `layer_l(x, state)` returns `(h_out, residual_out)` and the
caller adds them: `x = h_out + residual_out`. In hipml a block already folds
both residuals into `x`, so a core layer here is the existing block body run on
`x`; that is exactly the same number.

Pass p's `workspace_entry` and `mixer` are evaluated in f32 regardless of the
model's activation dtype, then cast back.

### Workspace entry (`PreFoldedWorkspaceEntry`)

```text
ns     = norm_s(m_prev)                      # RMSNorm, eps 1e-5, weight 1-centred
na     = norm_a(anchor)
s_hat  = ns * (rms(anchor) / rms(ns))        # per token, eps 1e-6
delta  = [ns ; na] @ entry_a^T @ entry_b^T   # 10240 -> 128 -> 5120
x      = anchor + gs * (s_hat - anchor) + gm * delta
```

`gs = tanh(g_state_base + g_state_pass[p-1] + g_state_rem[T-1-p])` and
`gm = g_mix_base + g_mix_pass[p-1] + g_mix_rem[T-1-p]` (no tanh on `gm`). With
zero-initialised gates the entry is the identity on `anchor`: that is why T=1
needs nothing.

### Cross-pass mixer (`PreFoldedCrossPassMixer`)

```text
u     = norm(m_prev)                         # RMSNorm, eps 1e-5
delta = u @ mix_a^T @ mix_b^T                # 5120 -> 128 -> 5120
x     = x + dk * x + g * delta
```

`g = gamma_base + gamma_pass[p-1] + gamma_rem[T-1-p]`,
`dk = delta_kappa_base + dkappa_pass[p-1] + dkappa_rem[T-1-p]`. One mixer per
core layer per extra pass (16 x (T-1)).

### LoRA

Attached to the fused projections the reference names, at these sites and
output widths:

| block | site | out |
|---|---|---|
| attention | `q_proj` (q interleaved with its gate) | 12288 |
| attention | `k_proj`, `v_proj` | 1024 each |
| attention | `o_proj` | 5120 |
| GDN | `in_proj_qkv` | 10240 |
| GDN | `in_proj_beta`, `in_proj_alpha` | 48 each |
| GDN | `out_proj` | 5120 |
| MLP | `up_proj` (not `gate_proj`) | 17408 |
| MLP | `down_proj` | 5120 |

Each is a zero-bias rank-16 pair, `lora_a` `[16, in]` and `lora_b` `[out, 16]`,
folded once at load:

```text
gate   = 1 + pass_delta[p-1] + rem_delta[T-1-p]     # per rank, per-pass only
b_eff  = b * (gate * alpha/rank)                     # alpha 32, rank 16
x_out += (x @ a^T) @ b_eff^T                         # on the named output slice
```

Coda LoRA on layers 40..51 has no per-pass gates: `gate = 1`, same
`alpha/rank` fold.

## Adapter tensor names and shapes

`ckpt_200.safetensors`, F32, 682 tensors. `D = 5120`, `R = 128`, `r = 16`,
`P = 7` slots in the per-pass tables (clamped at the ends, so any `T <= 8` reads
a valid row).

| tensor | dtype | shape | count |
|---|---|---|---|
| `workspace_entry.norm_s.weight`, `.norm_a.weight` | F32 | `[D]` | 1 each |
| `workspace_entry.entry_a` | F32 | `[R, 2D]` | 1 |
| `workspace_entry.entry_b` | F32 | `[D, R]` | 1 |
| `workspace_entry.g_state_base`, `.g_mix_base` | F32 | `[D]` | 1 each |
| `workspace_entry.g_state_pass`, `.g_state_rem`, `.g_mix_pass`, `.g_mix_rem` | F32 | `[P, D]` | 1 each |
| `core_steps.{i}.mixer.norm.weight` | F32 | `[D]` | 16 |
| `core_steps.{i}.mixer.mix_a` | F32 | `[R, D]` | 16 |
| `core_steps.{i}.mixer.mix_b` | F32 | `[D, R]` | 16 |
| `core_steps.{i}.mixer.gamma`, `.delta_kappa` | F32 | `[D]` | 16 each |
| `core_steps.{i}.mixer.gamma_pass`, `.gamma_rem`, `.dkappa_pass`, `.dkappa_rem` | F32 | `[P, D]` | 16 each |
| `core_steps.{i}.layer.<site>.lora_a` | F32 | `[r, in]` | 6 per step |
| `core_steps.{i}.layer.<site>.lora_b` | F32 | `[out, r]` | 6 per step |
| `core_steps.{i}.layer.<site>.pass_delta`, `.rem_delta` | F32 | `[P, r]` | 6 per step |
| `coda.{j}.<site>.lora_a`, `.lora_b` | F32 | `[r, in]`, `[out, r]` | j = 0..11 |
| `coda.{j}.<site>.pass_delta`, `.rem_delta` | F32 | `[P, r]` | j = 0..11 |

`<site>` is one of `self_attn.q_proj|k_proj|v_proj|o_proj`,
`linear_attn.in_proj_qkv|in_proj_b|in_proj_a|out_proj`, `mlp.up_proj|down_proj`;
the per-layer type decides which set exists. The coda ships `pass_delta` and
`rem_delta` too but the loader does not fold them (the reference passes
`p_idx=None, rem_idx=None`, `per_pass=False`).

## Per-pass KV and SSM state

A pass is a full replay of layers 24..39 at the same positions, so it needs its
own attention KV rows and its own GDN conv window plus delta-net matrix. Base
weights, norms and the embedding are shared; nothing is copied.

| item | per pass |
|---|---|
| KV, 4 attention layers, f32 | 4 x 2 x 1024 x 4 B = 32 KiB per token |
| KV, q8 | 8.5 KiB per token |
| GDN state, 12 layers | 12 x 3.269 MB = 39.2 MB |
| adapters (folded, all T up to `--loop-passes`) | ~0.28 GiB total, context-free |

KV per pass: 8K = 0.25 GiB f32 / 0.066 GiB q8; 32K = 1.0 / 0.27; 80K = 2.44 /
0.65. The GDN figure is 122,880 B conv + 3,145,728 B state per layer
(`conv_kernel` 4, `state_size` 128, `group_count` 16, `time_step_rank` 48,
`in_size` 6144, so 10,240 conv channels and 48 x 128 x 128 state).

Delta over stock, GiB, 8K / 32K / 80K:

| | f32 KV | q8 KV |
|---|---|---|
| T=2 | 0.57 / 1.32 / 2.76 | 0.38 / 0.58 / 0.97 |
| T=3 | 0.86 / 2.36 / 5.24 | 0.49 / 0.85 / 1.62 |

Stock peak is 16.94 / 19.08 / 21.26 GiB at 0 / 32K / 100K. T=3 at q8 is under
+1.7 GiB even at 80K, so it fits beside a 16 GB router resident on the card only
if the router's own footprint is outside hipml's arena; measure before claiming.

## Loading

Two files, two routes, both once per launch.

**Adapters: read the F32 safetensors directly.** A minimal reader in
`hipml-core/src/safetensors.rs` (header JSON through the existing `json.rs`,
payload through `mmap.rs`; F32 and BF16 only). No conversion step, because the
fold has to happen at load anyway and 240 MB of F32 is not worth a second
artifact to keep in sync. The fold produces f32 effective tensors: `entry_a_t`
`[2D, R]`, `entry_b_t` `[R, D]`, `mix_a_t` `[D, R]`, `mix_b_t` `[R, D]`, and
per-site `a_t` `[in, r]` with `b_eff_t` `[r, out]`. Every `(T, p)` gate vector
is folded at load too, so the hot path has no dynamic indexing: a request picks
a `T` and reads the matching pre-folded gate. Folding each allowed `T` costs
about 40 MB of b_eff plus the gate vectors, and removing that is what makes a
per-request pass count possible without a reload.

**MTP head: convert once to a GGUF sidecar.** `hipml loop-import
--mtp model-mtp.safetensors --out loop-mtp.gguf` writes the 15 tensors under the
names the existing drafter already reads, as BF16:

| safetensors | GGUF |
|---|---|
| `mtp.fc.weight` | `blk.64.nextn.eh_proj.weight` |
| `mtp.pre_fc_norm_embedding.weight` | `blk.64.nextn.enorm.weight` |
| `mtp.pre_fc_norm_hidden.weight` | `blk.64.nextn.hnorm.weight` |
| `mtp.norm.weight` | `blk.64.nextn.shared_head_norm.weight` |
| `mtp.layers.0.input_layernorm.weight` | `blk.64.attn_norm.weight` |
| `mtp.layers.0.post_attention_layernorm.weight` | `blk.64.post_attention_norm.weight` |
| `mtp.layers.0.self_attn.{q,k,v,o}_proj.weight` | `blk.64.attn_{q,k,v,output}.weight` |
| `mtp.layers.0.self_attn.{q,k}_norm.weight` | `blk.64.attn_{q,k}_norm.weight` |
| `mtp.layers.0.mlp.{gate,up,down}_proj.weight` | `blk.64.ffn_{gate,up,down}.weight` |

The drafter is GGUF-driven on both the CPU reference and the GPU engine, so a
sidecar keeps one implementation instead of two. `Model::load_sidecar` already
widens BF16 to f32 where a kernel has no BF16 body; the head is otherwise the
same 15 tensors the stock inline `blk.64` carries.

## MTP

`--loop-mtp <file>` loads the calibrated head and uses it in place of the stock
drafter whenever the launch's `--loop-passes` is above 1; with `--loop-passes 1`
the stock head stays, because the calibrated one was trained against the looped
hidden. Nothing else changes: the drafter still proposes 1-3 tokens from
`(hidden at t, embedding of t+1)` and the target still verifies them in one
pass, so the id stream stays exactly greedy. Only acceptance moves, and the
bench reports it. The hidden fed to the drafter is the post-coda residual
stream before `output_norm`, the same convention the stock head uses.

## Flags

| flag | default | meaning |
|---|---|---|
| `--loop-passes N` | 1 | passes over layers 24..39; 1 is stock |
| `--loop-adapter <file>` | none | F32 safetensors checkpoint; required when N > 1 |
| `--loopcd <omega>` | 0.15 if N >= 3 else 0 | LoopCD-Hidden weight; 0 disables |
| `--loop-mtp <file>` | none | calibrated MTP sidecar GGUF; needs N > 1 |

`hipml generate --device` takes all four. `loop-import` is separate:

```text
hipml loop-import --mtp model-mtp.safetensors --out loop-mtp.gguf
hipml generate --device --gguf Qwen3.8-27B-Q4_K_M.gguf \
       --loop-passes 3 --loop-adapter ckpt_200.safetensors \
       --loop-mtp loop-mtp.gguf --ids 1,2,3
```

`generate` refuses `--loop-passes > 1` with `--graph` (the captured token graph
bakes one launch sequence), with `--compare-cpu` (it compares the stock
chunked prefill), and it prefills through the token loop rather than the
chunked graph, which batches layers 24..39 once.

**The server serves looped runs one request at a time.**

```text
hipml serve --gguf <Q4_K_M> --port 8093 --slots 1 --drafts 0 \
            --loop-passes 3 --loop-adapter ckpt_200.safetensors
```

`--loop-passes` above 1 requires `--slots 1` and no drafter (`--drafts 0`, no
`--mtp`/`--loop-mtp`); any other shape is refused at startup with the reason.
The pass count is the launch's, not the request's: `BatchEngine` holds packed
per-slot KV and GDN state with no room for the pass blocks, so a second
concurrent request would need state the engine does not have. A looped request
therefore decodes on the single-sequence engine (`sched/eager.rs`), prefills
through the token loop (not the chunked graph), skips the prefix cache (its
snapshots cover only the base state), never joins the batched path, and never
speculates.

## Where the code lives

| file | what |
|---|---|
| `hipml-core/src/safetensors.rs` | F32/BF16 reader |
| `hipml-core/src/hook.rs` | `Site`, `ProjHook` |
| `hipml-core/src/loopw.rs` | `LoopConfig`, folded set, `LoraView` |
| `hipml-core/src/loopload.rs` | checkpoint load and per-`T` fold |
| `hipml-core/src/looped.rs` | CPU f32 reference forward |
| `hipml-core/src/gguf_write.rs` | GGUF v3 writer |
| `hipml-core/src/synth.rs` | miniature 64-layer fixture |
| `hipml-kernels/kernels/looped.hip` | adapter delta, gates, LoopCD |
| `hipml-kernels/src/launch/device/looped_launch.rs` | launchers, parity dispatch |
| `hipml-kernels/src/attn_gpu.rs` | `AttnLayer::apply_loras_qkv/out` |
| `hipml-kernels/src/ssm.rs` | `SsmGpuLayer::apply_loras_in/out` |
| `hipml-model/src/gpu/loop_run.rs` | device fold upload, entry, mixer, LoopCD |
| `hipml-model/src/gpu/looped.rs` | `enable_loop`, `run_token_looped` |
| `hipml-cli/src/serve/sched/eager.rs` | the single-slot looped decode step |
| `hipml-cli/src/loop_gate.rs` | `loop-gate` parity command |
| `hipml-cli/src/loop_import.rs` | `loop-import` |

## Verification

`cargo test -p hipml-core --test loop_parity` runs four cases on the
miniature model: T=1 token-identical to the stock forward; a zero-gain
adapter identical at T=2 and T=3; a non-zero adapter moving the stream; and
the fold's slot/clamp arithmetic. `hipml parity` covers the seven new kernels'
device bodies against `hipml_core::ops`.

`hipml loop-gate --gguf <file> --adapter <file> --passes N` is the on-device
gate: it compares looped device logits against the looped CPU reference per
pass count, and checks stock CPU ids at T=1 for identity. It exits non-zero on
any row. Phase 1 does not run it — no GPU is touched — so the table on the
card is the claim and Phase 2 fills it.

## Phase 2 runbook (rtx, R9700)

Nothing here runs until the card says GO and the R9700 is free. The card that
owns the machine is 1918; its download queue lands both files in
`C:\models\looped-qwen3.8-27b\`:

| file | size | sha256 |
|---|---|---|
| `ckpt_200.safetensors` | 240 MB | `f2f8e31f596384ce7ce04aba43aac76d0215a3db48dd9e9393b0cf42fd1ec1f6` |
| `model-mtp.safetensors` | 810 MB | `e058c2481ca8b8fcad2b08b96022d6b6b50254acfcfd47efdb9ea2001fa5b77a` |

The GGUF the benches use is the stock `Qwen3.8-27B-Q4_K_M` already on the box.
The llama.cpp side of the table is `qwen3.8-27b-q4-mtp3`, its own port and its
own task; do not stop, unload or reconfigure it.

### 0. Ground rules

- Ports: hipml on **8093** and llama.cpp on **8092**. **8080 and 8090 are
  off-limits** (they belong to the router and a served app).
- Never touch `C:\llama.cpp\*`, `models.ini`, the llama-router task, the
  drivers, Windows Update, or mlx-serve. No reboots.
- One bench at a time: the card is 32 GB, and the llama.cpp baseline is an
  external process whose VRAM the accounting must include.
- Every number below is a row in the card's table with the command that
  produced it. A number without a command is not a result.

### 1. Build on rtx

ROCm 7.2.1, the HIP SDK the rest of the tree is built against:

```bat
set HIP_PATH=C:\Program Files\AMD\ROCm\7.2
cargo build --release --features hip -p hipml-cli
hipml devices
hipml parity
```

`hipml parity` must be green before anything is measured, including the seven
`lora_*`/`rms_ratio`/`scale`/`mixer_out`/`entry_out`/`loopcd` rows: those are
the only device evidence the adapter kernels have. If `HIP_PATH` is unset the
kernels are skipped and parity reports them as skipped — that is a failed
build, not a pass.

Then the CPU gates, which need no GPU:

```bat
cargo test -p hipml-core --test loop_parity
cargo test --workspace
```

### 2. Convert the MTP head

```bat
hipml loop-import --mtp C:\models\looped-qwen3.8-27b\model-mtp.safetensors ^
                  --out C:\models\looped-qwen3.8-27b\loop-mtp.gguf
```

It writes the 15 tensors under the `blk.64.*` names the drafter reads, re-reads
them with the engine's own reader, and prints the count. Check the sha256 of
both inputs against the table above before trusting the output.

### 3. Parity on the device

```bat
hipml loop-gate --gguf <Q4_K_M.gguf> ^
                --adapter C:\models\looped-qwen3.8-27b\ckpt_200.safetensors ^
                --passes 3 --ids 1,2,3,4 --ctx 256 ^
                --mtp C:\models\looped-qwen3.8-27b\loop-mtp.gguf
```

It prints one row per pass count: `T=1` stock-CPU vs device ids, `T=2`/`T=3`
looped CPU vs looped device logits. Exit 0 = every row inside tolerance
(`Tol::TIGHT` at T=1, `Tol::DEFAULT` above). Paste the table into the card. If
a row fails, the retrofit is not ready for benches and the run stops there.

### 4. Benches

Three engines, same prompts, `-np 1`:

| row | command |
|---|---|
| stock hipml | `hipml generate --device --gguf <Q4_K_M> --ids <ids>` |
| looped hipml, T=2 | same, `--loop-passes 2 --loop-adapter ckpt_200.safetensors` |
| looped hipml, T=3 | same, `--loop-passes 3 --loop-adapter ckpt_200.safetensors` (LoopCD 0.15) |
| llama.cpp | `llama-server` for `qwen3.8-27b-q4-mtp3` on port 8092 (already deployed) |

Also run T=1 with `--loop-adapter` loaded: it must match stock hipml token for
token, and it is the row that proves the adapter load costs nothing when the
pass count is 1.

**Decode and prefill tok/s at T=1/2/3.** `hipml generate --device --reps 3`
reports TTFT and decode tok/s per rep; keep the median and the VRAM high-water
from the same run. Prompts: 8K, 32K and 80K tokens of in-domain text, the same
ids for all three engines.

**Tokens per answer.** `serve` on 8093, `-np 1`:

```bat
hipml serve --gguf <Q4_K_M> --port 8093 --slots 1 --ctx 32768 --drafts 0 ^
            --loop-passes 3 --loop-adapter C:\models\looped-qwen3.8-27b\ckpt_200.safetensors
```

One request at a time (the looped path has no batching), `temperature 0`,
`max_tokens` capped at the fixture's limit. Count completion tokens per answer,
not per second: a looped model that answers in fewer tokens but slower is a
different trade, and the card wants both.

**Time to answer on LiveCodeBench and MMLU-Pro subsets.** The same serve
process, one request per fixture item, wall time from POST to the last streamed
token, reported as p50/p95 over the subset. Problems that stop at
`max_tokens` are counted as such and listed, not dropped.

**VRAM at 8K/32K/80K.** `hipml devices` before and after a run, plus the
engine's own peak from `generate`'s report. Report the delta against stock for
each T; the design note's table predicts 0.38 / 0.58 / 0.97 GiB at q8 for T=2
and 0.49 / 0.85 / 1.62 GiB for T=3, plus ~0.28 GiB of folded adapters. A
measured figure outside that band by more than 15% is a finding, and the note
gets the measured number in the same PR.

### 5. What "done" looks like

- `hipml parity` green, `loop-gate` green, the T=1 adapter-loaded row
  token-identical to stock.
- The six bench tables filled with medians, prompts and the commands.
- VRAM deltas next to the predicted ones, with any gap explained.
- The R9700 handed back the way it was found: no hipml process left holding
  VRAM, ports 8092/8093 closed, the llama.cpp baseline untouched.
