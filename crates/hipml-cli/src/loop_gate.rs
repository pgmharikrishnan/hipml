// SPDX-License-Identifier: Apache-2.0
//! `hipml loop-gate`: the looped retrofit's two parity claims, on a real file.
//!
//! ```text
//! hipml loop-gate --gguf Qwen3.8-27B-Q4_K_M.gguf \
//!                 --adapter v3.1/ckpt_200.safetensors \
//!                 --passes 3 [--ids 1,2,3] [--ctx 256]
//! ```
//!
//! For every pass count `1..=passes` it runs the same prompt through the CPU
//! reference (`hipml_core::looped`) and the device engine
//! (`GpuEngine::enable_loop`) and compares the logits:
//!
//! * `T = 1` also runs the stock CPU forward, so the identity the retrofit
//!   claims (T=1 is the shipped model, token for token) is checked here;
//! * `T >= 2` compares looped device against looped CPU within
//!   [`Tol::DEFAULT`], the tolerance the rest of the engine's parity suite uses.
//!
//! Exit status is 0 only when every row passes, so a CI gate can run it on a box
//! with the model and the adapter.

use hipml_core::gen::argmax_f32;
use hipml_core::looped::{LoopState, LoopedModel};
use hipml_core::loopw::{LoopConfig, LoopWeights};
use hipml_core::model::Model as CpuModel;
use hipml_core::parity::{compare, Tol};
use hipml_model::gpu::KvMode;
use hipml_model::gpu::{GpuEngine, GpuState};
use hipml_model::Model;

struct Args {
    gguf: String,
    adapter: String,
    passes: usize,
    ids: Vec<u32>,
    ctx: usize,
    /// `--mtp`: the imported calibrated head, loaded so the same weights the
    /// serve path would use are proven to parse and size correctly.
    mtp: Option<String>,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        gguf: String::new(),
        adapter: String::new(),
        passes: 2,
        ids: vec![1, 2, 3, 4],
        ctx: 256,
        mtp: None,
    };
    let mut i = 0;
    while i < args.len() {
        let need = |i: usize| -> Result<&str, String> {
            args.get(i + 1)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("{} needs a value", args[i]))
        };
        match args[i].as_str() {
            "--gguf" => {
                a.gguf = need(i)?.to_string();
                i += 2;
            }
            "--adapter" => {
                a.adapter = need(i)?.to_string();
                i += 2;
            }
            "--passes" => {
                a.passes = need(i)?.parse().map_err(|e| format!("bad --passes: {e}"))?;
                i += 2;
            }
            "--ids" => {
                a.ids = need(i)?
                    .split(',')
                    .map(|s| s.parse::<u32>().map_err(|e| format!("bad id: {e}")))
                    .collect::<Result<Vec<_>, _>>()?;
                i += 2;
            }
            "--mtp" => {
                a.mtp = Some(need(i)?.to_string());
                i += 2;
            }
            "--ctx" => {
                a.ctx = need(i)?.parse().map_err(|e| format!("bad --ctx: {e}"))?;
                i += 2;
            }
            "--help" | "-h" => return Err("help".to_string()),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if a.gguf.is_empty() || a.adapter.is_empty() {
        return Err("--gguf and --adapter are both required".to_string());
    }
    Ok(a)
}

pub fn run(args: &[String]) -> i32 {
    let a = match parse(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("loop-gate: {e}");
            println!(
                "usage: hipml loop-gate --gguf <file> --adapter <safetensors> \
                 [--passes N] [--ids 1,2,3] [--ctx 256]"
            );
            return 2;
        }
    };
    match gate(&a) {
        Ok(ok) => {
            if ok {
                0
            } else {
                1
            }
        }
        Err(e) => {
            eprintln!("loop-gate: {e}");
            1
        }
    }
}

fn gate(a: &Args) -> Result<bool, String> {
    let cpu = CpuModel::load_file(&a.gguf).map_err(|e| format!("cpu load: {e}"))?;
    let cfg = LoopConfig::with_passes(a.passes);
    cfg.check(&cpu.cfg)?;
    let max = a.passes.max(2);
    let ts: Vec<usize> = (2..=max).collect();
    let weights = LoopWeights::load(&a.adapter, &cpu.cfg, &cfg, &ts)?;
    let looped = LoopedModel::new(&cpu, &weights);

    // The device engine loads the same file through the resident-weight path.
    let (mut model, _report) = Model::load(&a.gguf).map_err(|e| format!("gpu load: {e}"))?;
    if let Some(path) = &a.mtp {
        let bytes = model
            .load_sidecar(path)
            .map_err(|e| format!("--mtp {path}: {e}"))?;
        println!("mtp: {path} ({:.1} MiB resident)", bytes as f64 / 1048576.0);
    }
    let mut gpu = GpuEngine::new(&model, a.ctx, KvMode::F32).map_err(|e| format!("gpu: {e}"))?;
    gpu.enable_loop(&weights, max)?;

    // The CPU reference, once per pass count, on a fresh state each time.
    let mut reference = Vec::with_capacity(a.passes);
    for t in 1..=a.passes {
        let mut st = LoopState::new(&cpu, a.ctx, t.max(2));
        let mut logits = Vec::new();
        let mut ids = Vec::new();
        for &id in &a.ids {
            logits = looped.forward_token(id, &mut st, t)?;
            ids.push(argmax_f32(&logits) as u32);
        }
        reference.push((t, logits, ids));
    }

    println!(
        "{:<6} {:<8} {:>10} {:>10}  {}",
        "T", "path", "max_abs", "max_rel", "result"
    );
    let mut all_ok = true;
    for (t, want, want_ids) in &reference {
        gpu.set_loop_passes((*t).max(1))?;
        let mut st = GpuState { pos: 0 };
        let mut got_logits = Vec::new();
        let mut got_ids = Vec::new();
        for &id in &a.ids {
            got_logits = gpu
                .forward_token(id, &mut st)
                .map_err(|e| format!("gpu: {e}"))?;
            got_ids.push(argmax_f32(&got_logits) as u32);
        }
        // The device runs Q4_K where the host reference runs f32, so the bar
        // is the shipped engine's own CPU-vs-device spread
        // (`generate --compare-cpu`: max |d| ~5e-3 on this file), not the
        // elementwise TIGHT tolerance. The ids are the hard claim and are
        // reported next to it.
        let row = compare(want, &got_logits, Tol::DEFAULT);
        let (stats, close) = match &row {
            Ok(s) => (s, true),
            Err(s) => (s, false),
        };
        let same_ids = want_ids == &got_ids;
        all_ok &= close && same_ids;
        println!(
            "{:<6} {:<8} {:>10.3e} {:>10.3e}  {}{}",
            t,
            if *t == 1 { "stock" } else { "looped" },
            stats.max_abs,
            stats.max_rel,
            if close { "logits ok" } else { "logits FAIL" },
            if same_ids { ", ids ok" } else { ", ids FAIL" }
        );
    }
    // T=1 must be the shipped path, not merely close to a looped reference:
    // same greedy ids as the stock host forward, step by step.
    if let Some((_, _, want_ids)) = reference.iter().find(|(t, _, _)| *t == 1) {
        let mut stock = cpu.new_state(a.ctx);
        let mut got_ids = Vec::new();
        for &id in &a.ids {
            got_ids.push(argmax_f32(&cpu.forward_token(id, &mut stock)) as u32);
        }
        let ok = got_ids == *want_ids;
        all_ok &= ok;
        println!(
            "{:<6} {:<8} {:>10} {:>10}  {}{}",
            "1",
            "cpu ids",
            "-",
            "-",
            if ok { "ok" } else { "FAIL" },
            format!(" ({got_ids:?})")
        );
    }
    Ok(all_ok)
}
