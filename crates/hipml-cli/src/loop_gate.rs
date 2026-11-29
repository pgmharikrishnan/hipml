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
        for &id in &a.ids {
            logits = looped.forward_token(id, &mut st, t)?;
        }
        reference.push((t, logits));
    }

    println!(
        "{:<6} {:<8} {:>10} {:>10}  {}",
        "T", "path", "max_abs", "max_rel", "result"
    );
    let mut all_ok = true;
    for (t, want) in &reference {
        if *t > 1 {
            gpu.set_loop_passes(*t)?;
        } else {
            gpu.set_loop_passes(1)?;
        }
        let mut st = GpuState { pos: 0 };
        let mut got = Vec::new();
        for (i, &id) in a.ids.iter().enumerate() {
            if i + 1 == a.ids.len() {
                got = gpu
                    .forward_token(id, &mut st)
                    .map_err(|e| format!("gpu: {e}"))?;
            } else {
                gpu.forward_token_id(id, &mut st)
                    .map_err(|e| format!("gpu: {e}"))?;
            }
        }
        let tol = if *t == 1 { Tol::TIGHT } else { Tol::DEFAULT };
        let row = compare(want, &got, tol);
        let (stats, ok) = match &row {
            Ok(s) => (s, true),
            Err(s) => (s, false),
        };
        all_ok &= ok;
        println!(
            "{:<6} {:<8} {:>10.3e} {:>10.3e}  {}",
            t,
            if *t == 1 { "stock" } else { "looped" },
            stats.max_abs,
            stats.max_rel,
            if ok { "ok" } else { "FAIL" }
        );
    }
    // T=1 must be the shipped path, not merely close to a looped reference.
    if let Some((_, want)) = reference.iter().find(|(t, _)| *t == 1) {
        let mut stock = cpu.new_state(a.ctx);
        let mut got = Vec::new();
        for &id in &a.ids {
            got = cpu.forward_token(id, &mut stock);
        }
        let ok = want.iter().zip(&got).all(|(a, b)| a == b);
        all_ok &= ok;
        println!(
            "{:<6} {:<8} {:>10} {:>10}  {}",
            "1",
            "cpu id",
            "-",
            "-",
            if ok { "ok" } else { "FAIL" }
        );
    }
    Ok(all_ok)
}
