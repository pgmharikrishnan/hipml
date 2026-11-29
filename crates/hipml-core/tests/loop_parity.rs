// SPDX-License-Identifier: Apache-2.0
//! The looped retrofit's CPU parity cases.
//!
//! These run on the synthetic 64-layer miniature model in `hipml_core::synth`:
//! real layer count and attention mask, tiny widths. The three gates:
//!
//! * `T = 1` is token-identical to the stock forward;
//! * an all-zero adapter fold (`gain = 0`) is also token-identical, which pins
//!   the gate layout (a transposed `entry_a` or a mis-indexed pass row would
//!   move the stream);
//! * a non-zero adapter changes the stream, which proves the plumbing carries
//!   the numbers rather than quietly bypassing them.

use hipml_core::looped::{LoopState, LoopedModel};
use hipml_core::loopfold::fold_b;
use hipml_core::loopw::{CoreLora, LoopConfig, LoopWeights};
use hipml_core::model::Model;
use hipml_core::synth;

fn tmpdir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("hipml-loop-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    dir
}

fn fixture(tag: &str, gain: f32, lc: &LoopConfig, ts: &[usize]) -> (Model, LoopWeights) {
    let dir = tmpdir(tag);
    let model_path = dir.join("tiny.gguf");
    let adapter_path = dir.join("adapter.safetensors");
    synth::write_model(&model_path).expect("model");
    synth::write_adapter(&adapter_path, lc, gain).expect("adapter");
    let model = Model::load_file(&model_path).expect("load model");
    let w = LoopWeights::load(&adapter_path, &model.cfg, lc, ts).expect("load adapter");
    (model, w)
}

fn ids(n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| (i as u32 * 7 + 3) % synth::N_VOCAB as u32)
        .collect()
}

#[test]
fn t1_is_the_stock_stream() {
    let lc = LoopConfig::with_passes(1);
    let (model, w) = fixture("t1", 0.0, &lc, &[]);
    let looped = LoopedModel::new(&model, &w);

    let mut stock = model.new_state(128);
    let mut st = LoopState::new(&model, 128, 1);
    for tok in ids(6) {
        let expect = model.forward_token(tok, &mut stock);
        let got = looped.forward_token(tok, &mut st, 1).expect("forward");
        assert_eq!(expect, got, "T=1 diverged at token {tok}");
    }
}

#[test]
fn a_zero_adapter_is_exactly_the_identity() {
    for t in [2usize, 3] {
        let mut lc = LoopConfig::with_passes(t);
        // The zero fold is the identity only with LoopCD off: LoopCD's reference
        // is m_{T-2}, which is zero-adapter-equal to m_{T-1} here, so w=0 is the
        // value under test anyway.
        lc.cd_omega = 0.0;
        let (model, w) = fixture(&format!("zero{t}"), 0.0, &lc, &[t]);
        let looped = LoopedModel::new(&model, &w);

        let mut stock = model.new_state(128);
        let mut st = LoopState::new(&model, 128, t);
        for tok in ids(5) {
            let expect = model.forward_token(tok, &mut stock);
            let got = looped.forward_token(tok, &mut st, t).expect("forward");
            assert_eq!(expect, got, "zero adapter changed the stream at T={t}");
        }
    }
}

#[test]
fn a_trained_adapter_changes_the_stream() {
    let lc = LoopConfig::with_passes(2);
    let (model, w) = fixture("nonzero", 1.0, &lc, &[2]);
    let looped = LoopedModel::new(&model, &w);

    let mut stock = model.new_state(128);
    let mut st = LoopState::new(&model, 128, 2);
    let mut moved = false;
    for tok in ids(4) {
        let expect = model.forward_token(tok, &mut stock);
        let got = looped.forward_token(tok, &mut st, 2).expect("forward");
        let diff = expect
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        moved |= diff > 1e-4;
    }
    assert!(moved, "a non-zero adapter left the stream untouched");
}

#[test]
fn the_fold_clamps_slots_and_indexes_rem_from_the_end() {
    let rank = 2;
    let n_out = 3;
    let slots = hipml_core::loopw::SLOTS;
    let mut pass_delta = vec![0.0f32; slots * rank];
    let mut rem_delta = vec![0.0f32; slots * rank];
    for s in 0..slots {
        pass_delta[s * rank] = s as f32;
        rem_delta[s * rank] = 10.0 * s as f32;
    }
    let l = CoreLora {
        site: hipml_core::hook::Site::MlpUp,
        a: vec![0.0; 4],
        b: vec![1.0f32; n_out * rank],
        n_in: 2,
        n_out,
        rank,
        pass_delta: Some(pass_delta),
        rem_delta: Some(rem_delta),
    };
    // T = 3, p = 1: pass slot 0, rem slot 1.
    let b = fold_b(
        &l,
        2.0,
        Some((
            l.pass_delta.as_ref().unwrap(),
            l.rem_delta.as_ref().unwrap(),
        )),
        0,
        1,
    );
    // gate = 1 + 0 + 10 = 11, scale 2 => 22.
    assert_eq!(b[0], 22.0);
    // p = 2: pass slot 1, rem slot 0 -> 1 + 1 + 0 = 2, scale 2 => 4.
    let b = fold_b(
        &l,
        2.0,
        Some((
            l.pass_delta.as_ref().unwrap(),
            l.rem_delta.as_ref().unwrap(),
        )),
        1,
        0,
    );
    assert_eq!(b[0], 4.0);
}
