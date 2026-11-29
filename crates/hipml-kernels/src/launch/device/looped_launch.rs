// SPDX-License-Identifier: Apache-2.0
//! Device side of the looped retrofit: the rank-16 adapter delta and the two
//! FP32 gates in `kernels/looped.hip`, plus the parity cases for them.
//!
//! The matrices arrive in the checkpoint's own orientation — `a` as
//! `[rank][n_in]`, `b` as `[n_out][rank]` — so the kernels never index a
//! column and the upload does the transposing.

use super::*;

impl Launcher {
    /// `y += (x @ a^T) @ b^T`, rank <= 64, with `t` a `rank`-long scratch row.
    /// The weights are raw payloads: they are folded f32 matrices uploaded once,
    /// not activation buffers.
    pub fn lora_add(
        &self,
        x: &Buffer,
        a: &ByteBuffer,
        b: &ByteBuffer,
        t: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        rank: usize,
    ) -> Result<(), String> {
        let down = self.module.kernel("lora_down_f32")?;
        let mut p_x = x.as_ptr();
        let mut p_a = a.as_ptr();
        let mut p_t = t.as_ptr();
        let mut v_in = n_in as i32;
        let mut v_rank = rank as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_a as *mut _ as *mut c_void,
            &mut p_t as *mut _ as *mut c_void,
            &mut v_in as *mut _ as *mut c_void,
            &mut v_rank as *mut _ as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        down.launch(cfg, &self.stream, &mut params)?;
        self.lora_up(t, b, y, n_out, rank)
    }

    fn lora_up(
        &self,
        t: &Buffer,
        b: &ByteBuffer,
        y: &Buffer,
        n_out: usize,
        rank: usize,
    ) -> Result<(), String> {
        let up = self.module.kernel("lora_up_add_f32")?;
        let mut p_t = t.as_ptr();
        let mut p_b = b.as_ptr();
        let mut p_y = y.as_ptr();
        let mut v_out = n_out as i32;
        let mut v_rank = rank as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_t as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut v_out as *mut _ as *mut c_void,
            &mut v_rank as *mut _ as *mut c_void,
        ];
        let grid = n_out.div_ceil(256) as u32;
        let cfg = LaunchConfig {
            grid: (grid.max(1), 1, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        up.launch(cfg, &self.stream, &mut params)
    }

    /// `out[0] = sqrt((mean(src^2)+eps) / (mean(ref^2)+eps))`.
    pub fn rms_ratio(
        &self,
        src: &Buffer,
        reference: &Buffer,
        out: &Buffer,
        n: usize,
        eps: f32,
    ) -> Result<(), String> {
        let k = self.module.kernel("rms_ratio_f32")?;
        let mut p_s = src.as_ptr();
        let mut p_r = reference.as_ptr();
        let mut p_o = out.as_ptr();
        let mut v_n = n as i32;
        let mut v_eps = eps;
        let mut params: [*mut c_void; 5] = [
            &mut p_s as *mut _ as *mut c_void,
            &mut p_r as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut v_n as *mut _ as *mut c_void,
            &mut v_eps as *mut _ as *mut c_void,
        ];
        k.launch(LaunchConfig::linear(n, 256), &self.stream, &mut params)
    }

    /// `y = x * s[0]`.
    pub fn scale(&self, x: &Buffer, s: &Buffer, y: &Buffer, n: usize) -> Result<(), String> {
        let k = self.module.kernel("scale_f32")?;
        let mut p_x = x.as_ptr();
        let mut p_s = s.as_ptr();
        let mut p_y = y.as_ptr();
        let mut v_n = n as i32;
        let mut params: [*mut c_void; 4] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_s as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut v_n as *mut _ as *mut c_void,
        ];
        k.launch(LaunchConfig::linear(n, 256), &self.stream, &mut params)
    }

    /// `y = x + dk * x + g * delta`.
    pub fn mixer_out(
        &self,
        x: &Buffer,
        dk: &Buffer,
        g: &Buffer,
        delta: &Buffer,
        y: &Buffer,
        n: usize,
    ) -> Result<(), String> {
        let k = self.module.kernel("mixer_out_f32")?;
        let mut p_x = x.as_ptr();
        let mut p_dk = dk.as_ptr();
        let mut p_g = g.as_ptr();
        let mut p_d = delta.as_ptr();
        let mut p_y = y.as_ptr();
        let mut v_n = n as i32;
        let mut params: [*mut c_void; 6] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_dk as *mut _ as *mut c_void,
            &mut p_g as *mut _ as *mut c_void,
            &mut p_d as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut v_n as *mut _ as *mut c_void,
        ];
        k.launch(LaunchConfig::linear(n, 256), &self.stream, &mut params)
    }

    /// `y = anchor + gs * (s_hat - anchor) + gm * delta`.
    #[allow(clippy::too_many_arguments)]
    pub fn entry_out(
        &self,
        anchor: &Buffer,
        s_hat: &Buffer,
        gs: &Buffer,
        gm: &Buffer,
        delta: &Buffer,
        y: &Buffer,
        n: usize,
    ) -> Result<(), String> {
        let k = self.module.kernel("entry_out_f32")?;
        let mut p_a = anchor.as_ptr();
        let mut p_s = s_hat.as_ptr();
        let mut p_gs = gs.as_ptr();
        let mut p_gm = gm.as_ptr();
        let mut p_d = delta.as_ptr();
        let mut p_y = y.as_ptr();
        let mut v_n = n as i32;
        let mut params: [*mut c_void; 7] = [
            &mut p_a as *mut _ as *mut c_void,
            &mut p_s as *mut _ as *mut c_void,
            &mut p_gs as *mut _ as *mut c_void,
            &mut p_gm as *mut _ as *mut c_void,
            &mut p_d as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut v_n as *mut _ as *mut c_void,
        ];
        k.launch(LaunchConfig::linear(n, 256), &self.stream, &mut params)
    }

    /// `y = x + w * (x - ref)`.
    pub fn loopcd(
        &self,
        x: &Buffer,
        rf: &Buffer,
        w: &Buffer,
        y: &Buffer,
        n: usize,
    ) -> Result<(), String> {
        let k = self.module.kernel("loopcd_f32")?;
        let mut p_x = x.as_ptr();
        let mut p_r = rf.as_ptr();
        let mut p_w = w.as_ptr();
        let mut p_y = y.as_ptr();
        let mut v_n = n as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_r as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut v_n as *mut _ as *mut c_void,
        ];
        k.launch(LaunchConfig::linear(n, 256), &self.stream, &mut params)
    }

    /// Parity cases for the seven looped kernels.
    pub(crate) fn looped_case(
        &self,
        case: &OpCase,
        inputs: &[Tensor],
        reps: usize,
    ) -> Result<Vec<f32>, String> {
        let host = |i: usize| Buffer::from_host(inputs[i].data());
        // Raw f32 bytes: the adapter weights are uploaded once, not per token.
        let bytes = |d: &[f32]| -> ByteBuffer {
            let raw: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
            ByteBuffer::from_host(&raw).expect("upload")
        };
        match case.name {
            "lora_down_f32" => {
                let (n_in, rank) = (case.scalar("n") as usize, case.scalar("rank") as usize);
                let x = host(0)?;
                let a = bytes(inputs[1].data());
                let t = Buffer::alloc(rank)?;
                for _ in 0..reps {
                    self.lora_down_only(&x, &a, &t, n_in, rank)?;
                }
                self.stream.synchronize()?;
                t.to_host()
            }
            "lora_up_add_f32" => {
                let (rank, n_out) = (case.scalar("rank") as usize, case.scalar("m") as usize);
                let t = host(0)?;
                let b = bytes(inputs[1].data());
                let y = host(2)?;
                for _ in 0..reps {
                    self.lora_up(&t, &b, &y, n_out, rank)?;
                }
                self.stream.synchronize()?;
                y.to_host()
            }
            "rms_ratio_f32" => {
                let n = case.scalar("n") as usize;
                let eps = case.scalar("eps");
                let src = host(0)?;
                let rf = host(1)?;
                let out = Buffer::alloc(1)?;
                for _ in 0..reps {
                    self.rms_ratio(&src, &rf, &out, n, eps)?;
                }
                self.stream.synchronize()?;
                out.to_host()
            }
            "scale_f32" => {
                let n = case.scalar("n") as usize;
                let x = host(0)?;
                let s = host(1)?;
                let y = Buffer::alloc(n)?;
                for _ in 0..reps {
                    self.scale(&x, &s, &y, n)?;
                }
                self.stream.synchronize()?;
                y.to_host()
            }
            "mixer_out_f32" => {
                let n = case.scalar("n") as usize;
                let (x, dk, g, d) = (host(0)?, host(1)?, host(2)?, host(3)?);
                let y = Buffer::alloc(n)?;
                for _ in 0..reps {
                    self.mixer_out(&x, &dk, &g, &d, &y, n)?;
                }
                self.stream.synchronize()?;
                y.to_host()
            }
            "loopcd_f32" => {
                let n = case.scalar("n") as usize;
                let (x, rf, w) = (host(0)?, host(1)?, host(2)?);
                let y = Buffer::alloc(n)?;
                for _ in 0..reps {
                    self.loopcd(&x, &rf, &w, &y, n)?;
                }
                self.stream.synchronize()?;
                y.to_host()
            }
            "entry_out_f32" => {
                let n = case.scalar("n") as usize;
                let (a, sh, gs, gm, d) = (host(0)?, host(1)?, host(2)?, host(3)?, host(4)?);
                let y = Buffer::alloc(n)?;
                for _ in 0..reps {
                    self.entry_out(&a, &sh, &gs, &gm, &d, &y, n)?;
                }
                self.stream.synchronize()?;
                y.to_host()
            }
            other => Err(format!("{other} is not a looped case")),
        }
    }

    fn lora_down_only(
        &self,
        x: &Buffer,
        a: &ByteBuffer,
        t: &Buffer,
        n_in: usize,
        rank: usize,
    ) -> Result<(), String> {
        let down = self.module.kernel("lora_down_f32")?;
        let mut p_x = x.as_ptr();
        let mut p_a = a.as_ptr();
        let mut p_t = t.as_ptr();
        let mut v_in = n_in as i32;
        let mut v_rank = rank as i32;
        let mut params: [*mut c_void; 5] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_a as *mut _ as *mut c_void,
            &mut p_t as *mut _ as *mut c_void,
            &mut v_in as *mut _ as *mut c_void,
            &mut v_rank as *mut _ as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        down.launch(cfg, &self.stream, &mut params)
    }
}
