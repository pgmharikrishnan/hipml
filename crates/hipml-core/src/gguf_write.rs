// SPDX-License-Identifier: Apache-2.0
//! A minimal GGUF v3 writer.
//!
//! Two callers: `hipml loop-import`, which turns the calibrated MTP
//! safetensors head into the `blk.64.*` sidecar the existing drafter reads, and
//! the synthetic-model fixture the looped parity cases run on. Both write F32
//! or BF16 payloads verbatim, so nothing is requantized on the way through.
//!
//! The reader is [`crate::gguf`]; this module is the inverse of its header and
//! tensor-table walk and nothing more.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::gguf::{align_up, GGUF_MAGIC};
use crate::gguf_value::{VT_ARRAY, VT_BOOL, VT_FLOAT32, VT_STRING, VT_UINT32, VT_UINT64};
use crate::quant::TensorType;

/// One metadata value, restricted to the types these files need.
pub enum WVal {
    U32(u32),
    U64(u64),
    F32(f32),
    Bool(bool),
    Str(String),
    ArrU32(Vec<u32>),
    ArrBool(Vec<bool>),
}

impl WVal {
    fn type_id(&self) -> u32 {
        match self {
            WVal::U32(_) => VT_UINT32,
            WVal::U64(_) => VT_UINT64,
            WVal::F32(_) => VT_FLOAT32,
            WVal::Bool(_) => VT_BOOL,
            WVal::Str(_) => VT_STRING,
            WVal::ArrU32(_) | WVal::ArrBool(_) => VT_ARRAY,
        }
    }

    fn write(&self, w: &mut Vec<u8>) {
        match self {
            WVal::U32(v) => w.extend_from_slice(&v.to_le_bytes()),
            WVal::U64(v) => w.extend_from_slice(&v.to_le_bytes()),
            WVal::F32(v) => w.extend_from_slice(&v.to_le_bytes()),
            WVal::Bool(v) => w.push(u8::from(*v)),
            WVal::Str(s) => write_str(w, s),
            WVal::ArrU32(vs) => {
                w.extend_from_slice(&VT_UINT32.to_le_bytes());
                w.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for v in vs {
                    w.extend_from_slice(&v.to_le_bytes());
                }
            }
            WVal::ArrBool(vs) => {
                w.extend_from_slice(&VT_BOOL.to_le_bytes());
                w.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for v in vs {
                    w.push(u8::from(*v));
                }
            }
        }
    }
}

/// One tensor to write: name, shape in human order (slowest axis first), type,
/// and the payload exactly as the reader should see it.
pub struct WTensor<'a> {
    pub name: String,
    pub shape: Vec<u64>,
    pub ty: TensorType,
    pub data: &'a [u8],
}

/// Write a GGUF v3 file with 32-byte-aligned payloads. Returns the byte length
/// of the data section.
pub fn write_gguf(
    path: impl AsRef<Path>,
    kv: &[(String, WVal)],
    tensors: &[WTensor<'_>],
) -> io::Result<u64> {
    let alignment = 32u64;
    let mut head = Vec::with_capacity(4096);
    head.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        write_str(&mut head, k);
        head.extend_from_slice(&v.type_id().to_le_bytes());
        v.write(&mut head);
    }

    // Offsets are relative to the data section; each payload is padded so the
    // next one starts aligned.
    let mut offset = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        offsets.push(offset);
        offset = align_up(offset + t.data.len() as u64, alignment);
    }
    for (t, off) in tensors.iter().zip(&offsets) {
        write_str(&mut head, &t.name);
        // GGML dims are the reverse of the human shape.
        let mut dims: Vec<u64> = t.shape.clone();
        dims.reverse();
        head.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.ty.id().to_le_bytes());
        head.extend_from_slice(&off.to_le_bytes());
    }

    let head_len = head.len() as u64;
    let pad = align_up(head_len, alignment) - head_len;
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&head)?;
    f.write_all(&vec![0u8; pad as usize])?;
    let mut at = 0u64;
    for t in tensors {
        f.write_all(t.data)?;
        at += t.data.len() as u64;
        let pad = align_up(at, alignment) - at;
        f.write_all(&vec![0u8; pad as usize])?;
        at += pad;
    }
    f.flush()?;
    Ok(at)
}

fn write_str(w: &mut Vec<u8>, s: &str) {
    w.extend_from_slice(&(s.len() as u64).to_le_bytes());
    w.extend_from_slice(s.as_bytes());
}
