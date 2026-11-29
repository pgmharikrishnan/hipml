// SPDX-License-Identifier: Apache-2.0
//! A read-only safetensors reader for the looped adapter checkpoint and the
//! calibrated MTP head.
//!
//! The format is an 8-byte little-endian header length, a JSON object naming
//! each tensor's dtype, shape and byte range, then one padded data blob. The
//! JSON goes through [`crate::json`] and the blob through [`crate::mmap`], so
//! this is a parser rather than a dependency.
//!
//! Only the two dtypes the looped files use are decoded: F32 and BF16. A
//! tensor this reader cannot decode is reported by name, never silently wrong.

use std::io;
use std::path::Path;
use std::sync::Arc;

use crate::json::{self, Value};
use crate::mmap::Map;

/// One tensor's location in the data blob.
#[derive(Clone, Debug)]
pub struct Entry {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// Byte range inside the data blob.
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    Bf16,
    Other,
}

impl Dtype {
    fn parse(s: &str) -> Dtype {
        match s {
            "F32" => Dtype::F32,
            "BF16" => Dtype::Bf16,
            _ => Dtype::Other,
        }
    }

    /// Bytes per element.
    pub fn width(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::Bf16 => 2,
            Dtype::Other => 0,
        }
    }
}

/// A mapped safetensors file and its tensor table.
pub struct SafeTensors {
    map: Arc<Map>,
    entries: Vec<(String, Entry)>,
    data_start: usize,
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> io::Result<SafeTensors> {
        let map = Arc::new(Map::open(path)?);
        let bytes = map.slice(0, map.len());
        if bytes.len() < 8 {
            return Err(bad("header shorter than 8 bytes"));
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
        let end = 8usize
            .checked_add(n)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| bad("header length runs past the file"))?;
        let text =
            std::str::from_utf8(&bytes[8..end]).map_err(|_| bad("header is not valid UTF-8"))?;
        let v = json::parse(text).map_err(|e| bad(&format!("header JSON: {e}")))?;
        let Value::Obj(fields) = v else {
            return Err(bad("header is not a JSON object"));
        };
        let data_start = end;
        let blob = bytes.len() - data_start;
        let mut entries = Vec::new();
        for (name, t) in fields {
            if name == "__metadata__" {
                continue;
            }
            let dtype = Dtype::parse(
                t.get("dtype")
                    .and_then(Value::as_str)
                    .ok_or_else(|| bad(&format!("tensor {name}: no dtype")))?,
            );
            let shape = t
                .get("shape")
                .and_then(Value::as_arr)
                .ok_or_else(|| bad(&format!("tensor {name}: no shape")))?
                .iter()
                .map(|d| d.as_u64())
                .collect::<Option<Vec<u64>>>()
                .ok_or_else(|| bad(&format!("tensor {name}: non-integer shape")))?;
            let offs = t
                .get("data_offsets")
                .and_then(Value::as_arr)
                .ok_or_else(|| bad(&format!("tensor {name}: no data_offsets")))?;
            if offs.len() != 2 {
                return Err(bad(&format!("tensor {name}: data_offsets is not a pair")));
            }
            let start = offs[0]
                .as_u64()
                .filter(|v| *v <= blob as u64)
                .ok_or_else(|| bad(&format!("tensor {name}: bad start offset")))?
                as usize;
            let stop = offs[1]
                .as_u64()
                .filter(|v| *v <= blob as u64)
                .ok_or_else(|| bad(&format!("tensor {name}: bad end offset")))?
                as usize;
            if stop < start {
                return Err(bad(&format!("tensor {name}: end before start")));
            }
            entries.push((
                name,
                Entry {
                    dtype,
                    shape,
                    start,
                    end: stop,
                },
            ));
        }
        Ok(SafeTensors {
            map,
            entries,
            data_start,
        })
    }

    pub fn entry(&self, name: &str) -> io::Result<&Entry> {
        self.entries
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, e)| e)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor {name}")))
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.iter().any(|(n, _)| n == name)
    }

    /// Number of values in a tensor.
    pub fn n_elements(&self, name: &str) -> io::Result<usize> {
        let e = self.entry(name)?;
        e.shape
            .iter()
            .try_fold(1usize, |a, d| a.checked_mul(*d as usize))
            .ok_or_else(|| bad(&format!("tensor {name}: element count overflow")))
    }

    /// Raw payload bytes, exactly as stored.
    pub fn raw(&self, name: &str) -> io::Result<&[u8]> {
        let e = self.entry(name)?;
        Ok(&self.map.slice(self.data_start + e.start, e.end - e.start))
    }

    /// Decode a tensor to f32. F32 is little-endian; BF16 is the high 16 bits
    /// of an f32, widened exactly.
    pub fn f32_vec(&self, name: &str) -> io::Result<Vec<f32>> {
        let e = self.entry(name)?;
        let raw = self.raw(name)?;
        let n = self.n_elements(name)?;
        match e.dtype {
            Dtype::F32 => {
                if raw.len() != n * 4 {
                    return Err(bad(&format!(
                        "tensor {name}: payload is not 4 bytes/element"
                    )));
                }
                Ok(raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            Dtype::Bf16 => {
                if raw.len() != n * 2 {
                    return Err(bad(&format!(
                        "tensor {name}: payload is not 2 bytes/element"
                    )));
                }
                Ok(raw
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect())
            }
            Dtype::Other => Err(bad(&format!(
                "tensor {name}: dtype {:?} is not decodable",
                e.dtype
            ))),
        }
    }
}

/// BF16 is the top half of an f32 with the low 16 mantissa bits zero.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A one-tensor F32 file: a 2x2 matrix [1, 2; 3, 4] written row-major.
    fn tiny() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("hipml-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("t.safetensors");
        let header = r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let mut f = std::fs::File::create(&path).expect("create");
        f.write_all(&(header.len() as u64).to_le_bytes())
            .expect("len");
        f.write_all(header.as_bytes()).expect("header");
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            f.write_all(&v.to_le_bytes()).expect("data");
        }
        path
    }

    #[test]
    fn reads_a_tensor_and_its_shape() {
        let st = SafeTensors::open(tiny()).expect("open");
        assert_eq!(st.entry("w").expect("w").shape, vec![2, 2]);
        assert_eq!(st.f32_vec("w").expect("values"), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(!st.has("missing"));
    }

    #[test]
    fn bf16_is_the_top_half_of_an_f32() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
    }
}
