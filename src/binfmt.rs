//! HLGBIN1 binary weight format (TTS acoustic model + HiFi-GAN vocoder).
//!
//! Layout: `"HLGBIN1\n"` | u32 header_len LE | header JSON | payload.
//! Header: `{"meta": {...}, "tensors": [{"name","shape","dtype","offset","count"}],
//!           "scales": {name: [f32 per first-dim row]}}`.
//! Tensor payloads are little-endian `f32` or symmetric per-row `i8`
//! (dequantized to f32 at load; compute stays fp32 for now).

use std::collections::HashMap;

use crate::model::WeightMap;

pub const MAGIC: &[u8] = b"HLGBIN1\n";

/// Quantized tensor kept in native storage (no load-time dequantization).
#[derive(Clone, Debug)]
pub enum QuantTensor {
    F32(Vec<f32>),
    /// Symmetric per-first-dim-row int8: value = q * scale[row].
    I8 { q: Vec<i8>, scale: Vec<f32> },
}

impl QuantTensor {
    pub fn dequantize(&self, count: usize, shape: &[usize]) -> Vec<f32> {
        match self {
            QuantTensor::F32(v) => v.clone(),
            QuantTensor::I8 { q, scale } => {
                let row_len = if shape.is_empty() || shape[0] == 0 {
                    count
                } else {
                    count / shape[0]
                }
                .max(1);
                q.iter()
                    .enumerate()
                    .map(|(i, &v)| (v as f32) * scale[(i / row_len).min(scale.len() - 1)])
                    .collect()
            }
        }
    }
}

/// Load HLGBIN keeping i8 tensors quantized (native int8 compute path).
pub fn load_binary_quantized(
    path: &str,
) -> Result<(std::collections::HashMap<String, (Vec<usize>, QuantTensor)>, serde_json::Value), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    load_binary_quantized_bytes(&bytes)
}

pub fn load_binary_quantized_bytes(
    bytes: &[u8],
) -> Result<(std::collections::HashMap<String, (Vec<usize>, QuantTensor)>, serde_json::Value), String> {
    if bytes.len() < MAGIC.len() + 4 || &bytes[..MAGIC.len()] != MAGIC {
        return Err("not an HLGBIN1 file".into());
    }
    let hlen = u32::from_le_bytes(bytes[MAGIC.len()..MAGIC.len() + 4].try_into().unwrap()) as usize;
    let hstart = MAGIC.len() + 4;
    let header: serde_json::Value =
        serde_json::from_slice(&bytes[hstart..hstart + hlen]).map_err(|e| format!("header: {e}"))?;
    let payload = &bytes[hstart + hlen..];
    let tensors = header
        .get("tensors")
        .and_then(|t| t.as_array())
        .ok_or("header missing tensors")?;
    let scales = header.get("scales").and_then(|s| s.as_object());
    let mut map = std::collections::HashMap::new();
    for t in tensors {
        let name = t["name"].as_str().ok_or("tensor missing name")?;
        let shape: Vec<usize> = t["shape"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_default();
        let dtype = t["dtype"].as_str().unwrap_or("f32");
        let offset = t["offset"].as_u64().unwrap_or(0) as usize;
        let count = t["count"].as_u64().unwrap_or(0) as usize;
        let qt = match dtype {
            "f32" => QuantTensor::F32(
                payload[offset..offset + count * 4]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            "i8" => {
                let sc = scales
                    .and_then(|s| s.get(name))
                    .and_then(|s| s.as_array())
                    .ok_or_else(|| format!("{name}: missing i8 scales"))?;
                let scale: Vec<f32> = sc
                    .iter()
                    .filter_map(|v| v.as_f64().map(|f| f as f32))
                    .collect();
                QuantTensor::I8 {
                    q: payload[offset..offset + count].iter().map(|&b| b as i8).collect(),
                    scale,
                }
            }
            other => return Err(format!("{name}: unknown dtype {other}")),
        };
        map.insert(name.to_string(), (shape, qt));
    }
    let meta = header.get("meta").cloned().unwrap_or(serde_json::Value::Null);
    Ok((map, meta))
}

/// Write HLGBIN1: header JSON + payload (f32 tensors as-is; i8 tensors
/// quantized per first-dim row with scales stored in the header).
pub fn write_binary(
    path: &str,
    tensors: &[(String, Vec<usize>, QuantTensor)],
    meta: &serde_json::Value,
) -> Result<usize, String> {
    let mut payload: Vec<u8> = Vec::new();
    let mut header_tensors = Vec::new();
    let mut scales_obj = serde_json::Map::new();
    for (name, shape, qt) in tensors {
        let count: usize = shape.iter().product::<usize>().max(1);
        let offset = payload.len();
        match qt {
            QuantTensor::F32(v) => {
                for x in v {
                    payload.extend_from_slice(&x.to_le_bytes());
                }
                header_tensors.push(serde_json::json!({
                    "name": name, "shape": shape, "dtype": "f32",
                    "offset": offset, "count": count}));
            }
            QuantTensor::I8 { q, scale } => {
                payload.extend(q.iter().map(|v| *v as u8));
                scales_obj.insert(name.clone(), serde_json::json!(scale));
                header_tensors.push(serde_json::json!({
                    "name": name, "shape": shape, "dtype": "i8",
                    "offset": offset, "count": count}));
            }
        }
    }
    let header = serde_json::json!({
        "meta": meta, "tensors": header_tensors, "scales": scales_obj});
    let hb = serde_json::to_string(&header).map_err(|e| format!("header: {e}"))?;
    let mut blob = Vec::with_capacity(MAGIC.len() + 4 + hb.len() + payload.len());
    blob.extend_from_slice(MAGIC);
    blob.extend_from_slice(&(hb.len() as u32).to_le_bytes());
    blob.extend_from_slice(hb.as_bytes());
    blob.extend_from_slice(&payload);
    std::fs::write(path, &blob).map_err(|e| format!("write {path}: {e}"))?;
    Ok(blob.len())
}

pub fn load_binary_file(path: &str) -> Result<(WeightMap, serde_json::Value), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    load_binary(&bytes)
}

pub fn load_binary(bytes: &[u8]) -> Result<(WeightMap, serde_json::Value), String> {
    if bytes.len() < MAGIC.len() + 4 || &bytes[..MAGIC.len()] != MAGIC {
        return Err("not an HLGBIN1 file".into());
    }
    let hlen = u32::from_le_bytes(
        bytes[MAGIC.len()..MAGIC.len() + 4].try_into().unwrap(),
    ) as usize;
    let hstart = MAGIC.len() + 4;
    let header: serde_json::Value =
        serde_json::from_slice(&bytes[hstart..hstart + hlen]).map_err(|e| format!("header: {e}"))?;
    let payload = &bytes[hstart + hlen..];
    let tensors = header
        .get("tensors")
        .and_then(|t| t.as_array())
        .ok_or("header missing tensors")?;
    let scales = header.get("scales").and_then(|s| s.as_object());
    let mut map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    for t in tensors {
        let name = t["name"].as_str().ok_or("tensor missing name")?;
        let shape: Vec<usize> = t["shape"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_default();
        let dtype = t["dtype"].as_str().unwrap_or("f32");
        let offset = t["offset"].as_u64().unwrap_or(0) as usize;
        let count = t["count"].as_u64().unwrap_or(0) as usize;
        let data: Vec<f32> = match dtype {
            "f32" => payload[offset..offset + count * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            "i8" => {
                let sc = scales
                    .and_then(|s| s.get(name))
                    .and_then(|s| s.as_array())
                    .ok_or_else(|| format!("{name}: missing i8 scales"))?;
                let scale: Vec<f32> = sc
                    .iter()
                    .filter_map(|v| v.as_f64().map(|f| f as f32))
                    .collect();
                let row_len = if shape.is_empty() || shape[0] == 0 {
                    count
                } else {
                    count / shape[0]
                }
                .max(1);
                payload[offset..offset + count]
                    .iter()
                    .enumerate()
                    .map(|(i, &q)| (q as i8) as f32 * scale[(i / row_len).min(scale.len() - 1)])
                    .collect()
            }
            other => return Err(format!("{name}: unknown dtype {other}")),
        };
        map.insert(name.to_string(), (shape, data));
    }
    let meta = header.get("meta").cloned().unwrap_or(serde_json::Value::Null);
    Ok((WeightMap::from_map(map), meta))
}

/// Metadata for one tensor in an HLGBIN1 header.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub offset: usize,
    pub count: usize,
}

/// Parsed HLGBIN1 header (meta + tensor table), without decoding the payload.
#[derive(Clone, Debug)]
pub struct Header {
    pub meta: serde_json::Value,
    pub tensors: Vec<TensorInfo>,
}

/// Alias matching the checkpoint terminology used by the CLI.
pub type CheckpointHeader = Header;

impl Header {
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.get(name).map(|t| t.shape.as_slice())
    }

    pub fn num_tensors(&self) -> usize {
        self.tensors.len()
    }

    pub fn total_params(&self) -> usize {
        self.tensors.iter().map(|t| t.count).sum()
    }

    /// Number of `blocks.N.*` layers found in the tensor table.
    pub fn num_blocks(&self) -> usize {
        let mut n = 0;
        for t in &self.tensors {
            if let Some(rest) = t.name.strip_prefix("blocks.") {
                if let Some(idx) = rest.split('.').next() {
                    if let Ok(i) = idx.parse::<usize>() {
                        n = n.max(i + 1);
                    }
                }
            }
        }
        n
    }
}

/// Parse just the header of an HLGBIN1 blob held in memory.
pub fn parse_header(bytes: &[u8]) -> Result<Header, String> {
    if bytes.len() < MAGIC.len() + 4 || &bytes[..MAGIC.len()] != MAGIC {
        return Err("not an HLGBIN1 file".into());
    }
    let hlen = u32::from_le_bytes(bytes[MAGIC.len()..MAGIC.len() + 4].try_into().unwrap()) as usize;
    let hstart = MAGIC.len() + 4;
    if hstart + hlen > bytes.len() {
        return Err(format!(
            "header truncated: need {} bytes, have {}",
            hstart + hlen,
            bytes.len()
        ));
    }
    let header: serde_json::Value =
        serde_json::from_slice(&bytes[hstart..hstart + hlen]).map_err(|e| format!("header: {e}"))?;
    let tensors = header
        .get("tensors")
        .and_then(|t| t.as_array())
        .ok_or("header missing tensors")?;
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        let name = t["name"].as_str().ok_or("tensor missing name")?.to_string();
        let shape: Vec<usize> = t["shape"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_default();
        out.push(TensorInfo {
            name,
            shape,
            dtype: t["dtype"].as_str().unwrap_or("f32").to_string(),
            offset: t["offset"].as_u64().unwrap_or(0) as usize,
            count: t["count"].as_u64().unwrap_or(0) as usize,
        });
    }
    let meta = header.get("meta").cloned().unwrap_or(serde_json::Value::Null);
    Ok(Header { meta, tensors: out })
}

/// Read only the header of an HLGBIN1 file (payload is not decoded).
pub fn load_header(path: &str) -> Result<Header, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| format!("read {path}: {e}"))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| format!("read {path}: {e}"))?;
    if &magic != MAGIC {
        return Err("not an HLGBIN1 file".into());
    }
    let mut lenb = [0u8; 4];
    f.read_exact(&mut lenb).map_err(|e| format!("read {path}: {e}"))?;
    let hlen = u32::from_le_bytes(lenb) as usize;
    let mut hbytes = vec![0u8; MAGIC.len() + 4 + hlen];
    hbytes[..MAGIC.len()].copy_from_slice(&magic);
    hbytes[MAGIC.len()..MAGIC.len() + 4].copy_from_slice(&lenb);
    f.read_exact(&mut hbytes[MAGIC.len() + 4..])
        .map_err(|e| format!("read {path}: {e}"))?;
    let _ = f.seek(SeekFrom::Start(0));
    parse_header(&hbytes)
}

/// `&Path` convenience wrapper for [`load_header`].
pub fn load_header_path(path: &std::path::Path) -> Result<Header, String> {
    load_header(&path.to_string_lossy())
}

/// Checkpoint metadata alias for [`load_header`].
pub fn checkpoint_header(path: &str) -> Result<Header, String> {
    load_header(path)
}
