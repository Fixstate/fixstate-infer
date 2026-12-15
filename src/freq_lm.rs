//! `FreqLM`: frequency-graduated head + compositional embedding + copy head
//! over the HLG sequence core. Int8 weights for the vocab-facing matrices
//! (comp tables, down, top codes, copy projections stored int8 on disk and
//! dequantized on the fly); the sequence core is dequantized at load.

use serde_json::{json, Map, Value};
use crate::model::{CoupledDeltaState, HLGSequenceModel, ModelConfig, WeightMap};
use crate::nn::{dot8, sigmoid, Linear, RmsNorm};

#[inline]
fn dot8_i8(a: &[i8], b: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;
    let mut ac = a.chunks_exact(8);
    let mut bc = b.chunks_exact(8);
    for (aw, bw) in (&mut ac).zip(&mut bc) {
        acc0 += aw[0] as f32 * bw[0];
        acc1 += aw[1] as f32 * bw[1];
        acc2 += aw[2] as f32 * bw[2];
        acc3 += aw[3] as f32 * bw[3];
        acc4 += aw[4] as f32 * bw[4];
        acc5 += aw[5] as f32 * bw[5];
        acc6 += aw[6] as f32 * bw[6];
        acc7 += aw[7] as f32 * bw[7];
    }
    let mut acc = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7));
    for (aw, bw) in ac.remainder().iter().zip(bc.remainder().iter()) {
        acc += *aw as f32 * bw;
    }
    acc
}

/// Row-wise int8 matrix: `y = (q * scale[row]) x`.
#[derive(Clone, Debug)]
pub struct Int8Mat {
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl Int8Mat {
    pub fn new(q: Vec<i8>, scale: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert_eq!(q.len(), rows * cols);
        assert_eq!(scale.len(), rows);
        Self { q, scale, rows, cols }
    }

    /// `x`: `[n, cols]` -> `[n, rows]`.
    pub fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * self.rows];
        for r in 0..n {
            let xr = &x[r * self.cols..(r + 1) * self.cols];
            self.row(xr, &mut out[r * self.rows..(r + 1) * self.rows]);
        }
        out
    }

    pub fn row(&self, x: &[f32], out: &mut [f32]) {
        for (j, oj) in out.iter_mut().enumerate() {
            let wr = &self.q[j * self.cols..(j + 1) * self.cols];
            *oj = dot8_i8(wr, x) * self.scale[j];
        }
    }

    pub fn dequant_row(&self, j: usize, out: &mut [f32]) {
        let s = self.scale[j];
        let wr = &self.q[j * self.cols..(j + 1) * self.cols];
        for i in 0..self.cols {
            out[i] = wr[i] as f32 * s;
        }
    }
}

/// Compositional embedding: byte mean + bigram-bucket mean + token hash.
#[derive(Clone, Debug)]
pub struct CompEmb {
    pub byte: Int8Mat,
    pub ngram: Int8Mat,
    pub thash: Option<Int8Mat>,
    pub byte_ids: Vec<u32>, // [vocab, MAXLEN]
    pub mask: Vec<f32>,     // [vocab, MAXLEN]
    pub vocab: usize,
    pub d: usize,
    pub maxlen: usize,
}

impl CompEmb {
    pub fn embed(&self, token: usize, out: &mut [f32]) {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        let base = token * self.maxlen;
        let mut rowbuf = [0.0f32; 512];
        assert!(self.d <= 512);
        let mut row = &mut rowbuf[..self.d];
        // byte mean
        let mut cnt = 0.0f32;
        let mut ids = [0u32; 64];
        for j in 0..self.maxlen {
            ids[j] = self.byte_ids[base + j];
            let m = self.mask[base + j];
            if m > 0.0 {
                self.byte.dequant_row(ids[j] as usize, &mut row);
                for (o, r) in out.iter_mut().zip(row.iter()) {
                    *o += r * m;
                }
                cnt += m;
            }
        }
        let inv = 1.0 / cnt.max(1.0);
        for v in out.iter_mut() {
            *v *= inv;
        }
        // bigram buckets mean
        let mut cnt2 = 0.0f32;
        let mut accbuf = [0.0f32; 512];
        let acc = &mut accbuf[..self.d];
        for j in 0..self.maxlen.saturating_sub(1) {
            let m = self.mask[base + j] * self.mask[base + j + 1];
            if m > 0.0 {
                let b2 = (ids[j] * 256 + ids[j + 1]) as usize;
                self.ngram.dequant_row(b2 % self.ngram.rows, &mut row);
                for (o, r) in acc.iter_mut().zip(row.iter()) {
                    *o += r * m;
                }
                cnt2 += m;
            }
        }
        let inv2 = 1.0 / cnt2.max(1.0);
        for (o, a) in out.iter_mut().zip(acc.iter()) {
            *o += a * inv2;
        }
        // token hash
        if let Some(t) = &self.thash {
            self.thash_row(token % t.rows, &mut row);
            for (o, r) in out.iter_mut().zip(row.iter()) {
                *o += r;
            }
        }
    }

    fn thash_row(&self, idx: usize, out: &mut [f32]) {
        if let Some(t) = &self.thash {
            t.dequant_row(idx, out);
        }
    }

    pub fn all_tail(&self, tail_ids: &[usize]) -> Vec<f32> {
        let mut out = vec![0.0f32; tail_ids.len() * self.d];
        let mut row = vec![0.0f32; self.d];
        for (i, &id) in tail_ids.iter().enumerate() {
            self.embed(id, &mut row);
            out[i * self.d..(i + 1) * self.d].copy_from_slice(&row);
        }
        out
    }
}

pub struct FreqLM {
    pub comp: CompEmb,
    pub seq: HLGSequenceModel,
    pub norm: RmsNorm,
    pub down: Int8Mat,
    pub top: Int8Mat,
    pub tail_bias: Vec<f32>,
    pub scale: f32,
    pub tail_code: Vec<f32>, // [tail_len, d] precomputed
    pub top_ids: Vec<usize>,
    pub tail_ids: Vec<usize>,
    pub copy_q: Linear,
    pub copy_k: Linear,
    pub copy_kprev: Linear,
    pub copy_gate: Linear,
    pub copy_dim: usize,
    pub vocab: usize,
    pub d_model: usize,
    pub top_rank: usize,
}

fn dequant(q: &[i8], scale: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = q[r * cols + c] as f32 * scale[r];
        }
    }
    out
}

fn int8_mat(root: &Value, name: &str) -> Int8Mat {
    let e = &root["int8"][name];
    let shape = e["shape"].as_array().expect("shape");
    let rows = shape[0].as_u64().unwrap() as usize;
    let cols = shape[1].as_u64().unwrap() as usize;
    let q: Vec<i8> = e["q"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i8).collect();
    let scale: Vec<f32> = e["scale"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    Int8Mat::new(q, scale, rows, cols)
}

fn fp32_vec(root: &Value, name: &str) -> Vec<f32> {
    root["fp32"][name].as_array().unwrap_or_else(|| panic!("missing fp32 {name}"))
        .iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

impl FreqLM {
    pub fn from_json_str(text: &str) -> Self {
        let root: Value = serde_json::from_str(text).expect("freq export json");
        let meta = &root["meta"];
        let vocab = meta["vocab"].as_u64().unwrap() as usize;
        let d = meta["d_model"].as_u64().unwrap() as usize;
        let chunk = meta["chunk_size"].as_u64().unwrap() as usize;
        // --- core WeightMap (dequantized) with `seq.`/`norm.` keys ---
        let mut weights = Map::new();
        let mut shapes = Map::new();
        let put = |weights: &mut Map<String, Value>, shapes: &mut Map<String, Value>,
                   key: &str, data: Vec<f32>, shape: Vec<usize>| {
            weights.insert(key.to_string(), json!(data));
            shapes.insert(key.to_string(), json!(shape));
        };
        let mut insert_core = |name: &str, data: Vec<f32>, shape: Vec<usize>| {
            let key = if let Some(rest) = name.strip_prefix("base.seq.") {
                format!("seq.{rest}")
            } else if name == "base.norm.weight" {
                "norm.weight".to_string()
            } else {
                return;
            };
            put(&mut weights, &mut shapes, &key, data, shape);
        };
        if let Some(fp) = root["fp32"].as_object() {
            for (name, _) in fp {
                let shape: Vec<usize> = root["shapes"][name].as_array()
                    .map(|a| a.iter().map(|v| v.as_u64().unwrap() as usize).collect())
                    .unwrap_or_default();
                let data = fp32_vec(&root, name);
                insert_core(name, data, shape);
            }
        }
        if let Some(iq) = root["int8"].as_object() {
            for name in iq.keys() {
                let m = int8_mat(&root, name);
                let shape = root["int8"][name]["shape"].as_array().unwrap()
                    .iter().map(|v| v.as_u64().unwrap() as usize).collect::<Vec<_>>();
                let data = dequant(&m.q, &m.scale, m.rows, m.cols);
                insert_core(name, data, shape);
            }
        }
        let wm = WeightMap::from_json_str(
            &json!({"weights": weights, "shapes": shapes}).to_string(),
        ).expect("core weight map");
        let seq_w = wm.prefixed("seq.");
        let cfg = ModelConfig::from_weights(&seq_w, chunk);
        let seq = HLGSequenceModel::from_weights(&cfg, &seq_w);
        let norm = RmsNorm::new(wm.get("norm.weight").expect("norm.weight").1.clone(), 1e-6);

        // --- compositional embedding ---
        let byte_ids_flat: Vec<u32> = root["byte_ids"].as_array().unwrap().iter()
            .flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32)).collect();
        let mask_flat: Vec<f32> = root["mask"].as_array().unwrap().iter()
            .flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32)).collect();
        let maxlen = mask_flat.len() / vocab;
        let thash = if meta["token_hash"].as_u64().unwrap() > 0 {
            Some(int8_mat(&root, "comp.thash.weight"))
        } else { None };
        let comp = CompEmb {
            byte: int8_mat(&root, "comp.byte.weight"),
            ngram: int8_mat(&root, "comp.ngram.weight"),
            thash,
            byte_ids: byte_ids_flat,
            mask: mask_flat,
            vocab,
            d,
            maxlen,
        };
        let top_ids: Vec<usize> = root["top_ids"].as_array().unwrap().iter()
            .map(|v| v.as_u64().unwrap() as usize).collect();
        let tail_ids: Vec<usize> = root["tail_ids"].as_array().unwrap().iter()
            .map(|v| v.as_u64().unwrap() as usize).collect();
        let tail_code = comp.all_tail(&tail_ids);
        let copy_dim = meta["copy_dim"].as_u64().unwrap() as usize;
        let lin = |name: &str, out_dim: usize| -> Linear {
            let m = int8_mat(&root, name);
            Linear::new(dequant(&m.q, &m.scale, m.rows, m.cols), None, d, out_dim)
        };
        let gate_w = int8_mat(&root, "copy_gate.weight");
        let copy_gate = Linear::new(
            dequant(&gate_w.q, &gate_w.scale, gate_w.rows, gate_w.cols),
            Some(fp32_vec(&root, "copy_gate.bias")), d, 1);
        Self {
            comp,
            seq,
            norm,
            down: int8_mat(&root, "down.weight"),
            top: int8_mat(&root, "top"),
            tail_bias: fp32_vec(&root, "tail_bias"),
            scale: fp32_vec(&root, "scale")[0],
            tail_code,
            top_ids,
            tail_ids,
            copy_q: lin("copy_q.weight", copy_dim),
            copy_k: lin("copy_k.weight", copy_dim),
            copy_kprev: lin("copy_kprev.weight", copy_dim),
            copy_gate,
            copy_dim,
            vocab,
            d_model: d,
            top_rank: meta["top_rank"].as_u64().unwrap() as usize,
        }
    }

    fn head_row(&self, hn: &[f32], out: &mut [f32]) {
        let mut z = vec![0.0f32; self.top_rank];
        self.down.row(hn, &mut z);
        for (k, &tid) in self.top_ids.iter().enumerate() {
            let wr = &self.top.q[k * self.top.cols..(k + 1) * self.top.cols];
            out[tid] = dot8_i8(wr, &z) * self.top.scale[k];
        }
        for (t, &tid) in self.tail_ids.iter().enumerate() {
            let tc = &self.tail_code[t * self.d_model..(t + 1) * self.d_model];
            out[tid] = dot8(hn, tc) * self.scale + self.tail_bias[t];
        }
    }

    fn copy_mix(&self, hn_rows: &[f32], e_rows: &[f32], idx: &[usize],
                batch: usize, t: usize, head_logits: &mut [f32]) {
        let d = self.d_model;
        let bt = batch * t;
        let mut q = vec![0.0f32; bt * self.copy_dim];
        self.copy_q.forward(hn_rows, bt, &mut q);
        let mut k1 = vec![0.0f32; bt * self.copy_dim];
        self.copy_k.forward(e_rows, bt, &mut k1);
        let mut prev_e = vec![0.0f32; bt * d];
        for b in 0..batch {
            for ti in 1..t {
                let src = (b * t + ti - 1) * d;
                prev_e[(b * t + ti) * d..(b * t + ti + 1) * d]
                    .copy_from_slice(&e_rows[src..src + d]);
            }
        }
        let mut k2 = vec![0.0f32; bt * self.copy_dim];
        self.copy_kprev.forward(&prev_e, bt, &mut k2);
        let mut k = vec![0.0f32; bt * self.copy_dim];
        for i in 0..k.len() {
            k[i] = k1[i] + k2[i];
        }
        let mut gate = vec![0.0f32; bt];
        self.copy_gate.forward(hn_rows, bt, &mut gate);
        let c = self.copy_dim as f32;
        for b in 0..batch {
            for ti in 0..t {
                let row = b * t + ti;
                let qrow = &q[row * self.copy_dim..(row + 1) * self.copy_dim];
                let mut scores = vec![0.0f32; ti + 1];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=ti {
                    let kj = &k[(b * t + j) * self.copy_dim..(b * t + j + 1) * self.copy_dim];
                    let mut s = 0.0f32;
                    for i in 0..self.copy_dim {
                        s += qrow[i] * kj[i];
                    }
                    s /= c.sqrt();
                    scores[j] = s;
                    if s > mx { mx = s; }
                }
                let mut denom = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - mx).exp();
                    denom += *s;
                }
                let hl = &mut head_logits[row * self.vocab..(row + 1) * self.vocab];
                let hmax = hl.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let hdenom: f32 = hl.iter().map(|v| (v - hmax).exp()).sum();
                let g = sigmoid(gate[row]);
                let mut p = vec![0.0f32; self.vocab];
                for v in 0..self.vocab {
                    p[v] = (1.0 - g) * (hl[v] - hmax).exp() / hdenom;
                }
                for j in 0..=ti {
                    p[idx[b * t + j]] += g * scores[j] / denom;
                }
                for v in 0..self.vocab {
                    hl[v] = p[v].max(1e-12).ln();
                }
            }
        }
    }

    /// Forward `idx [B, T]` -> log-probs `[B*T, vocab]` (+ states).
    pub fn forward(&self, idx: &[usize], batch: usize, t: usize,
                   states: Option<&[CoupledDeltaState]>) -> (Vec<f32>, Vec<CoupledDeltaState>) {
        let d = self.d_model;
        let mut e = vec![0.0f32; batch * t * d];
        let mut row = vec![0.0f32; d];
        for i in 0..batch * t {
            self.comp.embed(idx[i], &mut row);
            e[i * d..(i + 1) * d].copy_from_slice(&row);
        }
        let (h, st) = self.seq.forward(&e, batch, t, states);
        let mut hn = h;
        self.norm.forward(&mut hn);
        let mut logits = vec![0.0f32; batch * t * self.vocab];
        for r in 0..batch * t {
            self.head_row(&hn[r * d..(r + 1) * d],
                          &mut logits[r * self.vocab..(r + 1) * self.vocab]);
        }
        self.copy_mix(&hn, &e, idx, batch, t, &mut logits);
        (logits, st)
    }

    fn k_row(&self, e: &[f32], prev_e: &[f32], out: &mut [f32]) {
        let mut k1 = [0.0f32; 64];
        self.copy_k.forward(e, 1, &mut k1[..self.copy_dim]);
        let mut k2 = [0.0f32; 64];
        if !prev_e.is_empty() {
            self.copy_kprev.forward(prev_e, 1, &mut k2[..self.copy_dim]);
        }
        for i in 0..self.copy_dim {
            out[i] = k1[i] + k2[i];
        }
    }

    /// One incremental token. `hist_e`/`hist_k`/`hist_idx` carry past
    /// embeddings, copy keys, and ids (keys cached, appended once per step).
    pub fn step_token(&self, token: usize, states: &[CoupledDeltaState],
                      hist_e: &mut Vec<f32>, hist_k: &mut Vec<f32>, hist_idx: &mut Vec<usize>)
        -> (Vec<f32>, Vec<CoupledDeltaState>) {
        let d = self.d_model;
        let mut e = vec![0.0f32; d];
        self.comp.embed(token, &mut e);
        let prev: Vec<f32> = if hist_e.is_empty() { Vec::new() }
            else { hist_e[hist_e.len() - d..].to_vec() };
        hist_e.extend_from_slice(&e);
        hist_idx.push(token);
        let mut krow = vec![0.0f32; self.copy_dim];
        self.k_row(&e, &prev, &mut krow);
        hist_k.extend_from_slice(&krow);
        let (h, st) = self.seq.forward(&e, 1, 1, Some(states));
        let mut hn = h;
        self.norm.forward(&mut hn);
        let mut logits = vec![0.0f32; self.vocab];
        self.head_row(&hn, &mut logits);
        self.copy_mix_last(&hn, hist_k, hist_idx, &mut logits);
        (logits, st)
    }

    fn copy_mix_last(&self, hn: &[f32], hist_k: &[f32], hist_idx: &[usize], out_vocab: &mut [f32]) {
        let t = hist_idx.len();
        let mut q = [0.0f32; 64];
        self.copy_q.forward(hn, 1, &mut q[..self.copy_dim]);
        let mut scores = vec![0.0f32; t];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..t {
            let kj = &hist_k[j * self.copy_dim..(j + 1) * self.copy_dim];
            let mut s = 0.0f32;
            for i in 0..self.copy_dim {
                s += q[i] * kj[i];
            }
            s /= (self.copy_dim as f32).sqrt();
            scores[j] = s;
            if s > mx { mx = s; }
        }
        let denom: f32 = scores.iter().map(|s| (s - mx).exp()).sum();
        let mut gate = [0.0f32; 1];
        self.copy_gate.forward(hn, 1, &mut gate);
        let g = sigmoid(gate[0]);
        let hmax = out_vocab.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let hdenom: f32 = out_vocab.iter().map(|v| (v - hmax).exp()).sum();
        let mut p = vec![0.0f32; self.vocab];
        for v in 0..self.vocab {
            p[v] = (1.0 - g) * (out_vocab[v] - hmax).exp() / hdenom;
        }
        for j in 0..t {
            p[hist_idx[j]] += g * (scores[j] - mx).exp() / denom;
        }
        for v in 0..self.vocab {
            out_vocab[v] = p[v].max(1e-12).ln();
        }
    }

    pub fn generate(&self, prompt_ids: &[usize], max_new: usize) -> Vec<usize> {
        let mut ids = prompt_ids.to_vec();
        if ids.is_empty() || max_new == 0 {
            return ids;
        }
        let (logits, mut states) = self.forward(&ids, 1, ids.len(), None);
        let d = self.d_model;
        let mut hist_e = vec![0.0f32; ids.len() * d];
        let mut row = vec![0.0f32; d];
        for (i, &id) in ids.iter().enumerate() {
            self.comp.embed(id, &mut row);
            hist_e[i * d..(i + 1) * d].copy_from_slice(&row);
        }
        let mut hist_idx = ids.clone();
        let mut hist_k = Vec::with_capacity(ids.len() * self.copy_dim);
        let mut krow = vec![0.0f32; self.copy_dim];
        for j in 0..ids.len() {
            let ej = &hist_e[j * d..(j + 1) * d];
            let prev: &[f32] = if j == 0 { &[] } else { &hist_e[(j - 1) * d..j * d] };
            self.k_row(ej, prev, &mut krow);
            hist_k.extend_from_slice(&krow);
        }
        let mut next = argmax(&logits[(ids.len() - 1) * self.vocab..ids.len() * self.vocab]);
        ids.push(next);
        for _ in 1..max_new {
            let (lg, st) = self.step_token(next, &states, &mut hist_e, &mut hist_k, &mut hist_idx);
            states = st;
            next = argmax(&lg);
            ids.push(next);
        }
        ids
    }
}

fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best
}
