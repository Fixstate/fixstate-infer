//! Multiplication-free hard LM inference in Rust.
//!
//! Data values use `NoMulF32`: Add/Sub/Neg work, Mul/Div panic. Dyadic scaling
//! is done by editing the exponent bits (`ldexp`), not by multiplying.
use serde::Deserialize;
use serde_json::json;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NoMulF32(pub f64);

impl Add for NoMulF32 {
    type Output = Self;
    fn add(self, o: Self) -> Self { Self(self.0 + o.0) }
}
impl AddAssign for NoMulF32 {
    fn add_assign(&mut self, o: Self) { self.0 += o.0; }
}
impl Sub for NoMulF32 {
    type Output = Self;
    fn sub(self, o: Self) -> Self { Self(self.0 - o.0) }
}
impl Neg for NoMulF32 {
    type Output = Self;
    fn neg(self) -> Self { Self(-self.0) }
}
impl Mul for NoMulF32 {
    type Output = Self;
    fn mul(self, _: Self) -> Self { panic!("multiplication forbidden in hard path") }
}
impl core::ops::Div for NoMulF32 {
    type Output = Self;
    fn div(self, _: Self) -> Self { panic!("division forbidden in hard path") }
}

/// Multiply by 2^e via exponent-field adjustment only (no arithmetic multiply).
pub fn ldexp(x: NoMulF32, e: i32) -> NoMulF32 {
    if x.0 == 0.0 { return x; }
    let bits = x.0.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let ne = (exp + e + 1023).clamp(1, 2046) as u64;
    NoMulF32(f64::from_bits((bits & !(0x7ffu64 << 52)) | (ne << 52)))
}

/// Exponent of the largest magnitude (floor(log2(max|x|))).
fn max_exponent(x: &[NoMulF32]) -> i32 {
    let mut m = 0.0f64;
    for v in x { if v.0.abs() > m { m = v.0.abs(); } }
    m += 1e-12;
    if m == 0.0 { return 0; }
    let bits = m.to_bits();
    // frexp exponent (mantissa in [0.5,1)) = floor(log2(m)) + 1
    ((bits >> 52) & 0x7ff) as i32 - 1023 + 1
}

pub fn dyadic(x: &[NoMulF32]) -> Vec<NoMulF32> {
    let e = max_exponent(x);
    x.iter().map(|v| ldexp(*v, -e)).collect()
}

/// Fast Walsh-Hadamard transform using only additions/subtractions.
pub fn butterfly(x: &[NoMulF32]) -> Vec<NoMulF32> {
    let mut y = x.to_vec();
    let n = y.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in 0..h {
                let a = y[i + j];
                let b = y[i + j + h];
                y[i + j] = a + b;
                y[i + j + h] = a - b;
            }
        }
        h *= 2;
    }
    y
}

#[derive(Debug, Deserialize)]
#[allow(non_snake_case)] // Field names mirror the upstream JSON weight format.
pub struct ModelCfg {
    pub D: usize, pub R: usize, pub P: usize, pub d_v: usize,
    pub ffn_bits: i32, pub rb: i32, pub pb: u32, pub mb: u32,
    #[serde(default)] pub decay_bits: i32,
    #[serde(default)] pub decay_period: usize,
}

#[derive(Debug, Deserialize)]
pub struct Weights {
    pub cfg: ModelCfg,
    pub vocab: usize,
    pub emb: Vec<Vec<f32>>,
    pub protos: Vec<Vec<f32>>,
    pub gates: Vec<i32>,
    pub tokens: Vec<usize>,
    #[serde(default)] pub proj_e: Option<Vec<(Vec<Vec<i32>>, Vec<Vec<i32>>)>>,
}

pub struct MultFreeLM {
    pub cfg: ModelCfg,
    pub emb: Vec<Vec<NoMulF32>>,
    pub protos: Vec<Vec<NoMulF32>>,
    pub gates: Vec<i32>,
    pub vocab: usize,
    pub tokens: Vec<usize>,
    pub proj_e: Option<Vec<(Vec<Vec<i32>>, Vec<Vec<i32>>)>>,
}

impl MultFreeLM {
    pub fn from_weights(w: Weights) -> Self {
        Self {
            cfg: w.cfg,
            emb: w.emb.into_iter().map(|r| r.into_iter().map(|v| NoMulF32(v as f64)).collect()).collect(),
            protos: w.protos.into_iter().map(|r| r.into_iter().map(|v| NoMulF32(v as f64)).collect()).collect(),
            gates: w.gates,
            vocab: w.vocab,
            tokens: w.tokens,
            proj_e: w.proj_e,
        }
    }

    pub fn init_state(&self) -> Vec<Vec<Vec<Vec<NoMulF32>>>> {
        vec![vec![vec![vec![NoMulF32::default(); self.cfg.d_v]; self.cfg.P]; self.cfg.R];
             self.gates.len()]
    }

    /// One causal token step. Data path: add/sub/XOR/shift/compare only.
    pub fn step(&self, token: usize, slots: &mut [Vec<Vec<Vec<NoMulF32>>>]) -> Vec<NoMulF32> {
        self.step_pos(token, slots, 0)
    }

    /// Same step with an absolute token position for periodic dyadic decay.
    pub fn step_pos(&self, token: usize, slots: &mut [Vec<Vec<Vec<NoMulF32>>>],
                    pos: usize) -> Vec<NoMulF32> {
        let c = &self.cfg;
        let mut h = self.emb[token].clone();
        for (layer, gate) in self.gates.iter().enumerate() {
            let sl = &mut slots[layer];
            if c.decay_period > 0 && pos > 0 && pos % c.decay_period == 0 {
                for b in sl.iter_mut() {
                    for row in b.iter_mut() {
                        for v in row.iter_mut() { *v = ldexp(*v, -c.decay_bits); }
                    }
                }
            }
            let norm = dyadic(&h);
            let q = butterfly(&norm);
            let project = |e: &Vec<Vec<i32>>| -> Vec<NoMulF32> {
                (0..c.D).map(|j| {
                    let mut s = NoMulF32::default();
                    for i in 0..c.D { s = s + ldexp(q[i], e[i][j]); }
                    s
                }).collect()
            };
            let (k, v) = match &self.proj_e {
                Some(pe) => (project(&pe[layer].0), project(&pe[layer].1)),
                None => (q.clone(), q[..c.d_v].to_vec()),
            };
            let mut u = vec![0usize; c.R];
            let mut cc = vec![0usize; c.R];
            for b in 0..c.R {
                let (mut au, mut ac) = (0u32, 0u32);
                for (i, val) in k.iter().enumerate() {
                    let bit = if val.0 > 0.0 { 1u32 } else { 0u32 };
                    au ^= bit << ((i + b) as u32 % c.pb);
                    ac ^= bit << ((i + b) as u32 % c.mb);
                }
                u[b] = (au as usize) & (c.P - 1);
                cc[b] = (ac as usize) & (c.d_v - 1);
            }
            let sg = if k[0].0 > 0.0 { 1.0 } else { -1.0 };
            let mut o = vec![NoMulF32::default(); c.d_v];
            for b in 0..c.R {
                for j in 0..c.d_v {
                    o[j] = o[j] + NoMulF32(sg * sl[b][u[b]][j ^ cc[b]].0);
                }
            }
            for x in o.iter_mut() { *x = ldexp(*x, -c.rb); }
            let e: Vec<_> = v.iter().zip(o.iter()).map(|(a, b)| *a - *b).collect();
            let inc: Vec<_> = e.iter().map(|x| ldexp(*x, -c.rb)).collect();
            for b in 0..c.R {
                for j in 0..c.d_v {
                    let col = j ^ cc[b];
                    sl[b][u[b]][col] = sl[b][u[b]][col] + NoMulF32(sg * inc[j].0);
                }
            }
            let res: Vec<_> = h.iter().zip(o.iter()).map(|(a, b)| *a + *b).collect();
            let fb = butterfly(&dyadic(&res));
            let ff: Vec<_> = fb[..c.D].iter().map(|x| ldexp(*x, -*gate)).collect();
            h = res.iter().zip(ff.iter()).map(|(a, b)| *a + *b).collect();
        }
        h
    }

    /// Same recurrence as `step`, but records hidden state + per-layer intermediates.
    pub fn step_layers(&self, token: usize, slots: &mut [Vec<Vec<Vec<NoMulF32>>>], pos: usize)
        -> (Vec<Vec<f64>>, Vec<serde_json::Value>)
    {
        let c = &self.cfg;
        let mut h = self.emb[token].clone();
        let mut trace = Vec::new();
        let mut layers = Vec::new();
        for (layer, gate) in self.gates.iter().enumerate() {
            let sl = &mut slots[layer];
            if c.decay_period > 0 && pos > 0 && pos % c.decay_period == 0 {
                for b in sl.iter_mut() {
                    for row in b.iter_mut() {
                        for v in row.iter_mut() { *v = ldexp(*v, -c.decay_bits); }
                    }
                }
            }
            let norm = dyadic(&h);
            let q = butterfly(&norm);
            let project = |e: &Vec<Vec<i32>>| -> Vec<NoMulF32> {
                (0..c.D).map(|j| {
                    let mut s = NoMulF32::default();
                    for i in 0..c.D { s = s + ldexp(q[i], e[i][j]); }
                    s
                }).collect()
            };
            let (k, v) = match &self.proj_e {
                Some(pe) => (project(&pe[layer].0), project(&pe[layer].1)),
                None => (q.clone(), q[..c.d_v].to_vec()),
            };
            let mut u = vec![0usize; c.R];
            let mut cc = vec![0usize; c.R];
            for b in 0..c.R {
                let (mut au, mut ac) = (0u32, 0u32);
                for (i, val) in k.iter().enumerate() {
                    let bit = if val.0 > 0.0 { 1u32 } else { 0u32 };
                    au ^= bit << ((i + b) as u32 % c.pb);
                    ac ^= bit << ((i + b) as u32 % c.mb);
                }
                u[b] = (au as usize) & (c.P - 1);
                cc[b] = (ac as usize) & (c.d_v - 1);
            }
            let sg = if k[0].0 > 0.0 { 1.0 } else { -1.0 };
            let mut o = vec![NoMulF32::default(); c.d_v];
            for b in 0..c.R {
                for j in 0..c.d_v {
                    o[j] = o[j] + NoMulF32(sg * sl[b][u[b]][j ^ cc[b]].0);
                }
            }
            for x in o.iter_mut() { *x = ldexp(*x, -c.rb); }
            layers.push(json!({
                "norm": norm.iter().map(|v| v.0).collect::<Vec<_>>(),
                "q": q.iter().map(|v| v.0).collect::<Vec<_>>(),
                "u": u,
                "c": cc,
                "o": o.iter().map(|v| v.0).collect::<Vec<_>>(),
            }));
            let e: Vec<_> = v.iter().zip(o.iter()).map(|(a, b)| *a - *b).collect();
            let inc: Vec<_> = e.iter().map(|x| ldexp(*x, -c.rb)).collect();
            for b in 0..c.R {
                for j in 0..c.d_v {
                    let col = j ^ cc[b];
                    sl[b][u[b]][col] = sl[b][u[b]][col] + NoMulF32(sg * inc[j].0);
                }
            }
            let res: Vec<_> = h.iter().zip(o.iter()).map(|(a, b)| *a + *b).collect();
            let fb = butterfly(&dyadic(&res));
            let ff: Vec<_> = fb[..c.D].iter().map(|x| ldexp(*x, -*gate)).collect();
            h = res.iter().zip(ff.iter()).map(|(a, b)| *a + *b).collect();
            trace.push(h.iter().map(|v| v.0).collect());
        }
        (trace, layers)
    }

    /// Argmin L1 over prototypes (sub + abs + add, no multiply).
    pub fn predict(&self, h: &[NoMulF32]) -> usize {
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        for (id, p) in self.protos.iter().enumerate() {
            let mut d = NoMulF32::default();
            for j in 0..self.cfg.D {
                let diff = h[j] - p[j];
                d = d + NoMulF32(diff.0.abs());
            }
            if d.0 < best_d { best_d = d.0; best = id; }
        }
        best
    }
}
