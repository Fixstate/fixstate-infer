//! Minimal inference-only NN layers used by the HLG block.

/// Run `f(row)` for all rows in parallel with scoped threads (row chunks).
/// Deterministic: each row's computation is independent and unchanged.
pub fn for_each_row_par<F>(rows: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    if threads <= 1 || rows < 1024 {
        for r in 0..rows {
            f(r);
        }
        return;
    }
    let n_chunks = threads * 4;
    let chunk = rows.div_ceil(n_chunks).max(1);
    std::thread::scope(|s| {
        let mut start = 0;
        while start < rows {
            let end = (start + chunk).min(rows);
            let f_ref = &f;
            s.spawn(move || {
                for r in start..end {
                    f_ref(r);
                }
            });
            start = end;
        }
    });
}

/// 8-way unrolled dot product (multiple accumulators vectorize better
/// than a single reduction chain under strict FP semantics).
#[inline]
pub fn dot8(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot8_avx2(a, b) };
        }
    }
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
        acc0 += aw[0] * bw[0];
        acc1 += aw[1] * bw[1];
        acc2 += aw[2] * bw[2];
        acc3 += aw[3] * bw[3];
        acc4 += aw[4] * bw[4];
        acc5 += aw[5] * bw[5];
        acc6 += aw[6] * bw[6];
        acc7 += aw[7] * bw[7];
    }
    let mut acc = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7));
    for (aw, bw) in ac.remainder().iter().zip(bc.remainder().iter()) {
        acc += aw * bw;
    }
    acc
}

/// AVX2+FMA dot product (8-wide fused multiply-add). Runtime-dispatched
/// from `dot8` when the CPU supports it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot8_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut ac = a.chunks_exact(8);
    let mut bc = b.chunks_exact(8);
    for (aw, bw) in (&mut ac).zip(&mut bc) {
        let va = _mm256_loadu_ps(aw.as_ptr());
        let vb = _mm256_loadu_ps(bw.as_ptr());
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    // horizontal sum: ((a0+a1)+(a2+a3)) + ((a4+a5)+(a6+a7))
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    let mut total = _mm_cvtss_f32(s);
    for (aw, bw) in ac.remainder().iter().zip(bc.remainder().iter()) {
        total += aw * bw;
    }
    total
}

/// Fully-connected layer: `y = x W^T + b`, `W` is `[out_dim, in_dim]` row-major.
#[derive(Clone, Debug)]
pub struct Linear {
    pub w: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl Linear {
    pub fn new(w: Vec<f32>, bias: Option<Vec<f32>>, in_dim: usize, out_dim: usize) -> Self {
        assert_eq!(w.len(), in_dim * out_dim, "Linear weight size");
        if let Some(b) = &bias {
            assert_eq!(b.len(), out_dim, "Linear bias size");
        }
        Self {
            w,
            bias,
            in_dim,
            out_dim,
        }
    }

    /// `x` is `[rows, in_dim]`; `out` is `[rows, out_dim]`.
    pub fn forward(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        assert_eq!(x.len(), rows * self.in_dim);
        assert_eq!(out.len(), rows * self.out_dim);
        for r in 0..rows {
            let xr = &x[r * self.in_dim..(r + 1) * self.in_dim];
            let o = &mut out[r * self.out_dim..(r + 1) * self.out_dim];
            for (j, oj) in o.iter_mut().enumerate() {
                let wr = &self.w[j * self.in_dim..(j + 1) * self.in_dim];
                *oj = dot8(wr, xr) + self.bias.as_ref().map_or(0.0, |b| b[j]);
            }
        }
    }
}

/// int8 dot product with 4 accumulators (weights stay quantized in memory;
/// scale is factored out by the caller per output channel).
#[inline]
pub fn dot8_i8(q: &[i8], x: &[f32]) -> f32 {
    debug_assert_eq!(q.len(), x.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut qc = q.chunks_exact(8);
    let mut xc = x.chunks_exact(8);
    for (qw, xw) in (&mut qc).zip(&mut xc) {
        acc0 += qw[0] as f32 * xw[0] + qw[4] as f32 * xw[4];
        acc1 += qw[1] as f32 * xw[1] + qw[5] as f32 * xw[5];
        acc2 += qw[2] as f32 * xw[2] + qw[6] as f32 * xw[6];
        acc3 += qw[3] as f32 * xw[3] + qw[7] as f32 * xw[7];
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    for (a, b) in qc.remainder().iter().zip(xc.remainder()) {
        acc += *a as f32 * b;
    }
    acc
}

/// Fully-connected layer with native int8 weights: `y = scale * (x @ Q^T) + b`,
/// per-output-channel symmetric scales. Mirrors `freq_lm::Int8Mat`.
#[derive(Clone, Debug)]
pub struct Int8Linear {
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl Int8Linear {
    pub fn forward(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        assert_eq!(x.len(), rows * self.in_dim);
        assert_eq!(out.len(), rows * self.out_dim);
        for r in 0..rows {
            let xr = &x[r * self.in_dim..(r + 1) * self.in_dim];
            for oc in 0..self.out_dim {
                let wr = &self.q[oc * self.in_dim..(oc + 1) * self.in_dim];
                out[r * self.out_dim + oc] = self.bias.as_ref().map_or(0.0, |b| b[oc])
                    + self.scale[oc] * dot8_i8(wr, xr);
            }
        }
    }
}

/// RMSNorm over the last dimension: `w * x * rsqrt(mean(x^2) + eps)`.
#[derive(Clone, Debug)]
pub struct RmsNorm {
    pub weight: Vec<f32>,
    pub eps: f32,
}

impl RmsNorm {
    pub fn new(weight: Vec<f32>, eps: f32) -> Self {
        Self { weight, eps }
    }

    pub fn dim(&self) -> usize {
        self.weight.len()
    }

    /// In-place normalization of every row of length `weight.len()`.
    pub fn forward(&self, x: &mut [f32]) {
        let d = self.weight.len();
        assert_eq!(x.len() % d, 0);
        for row in x.chunks_mut(d) {
            let mut mean_sq = 0.0f32;
            for v in row.iter() {
                mean_sq += v * v;
            }
            mean_sq /= d as f32;
            let inv = 1.0 / (mean_sq + self.eps).sqrt();
            for (j, v) in row.iter_mut().enumerate() {
                *v = *v * inv * self.weight[j];
            }
        }
    }
}

/// Causal depthwise 1-D convolution with a fixed `K-1` streaming buffer.
#[derive(Clone, Debug)]
pub struct CausalDepthwiseConv1d {
    pub weight: Vec<f32>, // [channels, kernel]
    pub bias: Vec<f32>,   // [channels]
    pub channels: usize,
    pub kernel: usize,
}

impl CausalDepthwiseConv1d {
    pub fn new(weight: Vec<f32>, bias: Vec<f32>, channels: usize, kernel: usize) -> Self {
        assert_eq!(weight.len(), channels * kernel);
        assert_eq!(bias.len(), channels);
        Self {
            weight,
            bias,
            channels,
            kernel,
        }
    }

    pub fn buffer_len(&self) -> usize {
        self.kernel - 1
    }

    /// `x`: `[B, T, C]`, `buf`: `[B, C, K-1]` (zero if empty).
    /// Returns `(y [B, T, C], new_buf [B, C, K-1])`.
    pub fn forward(
        &self,
        x: &[f32],
        batch: usize,
        t: usize,
        buf: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let c = self.channels;
        let k = self.kernel;
        let bl = self.buffer_len();
        assert_eq!(x.len(), batch * t * c);
        assert_eq!(buf.len(), batch * c * bl);
        let mut y = vec![0.0f32; batch * t * c];
        let mut new_buf = vec![0.0f32; batch * c * bl];
        for bi in 0..batch {
            for ch in 0..c {
                let w = &self.weight[ch * k..(ch + 1) * k];
                let bias = self.bias[ch];
                // u[m], m in 0..bl+t: history then the current sequence.
                let get_u = |m: usize| -> f32 {
                    if m < bl {
                        buf[(bi * c + ch) * bl + m]
                    } else {
                        x[(bi * t + (m - bl)) * c + ch]
                    }
                };
                for ti in 0..t {
                    let mut acc = bias;
                    for j in 0..k {
                        acc += w[j] * get_u(ti + j);
                    }
                    y[(bi * t + ti) * c + ch] = acc;
                }
                for m in 0..bl {
                    new_buf[(bi * c + ch) * bl + m] = get_u(t + m);
                }
            }
        }
        (y, new_buf)
    }
}

/// Token embedding table `[vocab, dim]`.
#[derive(Clone, Debug)]
pub struct Embedding {
    pub weight: Vec<f32>,
    pub vocab: usize,
    pub dim: usize,
}

impl Embedding {
    pub fn new(weight: Vec<f32>, vocab: usize, dim: usize) -> Self {
        assert_eq!(weight.len(), vocab * dim);
        Self { weight, vocab, dim }
    }

    /// `idx`: `[rows]` token ids -> `[rows, dim]`.
    pub fn forward(&self, idx: &[usize], rows: usize) -> Vec<f32> {
        assert_eq!(idx.len(), rows);
        let mut out = vec![0.0f32; rows * self.dim];
        for r in 0..rows {
            let id = idx[r];
            assert!(id < self.vocab, "token id {id} >= vocab {}", self.vocab);
            out[r * self.dim..(r + 1) * self.dim]
                .copy_from_slice(&self.weight[id * self.dim..(id + 1) * self.dim]);
        }
        out
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Snake activation `x + sin(beta*x)^2 / beta` (optional in the mixer;
/// the reference export uses Identity instead).
#[inline]
pub fn snake(x: f32, beta: f32) -> f32 {
    let s = (beta * x).sin();
    x + s * s / beta
}

/// Error function (Abramowitz & Stegun 7.1.26, |err| < 1.5e-7).
pub fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let p = 0.327_591_1f32;
    let t = 1.0 / (1.0 + p * x);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_74
                + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-x * x).exp())
}

/// Exact (erf-based) GELU, matching `torch.nn.functional.gelu`.
#[inline]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot8_matches_scalar() {
        let mut st = 0x1234_5678u64;
        let mut uni = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 11) as f32) / ((1u64 << 53) as f32) * 2.0 - 1.0
        };
        for n in [0usize, 1, 7, 8, 9, 16, 31, 128, 1000] {
            let a: Vec<f32> = (0..n).map(|_| uni()).collect();
            let b: Vec<f32> = (0..n).map(|_| uni()).collect();
            let expect: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let got = dot8(&a, &b);
            assert!(got.is_finite(), "n={n} got {got}");
            assert!((got - expect).abs() < 1e-3 * (1.0 + expect.abs()), "n={n} got {got} want {expect}");
        }
    }

    #[test]
    fn dot8_i8_matches_scalar() {
        let q: Vec<i8> = (0..37).map(|i| (i % 7) as i8 - 3).collect();
        let x: Vec<f32> = (0..37).map(|i| i as f32 * 0.1 - 1.0).collect();
        let expect: f32 = q.iter().zip(&x).map(|(a, b)| *a as f32 * b).sum();
        assert!((dot8_i8(&q, &x) - expect).abs() < 1e-4);
    }
}
