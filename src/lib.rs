//! fixstate-infer: standalone CPU inference for FixState (.hlgbin) models.
//!
//! Vendored (CPU-only) snapshot of the inference-relevant modules of
//! `hlg-core-rs`: the CoupledDelta fixed-size-state mixer, the HLG block /
//! sequence model, `HLGLM` / `FreqLM` / `MultFreeLM` forward + greedy
//! generation, the HLGBIN1 checkpoint format, and the BPE tokenizer.
//! No training, backward, optimizer, or GPU (wgpu) code is included.
//!
//! ```text
//! idx -> Embedding -> HLG blocks (RMSNorm -> CoupledDelta mixer -> +res,
//!                                  RMSNorm -> FFN -> +res)
//!     -> RMSNorm -> Linear(d_model, vocab)
//! ```
//!
//! The mixer state is `[H, d_h, d_h]` recurrent + `[3*d_model, K-1]` conv
//! history per layer: fixed size, independent of sequence length (no KV cache).

pub mod binfmt;
pub mod cpu;
pub mod freq_lm;
pub mod lm;
pub mod model;
pub mod multfree;
pub mod nn;
pub mod tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub b: usize,
    pub h: usize,
    pub t: usize,
    pub d: usize,
}

impl Shape {
    pub fn new(b: usize, h: usize, t: usize, d: usize) -> Self {
        Self { b, h, t, d }
    }
}

fn validate(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    initial_state: Option<&[f32]>,
    shape: Shape,
) {
    let bhtd = shape.b * shape.h * shape.t * shape.d;
    let bht = shape.b * shape.h * shape.t;
    let bhd = shape.b * shape.h * shape.d * shape.d;
    assert_eq!(q.len(), bhtd, "q must have B*H*T*D elements");
    assert_eq!(k.len(), bhtd, "k must have B*H*T*D elements");
    assert_eq!(v.len(), bhtd, "v must have B*H*T*D elements");
    assert_eq!(a.len(), bht, "a must have B*H*T elements");
    assert_eq!(b.len(), bht, "b must have B*H*T elements");
    if let Some(s) = initial_state {
        assert_eq!(s.len(), bhd, "initial_state must have B*H*D*D elements");
    }
}

/// Chunked WY kernel on the CPU (exact closed form of the scan).
///
/// `q, k, v`: `[B, H, T, d]` row-major; `a, b`: `[B, H, T]`; `initial_state`:
/// optional `[B, H, d, d]`. Returns `(out [B,H,T,d], state [B,H,d,d])`.
pub fn wy_chunked(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    initial_state: Option<&[f32]>,
    chunk_size: usize,
    shape: Shape,
) -> (Vec<f32>, Vec<f32>) {
    validate(q, k, v, a, b, initial_state, shape);
    cpu::chunked(q, k, v, a, b, initial_state, chunk_size, shape)
}

/// Sequential scan on the CPU (ground truth for cross-checks).
pub fn wy_scan(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    initial_state: Option<&[f32]>,
    shape: Shape,
) -> (Vec<f32>, Vec<f32>) {
    validate(q, k, v, a, b, initial_state, shape);
    cpu::scan(q, k, v, a, b, initial_state, shape)
}
