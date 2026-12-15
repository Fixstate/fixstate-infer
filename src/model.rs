//! HLG block + sequence model inference (causal), ported from
//! the reference block/model modules.
//!
//! ```text
//! x -> RMSNorm -> CoupledDelta mixer -> + residual
//!   -> RMSNorm -> FFN -> + residual
//! ```
//!
//! The only stateful part is the mixer: the fixed-size `d_h x d_h` recurrent
//! matrix per head plus the fixed `K-1` depthwise-conv history. The total state
//! size is independent of the sequence length `T`.

use std::collections::HashMap;

use crate::nn::{gelu, sigmoid, CausalDepthwiseConv1d, Linear, RmsNorm};
use crate::{wy_chunked, wy_scan, Shape};

/// Streaming state of one mixer/block (recurrent + conv history).
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledDeltaState {
    /// `[B, H, d_h, d_h]`
    pub recurrent: Vec<f32>,
    /// `[B, 3*d_model, K-1]`
    pub conv: Vec<f32>,
}

impl CoupledDeltaState {
    pub fn numel(&self) -> usize {
        self.recurrent.len() + self.conv.len()
    }
}

/// In-place L2 normalization of every `dim`-sized row.
fn l2_normalize_rows(x: &mut [f32], dim: usize) {
    for row in x.chunks_mut(dim) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        for v in row.iter_mut() {
            *v /= norm;
        }
    }
}

/// Model hyper-parameters.
#[derive(Clone, Copy, Debug)]
pub struct ModelConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub conv_kernel: usize,
    pub ffn_mult: usize,
    pub chunk_size: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            d_model: 32,
            n_heads: 4,
            n_layers: 2,
            conv_kernel: 4,
            ffn_mult: 2,
            chunk_size: 16,
        }
    }
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Fixed-size streaming state elements for `batch` (independent of `T`):
    /// per layer `[H, dh, dh]` recurrent + `[3*d_model, K-1]` conv history.
    pub fn state_numel(&self, batch: usize) -> usize {
        let dh = self.head_dim();
        self.n_layers
            * batch
            * (self.n_heads * dh * dh + 3 * self.d_model * self.conv_kernel.saturating_sub(1))
    }

    /// Derive the architecture from an exported state dict; `chunk_size` is
    /// not stored in the weights and must be supplied.
    pub fn from_weights(w: &WeightMap, chunk_size: usize) -> Self {
        let shape = |name: &str| -> Vec<usize> {
            w.get(name)
                .unwrap_or_else(|| panic!("missing tensor {name:?}"))
                .0
                .clone()
        };
        let d_model = shape("blocks.0.norm1.weight")[0];
        let n_heads = shape("blocks.0.mixer.gate.weight")[0] / 2;
        let conv_kernel = shape("blocks.0.mixer.conv.conv.weight")[2];
        let ffn_mult = shape("blocks.0.ffn.fc1.weight")[0] / d_model;
        Self {
            d_model,
            n_heads,
            n_layers: w.num_blocks(),
            conv_kernel,
            ffn_mult,
            chunk_size,
        }
    }
}

/// Named tensors loaded from a JSON export (`{"weights": {...}, "shapes": {...}}`).
#[derive(Clone, Debug, Default)]
pub struct WeightMap {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl WeightMap {
    /// Build from an in-memory tensor map (used by the HLGBIN loader).
    pub fn from_map(tensors: HashMap<String, (Vec<usize>, Vec<f32>)>) -> Self {
        Self { tensors }
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("invalid json: {e}"))?;
        let weights = root
            .get("weights")
            .and_then(|w| w.as_object())
            .ok_or("missing 'weights' object")?;
        let shapes = root.get("shapes").and_then(|s| s.as_object());
        let mut tensors = HashMap::new();
        for (name, val) in weights {
            let arr = val.as_array().ok_or_else(|| format!("{name}: not an array"))?;
            let data: Vec<f32> = arr
                .iter()
                .map(|v| v.as_f64().map(|f| f as f32).ok_or_else(|| format!("{name}: bad number")))
                .collect::<Result<_, _>>()?;
            let shape: Vec<usize> = shapes
                .and_then(|s| s.get(name))
                .and_then(|s| s.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_u64().map(|u| u as usize)).collect())
                .unwrap_or_default();
            let expected: usize = shape.iter().product::<usize>().max(1);
            if !shape.is_empty() && expected != data.len() {
                return Err(format!(
                    "{name}: shape {shape:?} implies {expected} elements, got {}",
                    data.len()
                ));
            }
            tensors.insert(name.clone(), (shape, data));
        }
        Ok(Self { tensors })
    }

    pub fn get(&self, name: &str) -> Option<&(Vec<usize>, Vec<f32>)> {
        self.tensors.get(name)
    }

    /// Tensor names present in the map (unsorted).
    pub fn keys(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Alias for [`Self::keys`].
    pub fn names(&self) -> Vec<String> {
        self.keys()
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Total number of scalar elements across all tensors.
    pub fn total_params(&self) -> usize {
        self.tensors.values().map(|(_, d)| d.len()).sum()
    }

    /// Number of `blocks.N.*` layers found in the state dict.
    pub fn num_blocks(&self) -> usize {
        let mut n = 0;
        for name in self.tensors.keys() {
            if let Some(rest) = name.strip_prefix("blocks.") {
                if let Some(idx) = rest.split('.').next() {
                    if let Ok(i) = idx.parse::<usize>() {
                        n = n.max(i + 1);
                    }
                }
            }
        }
        n
    }

    fn tensor(&self, name: &str) -> &[f32] {
        &self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor {name:?}"))
            .1
    }

    /// View of the tensors under `prefix`, with the prefix stripped.
    pub fn prefixed(&self, prefix: &str) -> WeightMap {
        let mut tensors = HashMap::new();
        for (name, val) in &self.tensors {
            if let Some(rest) = name.strip_prefix(prefix) {
                tensors.insert(rest.to_string(), val.clone());
            }
        }
        WeightMap { tensors }
    }
}

/// qkv projection + causal depthwise conv + CoupledDelta kernel.
pub struct CoupledDeltaMixer {
    pub qkv: Linear,
    pub conv: CausalDepthwiseConv1d,
    pub gate: Linear,
    pub o_norm: RmsNorm,
    pub out: Linear,
    pub n_heads: usize,
    pub dh: usize,
    pub d_model: usize,
    pub chunk_size: usize,
}

type OperatorFn<'a> =
    &'a mut dyn FnMut(&[f32], &[f32], &[f32], &[f32], &[f32], Option<&[f32]>) -> (Vec<f32>, Vec<f32>);

impl CoupledDeltaMixer {
    pub fn init_state(&self, batch: usize) -> CoupledDeltaState {
        CoupledDeltaState {
            recurrent: vec![0.0; batch * self.n_heads * self.dh * self.dh],
            conv: vec![0.0; batch * 3 * self.d_model * self.conv.buffer_len()],
        }
    }

    /// Process `x [B, T, D]`, carrying `state`. `op` is the CoupledDelta kernel
    /// (CPU or GPU).
    pub fn forward_chunk(
        &self,
        x: &[f32],
        batch: usize,
        t: usize,
        state: Option<&CoupledDeltaState>,
        op: OperatorFn<'_>,
    ) -> (Vec<f32>, CoupledDeltaState) {
        let dm = self.d_model;
        let h = self.n_heads;
        let dh = self.dh;
        let bt = batch * t;
        assert_eq!(x.len(), bt * dm);

        // qkv projection + causal depthwise conv.
        let mut proj = vec![0.0f32; bt * 3 * dm];
        self.qkv.forward(x, bt, &mut proj);
        let zeros_conv = vec![0.0f32; batch * 3 * dm * self.conv.buffer_len()];
        let conv_in = state.map(|s| s.conv.as_slice()).unwrap_or(&zeros_conv);
        let (proj, new_conv) = self.conv.forward(&proj, batch, t, conv_in);

        // Split q/k/v, reshape to [B, H, T, dh].
        let mut q = vec![0.0f32; bt * dm];
        let mut k = vec![0.0f32; bt * dm];
        let mut v = vec![0.0f32; bt * dm];
        for bi in 0..batch {
            for ti in 0..t {
                let row3 = (bi * t + ti) * 3 * dm;
                for hh in 0..h {
                    let c = hh * dh;
                    let dst = ((bi * h + hh) * t + ti) * dh;
                    for j in 0..dh {
                        q[dst + j] = proj[row3 + c + j];
                        k[dst + j] = proj[row3 + dm + c + j];
                        v[dst + j] = proj[row3 + 2 * dm + c + j];
                    }
                }
            }
        }
        // L2-normalize q/k over the head dim.
        l2_normalize_rows(&mut q, dh);
        l2_normalize_rows(&mut k, dh);

        // Gates: a = sigmoid(-z_a), b = sigmoid(z_b), laid out [B, H, T].
        let mut gates = vec![0.0f32; bt * 2 * h];
        self.gate.forward(x, bt, &mut gates);
        let mut ga = vec![0.0f32; batch * h * t];
        let mut gb = vec![0.0f32; batch * h * t];
        for bi in 0..batch {
            for ti in 0..t {
                for hh in 0..h {
                    let dst = (bi * h + hh) * t + ti;
                    ga[dst] = sigmoid(-gates[(bi * t + ti) * 2 * h + hh]);
                    gb[dst] = sigmoid(gates[(bi * t + ti) * 2 * h + h + hh]);
                }
            }
        }

        // CoupledDelta kernel.
        let (mut o, s) = op(
            &q,
            &k,
            &v,
            &ga,
            &gb,
            state.map(|s| s.recurrent.as_slice()),
        );

        // Per-head RMSNorm, then back to [B, T, D] and the output projection.
        self.o_norm.forward(&mut o);
        let mut o2 = vec![0.0f32; bt * dm];
        for bi in 0..batch {
            for ti in 0..t {
                for hh in 0..h {
                    let src = ((bi * h + hh) * t + ti) * dh;
                    let dst = (bi * t + ti) * dm + hh * dh;
                    o2[dst..dst + dh].copy_from_slice(&o[src..src + dh]);
                }
            }
        }
        let mut y = vec![0.0f32; bt * dm];
        self.out.forward(&o2, bt, &mut y);
        (
            y,
            CoupledDeltaState {
                recurrent: s,
                conv: new_conv,
            },
        )
    }
}

/// Two-layer MLP with exact GELU.
pub struct FeedForward {
    pub fc1: Linear,
    pub fc2: Linear,
}

impl FeedForward {
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut hidden = vec![0.0f32; rows * self.fc1.out_dim];
        self.fc1.forward(x, rows, &mut hidden);
        for v in hidden.iter_mut() {
            *v = gelu(*v);
        }
        let mut out = vec![0.0f32; rows * self.fc2.out_dim];
        self.fc2.forward(&hidden, rows, &mut out);
        out
    }
}

/// Pre-norm residual block: mixer then FFN.
pub struct HLGBlock {
    pub norm1: RmsNorm,
    pub mixer: CoupledDeltaMixer,
    pub norm2: RmsNorm,
    pub ffn: FeedForward,
}

impl HLGBlock {
    pub fn init_state(&self, batch: usize) -> CoupledDeltaState {
        self.mixer.init_state(batch)
    }

    pub fn forward_chunk(
        &self,
        x: &[f32],
        batch: usize,
        t: usize,
        state: Option<&CoupledDeltaState>,
        op: OperatorFn<'_>,
    ) -> (Vec<f32>, CoupledDeltaState) {
        let mut xn = x.to_vec();
        self.norm1.forward(&mut xn);
        let (y, st) = self.mixer.forward_chunk(&xn, batch, t, state, op);
        let x1: Vec<f32> = x.iter().zip(&y).map(|(a, b)| a + b).collect();
        let mut xn2 = x1.clone();
        self.norm2.forward(&mut xn2);
        let f = self.ffn.forward(&xn2, batch * t);
        let x2: Vec<f32> = x1.iter().zip(&f).map(|(a, b)| a + b).collect();
        (x2, st)
    }
}

/// A stack of [`HLGBlock`]s (causal direction).
pub struct HLGSequenceModel {
    pub blocks: Vec<HLGBlock>,
    pub config: ModelConfig,
}

impl HLGSequenceModel {
    pub fn from_weights(cfg: &ModelConfig, w: &WeightMap) -> Self {
        let dm = cfg.d_model;
        let h = cfg.n_heads;
        let dh = dm / h;
        assert_eq!(dm % h, 0, "d_model must be divisible by n_heads");
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blocks.{i}");
            let norm1 = RmsNorm::new(w.tensor(&format!("{p}.norm1.weight")).to_vec(), 1e-6);
            let qkv = Linear::new(
                w.tensor(&format!("{p}.mixer.qkv.weight")).to_vec(),
                None,
                dm,
                3 * dm,
            );
            let conv = CausalDepthwiseConv1d::new(
                w.tensor(&format!("{p}.mixer.conv.conv.weight")).to_vec(),
                w.tensor(&format!("{p}.mixer.conv.conv.bias")).to_vec(),
                3 * dm,
                cfg.conv_kernel,
            );
            let gate = Linear::new(
                w.tensor(&format!("{p}.mixer.gate.weight")).to_vec(),
                Some(w.tensor(&format!("{p}.mixer.gate.bias")).to_vec()),
                dm,
                2 * h,
            );
            let o_norm = RmsNorm::new(w.tensor(&format!("{p}.mixer.o_norm.weight")).to_vec(), 1e-6);
            let out = Linear::new(
                w.tensor(&format!("{p}.mixer.out.weight")).to_vec(),
                None,
                dm,
                dm,
            );
            let mixer = CoupledDeltaMixer {
                qkv,
                conv,
                gate,
                o_norm,
                out,
                n_heads: h,
                dh,
                d_model: dm,
                chunk_size: cfg.chunk_size,
            };
            let norm2 = RmsNorm::new(w.tensor(&format!("{p}.norm2.weight")).to_vec(), 1e-6);
            let ffn = FeedForward {
                fc1: Linear::new(
                    w.tensor(&format!("{p}.ffn.fc1.weight")).to_vec(),
                    Some(w.tensor(&format!("{p}.ffn.fc1.bias")).to_vec()),
                    dm,
                    cfg.ffn_mult * dm,
                ),
                fc2: Linear::new(
                    w.tensor(&format!("{p}.ffn.fc2.weight")).to_vec(),
                    Some(w.tensor(&format!("{p}.ffn.fc2.bias")).to_vec()),
                    cfg.ffn_mult * dm,
                    dm,
                ),
            };
            blocks.push(HLGBlock {
                norm1,
                mixer,
                norm2,
                ffn,
            });
        }
        Self {
            blocks,
            config: *cfg,
        }
    }

    pub fn init_states(&self, batch: usize) -> Vec<CoupledDeltaState> {
        self.blocks.iter().map(|b| b.init_state(batch)).collect()
    }

    /// Total number of state elements for a batch (independent of `T`).
    pub fn state_numel(&self, batch: usize) -> usize {
        self.init_states(batch).iter().map(|s| s.numel()).sum()
    }

    /// Run `x [B, T, D]` through the stack with the CPU kernel.
    pub fn forward(
        &self,
        x: &[f32],
        batch: usize,
        t: usize,
        states: Option<&[CoupledDeltaState]>,
    ) -> (Vec<f32>, Vec<CoupledDeltaState>) {
        let (b, h, dh, chunk) = (
            batch,
            self.config.n_heads,
            self.config.d_model / self.config.n_heads,
            self.config.chunk_size,
        );
        if t == 1 {
            // Single-token step: the sequential scan is exact and avoids
            // padding a full chunk (padded work dominates at T=1).
            let mut op = |q: &[f32],
                          k: &[f32],
                          v: &[f32],
                          a: &[f32],
                          bb: &[f32],
                          s0: Option<&[f32]>| {
                wy_scan(q, k, v, a, bb, s0, Shape::new(b, h, t, dh))
            };
            return self.forward_with(x, batch, t, states, &mut op);
        }
        let mut op = |q: &[f32],
                      k: &[f32],
                      v: &[f32],
                      a: &[f32],
                      bb: &[f32],
                      s0: Option<&[f32]>| {
            wy_chunked(q, k, v, a, bb, s0, chunk, Shape::new(b, h, t, dh))
        };
        self.forward_with(x, batch, t, states, &mut op)
    }

    fn forward_with(
        &self,
        x: &[f32],
        batch: usize,
        t: usize,
        states: Option<&[CoupledDeltaState]>,
        op: OperatorFn<'_>,
    ) -> (Vec<f32>, Vec<CoupledDeltaState>) {
        let mut cur = x.to_vec();
        let mut new_states = Vec::with_capacity(self.blocks.len());
        for (i, blk) in self.blocks.iter().enumerate() {
            let st = states.map(|s| &s[i]);
            let (y, st) = blk.forward_chunk(&cur, batch, t, st, op);
            cur = y;
            new_states.push(st);
        }
        (cur, new_states)
    }
}
