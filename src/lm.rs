//! `HLGLM`: HLG sequence model + tied LM head, and greedy generation.
//!
//! Port of the reference `HLGLM`:
//!
//! ```text
//! idx -> Embedding -> HLGSequenceModel (causal) -> RMSNorm -> Linear(d_model, vocab)
//! ```

use crate::nn::{Embedding, Linear, RmsNorm};
use crate::model::{CoupledDeltaState, HLGSequenceModel, ModelConfig, WeightMap};

/// Small causal LM over the HLG sequence model.
pub struct HLGLM {
    pub tok: Embedding,
    pub seq: HLGSequenceModel,
    pub norm: RmsNorm,
    /// LM head; tied to `tok.weight` unless the export carries a separate one.
    pub head: Linear,
    pub vocab: usize,
    pub d_model: usize,
    pub chunk_size: usize,
}

impl HLGLM {
    /// Build from an exported state dict (`tok.weight`, `seq.blocks.*`,
    /// `norm.weight`, `head.weight`). `chunk_size` is not stored in the weights.
    pub fn from_weights(w: &WeightMap, chunk_size: usize) -> Self {
        let seq_w = w.prefixed("seq.");
        let cfg = ModelConfig::from_weights(&seq_w, chunk_size);
        let d_model = cfg.d_model;
        let tok_shape = w
            .get("tok.weight")
            .expect("tok.weight")
            .0
            .clone();
        let vocab = tok_shape[0];
        let tok_weight = w.get("tok.weight").unwrap().1.clone();
        let tok = Embedding::new(tok_weight.clone(), vocab, d_model);
        // Tied head: reuse the embedding matrix unless an explicit head exists.
        // TrainLM HLGBIN checkpoints also carry an untied `head.bias`.
        let head_weight = w
            .get("head.weight")
            .map(|(_, d)| d.clone())
            .unwrap_or_else(|| tok_weight.clone());
        let head_bias = w.get("head.bias").map(|(_, d)| d.clone());
        let head = Linear::new(head_weight, head_bias, d_model, vocab);
        let norm = RmsNorm::new(w.get("norm.weight").expect("norm.weight").1.clone(), 1e-6);
        let seq = HLGSequenceModel::from_weights(&cfg, &seq_w);
        Self {
            tok,
            seq,
            norm,
            head,
            vocab,
            d_model,
            chunk_size,
        }
    }

    /// Forward `idx [B, T]` -> logits `[B*T, vocab]` (+ per-block states).
    pub fn forward(
        &self,
        idx: &[usize],
        batch: usize,
        t: usize,
        states: Option<&[CoupledDeltaState]>,
    ) -> (Vec<f32>, Vec<CoupledDeltaState>) {
        let x = self.tok.forward(idx, batch * t);
        let (h, st) = self.seq.forward(&x, batch, t, states);
        let mut hn = h;
        self.norm.forward(&mut hn);
        let mut logits = vec![0.0f32; batch * t * self.vocab];
        self.head.forward(&hn, batch * t, &mut logits);
        (logits, st)
    }

    /// Total state elements for a batch (independent of `T`).
    pub fn state_numel(&self, batch: usize) -> usize {
        self.seq.state_numel(batch)
    }

    /// Greedy generation, incremental: the prompt is prefilled once, then each
    /// new token is fed back with the carried state (`T = 1` steps).
    ///
    /// Returns the full sequence: prompt followed by `max_new_tokens` tokens.
    pub fn generate(&self, prompt_ids: &[usize], max_new_tokens: usize) -> Vec<usize> {
        let mut ids = prompt_ids.to_vec();
        if max_new_tokens == 0 || ids.is_empty() {
            return ids;
        }
        let (logits, mut states) = self.forward(&ids, 1, ids.len(), None);
        let mut next = argmax(&logits[(ids.len() - 1) * self.vocab..ids.len() * self.vocab]);
        ids.push(next);
        for _ in 1..max_new_tokens {
            let (logits, st) = self.forward(&[next], 1, 1, Some(&states));
            states = st;
            next = argmax(&logits[..self.vocab]);
            ids.push(next);
        }
        ids
    }

    /// Sampled generation, incremental: same state-carrying path as
    /// [`Self::generate`], with [`sample_next_token`] replacing argmax.
    ///
    /// When `params` is greedy (temperature == 0 / non-positive, or
    /// top-k == 1) this delegates to [`Self::generate`], so greedy output
    /// is bit-identical to before. Otherwise a fresh RNG is seeded from
    /// `params.seed` on every call, so a fixed seed reproduces the same
    /// sequence.
    ///
    /// Returns the full sequence: prompt followed by `max_new_tokens` tokens.
    pub fn generate_sampled(
        &self,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        params: &SamplingParams,
    ) -> Vec<usize> {
        if params.is_greedy() {
            return self.generate(prompt_ids, max_new_tokens);
        }
        let mut ids = prompt_ids.to_vec();
        if max_new_tokens == 0 || ids.is_empty() {
            return ids;
        }
        let mut rng = SplitMix64::new(params.seed);
        let (logits, mut states) = self.forward(&ids, 1, ids.len(), None);
        let mut next = sample_next_token(
            &logits[(ids.len() - 1) * self.vocab..ids.len() * self.vocab],
            params,
            &mut rng,
        );
        ids.push(next);
        for _ in 1..max_new_tokens {
            let (logits, st) = self.forward(&[next], 1, 1, Some(&states));
            states = st;
            next = sample_next_token(&logits[..self.vocab], params, &mut rng);
            ids.push(next);
        }
        ids
    }

    /// Forward-only logits, mirroring `TrainLM::forward_logits` in train.rs:
    /// `idx [B, T]` -> logits `[B*T, vocab]` (no state returned).
    pub fn forward_logits(&self, idx: &[usize], batch: usize, t: usize) -> Vec<f32> {
        self.forward(idx, batch, t, None).0
    }

    /// Architecture / checkpoint metadata for this loaded model.
    pub fn info(&self) -> ModelInfo {
        self.info_with_meta(serde_json::Value::Null)
    }

    pub fn info_with_meta(&self, meta: serde_json::Value) -> ModelInfo {
        let cfg = self.seq.config;
        let mut total_params = self.tok.weight.len()
            + self.head.w.len()
            + self.head.bias.as_ref().map_or(0, |b| b.len())
            + self.norm.weight.len();
        for b in &self.seq.blocks {
            total_params += b.norm1.weight.len()
                + b.mixer.qkv.w.len()
                + b.mixer.conv.weight.len()
                + b.mixer.conv.bias.len()
                + b.mixer.gate.w.len()
                + b.mixer.gate.bias.as_ref().map_or(0, |v| v.len())
                + b.mixer.o_norm.weight.len()
                + b.mixer.out.w.len()
                + b.norm2.weight.len()
                + b.ffn.fc1.w.len()
                + b.ffn.fc1.bias.as_ref().map_or(0, |v| v.len())
                + b.ffn.fc2.w.len()
                + b.ffn.fc2.bias.as_ref().map_or(0, |v| v.len());
        }
        ModelInfo {
            vocab: self.vocab,
            d_model: self.d_model,
            n_heads: cfg.n_heads,
            n_layers: cfg.n_layers,
            conv_kernel: cfg.conv_kernel,
            ffn_mult: cfg.ffn_mult,
            head_dim: cfg.head_dim(),
            chunk_size: self.chunk_size,
            num_tensors: 0,
            total_params,
            state_numel_batch1: self.state_numel(1),
            meta,
        }
    }

    /// Build from HLGBIN / TrainLM tensor names (`emb.weight`, `blocks.*`,
    /// `norm.weight`, `head.weight`/`head.bias`), as written by
    /// `TrainLM::save_hlgbin`. Falls back to [`Self::from_weights`] naming
    /// (`tok.weight`, `seq.blocks.*`) when that is what the map carries.
    /// `chunk_size` is taken from `meta.config.chunk_size` when present,
    /// otherwise 16 (the checkpoint default used by the reference runs).
    pub fn from_hlgbin_weights(w: &WeightMap, meta: Option<&serde_json::Value>) -> Self {
        let chunk = chunk_size_from_meta(meta, 16);
        let normalized = normalize_checkpoint_weights(w);
        Self::from_weights(&normalized, chunk)
    }

    /// Alias for [`Self::from_hlgbin_weights`].
    pub fn from_checkpoint_weights(w: &WeightMap, meta: Option<&serde_json::Value>) -> Self {
        Self::from_hlgbin_weights(w, meta)
    }

    /// Load a `.hlgbin` checkpoint (TrainLM naming, optional
    /// `meta.config.chunk_size`). Equivalent to
    /// `binfmt::load_binary_file` + [`Self::from_hlgbin_weights`].
    pub fn load_hlgbin(path: &str) -> Result<Self, String> {
        let (w, meta) = crate::binfmt::load_binary_file(path)?;
        Ok(Self::from_hlgbin_weights(&w, Some(&meta)))
    }

    /// `&Path` convenience wrapper for [`Self::load_hlgbin`].
    pub fn load_hlgbin_path(path: &std::path::Path) -> Result<Self, String> {
        Self::load_hlgbin(&path.to_string_lossy())
    }

    /// Alias for [`Self::load_hlgbin`].
    pub fn load_checkpoint(path: &str) -> Result<Self, String> {
        Self::load_hlgbin(path)
    }

    /// Load a `.hlgbin` checkpoint together with its header meta JSON.
    pub fn load_hlgbin_with_meta(path: &str) -> Result<(Self, serde_json::Value), String> {
        let (w, meta) = crate::binfmt::load_binary_file(path)?;
        Ok((Self::from_hlgbin_weights(&w, Some(&meta)), meta))
    }

    /// Greedy generation without incremental state: the whole sequence is
    /// re-run at every step. Slower, used as a correctness reference.
    pub fn generate_full(&self, prompt_ids: &[usize], max_new_tokens: usize) -> Vec<usize> {
        let mut ids = prompt_ids.to_vec();
        for _ in 0..max_new_tokens {
            if ids.is_empty() {
                break;
            }
            let (logits, _) = self.forward(&ids, 1, ids.len(), None);
            let next = argmax(&logits[(ids.len() - 1) * self.vocab..ids.len() * self.vocab]);
            ids.push(next);
        }
        ids
    }
}

/// Options for sampled generation (see [`HLGLM::generate_sampled`] and
/// [`sample_next_token`]).
///
/// * `temperature`: logits are divided by this before the softmax.
///   `0.0` (or any non-positive / non-finite value) means greedy decoding.
/// * `top_k`: keep only the `top_k` highest-logit tokens before sampling;
///   `0` disables truncation (whole vocabulary). `top_k == 1` is greedy.
/// * `top_p`: nucleus-sampling threshold in `(0.0, 1.0]`; `>= 1.0` (or a
///   non-positive / NaN value) disables nucleus truncation.
/// * `seed`: seed for the per-call [`SplitMix64`] RNG. Ignored when greedy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    /// Greedy defaults: temperature 0, no top-k/top-p truncation, seed 0.
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        }
    }
}

impl SamplingParams {
    /// Greedy parameters (identical to `Default`).
    pub fn greedy() -> Self {
        Self::default()
    }

    /// Whether these parameters decode greedily (argmax), i.e. sampling is
    /// off: true when `temperature <= 0` (or non-finite) or `top_k == 1`.
    pub fn is_greedy(&self) -> bool {
        self.top_k == 1 || !self.temperature.is_finite() || self.temperature <= 0.0
    }
}

/// Tiny deterministic PRNG (SplitMix64), implemented inline so sampling
/// needs no extra dependencies.
///
/// `next_u64` is pure integer arithmetic, so the same seed yields the same
/// sequence on every platform. Not suitable for cryptographic use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_4764_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Next float in `[0, 1)`, built from the top 24 bits of `next_u64`.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// Pick the next token from one position's `logits` (e.g. a row of
/// [`HLGLM::forward_logits`]) according to `params`, drawing from `rng`.
///
/// Greedy parameters return the argmax without touching `rng`. Otherwise:
/// keep the top-`top_k` tokens by logit, scale by temperature, take the
/// softmax, truncate to the nucleus (`top_p`, at least the top token), and
/// draw one token proportionally to the renormalized probabilities.
pub fn sample_next_token(logits: &[f32], params: &SamplingParams, rng: &mut SplitMix64) -> usize {
    use std::cmp::Ordering;
    assert!(!logits.is_empty(), "logits must not be empty");
    if params.is_greedy() {
        return argmax(logits);
    }
    let vocab = logits.len();
    let keep_k = if params.top_k == 0 {
        vocab
    } else {
        params.top_k.min(vocab)
    };
    // Descending logit order; ascending index breaks ties deterministically.
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    order.truncate(keep_k);

    let scaled: Vec<f32> = order
        .iter()
        .map(|&i| logits[i] / params.temperature)
        .collect();
    let max = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = scaled.iter().map(|&v| (v - max).exp()).collect();
    let total: f32 = probs.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return order[0];
    }
    for p in &mut probs {
        *p /= total;
    }

    // Nucleus (top-p) truncation over the descending-probability prefix.
    if params.top_p.is_finite() && params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cumulative = 0.0f32;
        let mut keep = probs.len();
        for (i, &p) in probs.iter().enumerate() {
            cumulative += p;
            if cumulative >= params.top_p {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
        order.truncate(keep);
    }

    let kept_total: f32 = probs.iter().sum();
    if kept_total <= 0.0 || !kept_total.is_finite() {
        return order[0];
    }
    let mut u = rng.next_f32() * kept_total;
    for (i, &p) in probs.iter().enumerate() {
        if u < p {
            return order[i];
        }
        u -= p;
    }
    // Rounding can strand `u` past the last bucket; fall back to it.
    order[order.len() - 1]
}

/// Architecture metadata derivable from a checkpoint header / weight map.
#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub vocab: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub conv_kernel: usize,
    pub ffn_mult: usize,
    pub head_dim: usize,
    pub chunk_size: usize,
    pub num_tensors: usize,
    pub total_params: usize,
    /// Fixed-size streaming state elements for batch=1 (independent of `T`).
    pub state_numel_batch1: usize,
    pub meta: serde_json::Value,
}

impl ModelInfo {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "vocab": self.vocab,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "conv_kernel": self.conv_kernel,
            "ffn_mult": self.ffn_mult,
            "head_dim": self.head_dim,
            "chunk_size": self.chunk_size,
            "num_tensors": self.num_tensors,
            "total_params": self.total_params,
            "state_numel_batch1": self.state_numel_batch1,
            "meta": self.meta,
        })
    }
}

/// Translate TrainLM HLGBIN tensor names to the names [`HLGLM::from_weights`]
/// expects: `emb.weight -> tok.weight`, `blocks.N.* -> seq.blocks.N.*`.
/// HLGLM-format maps (`tok.weight`, `seq.blocks.*`) and unrelated keys pass
/// through unchanged. This is the translation previously open-coded in
/// `examples/bench_context.rs` / `agent_runtime::load_lm`.
pub fn normalize_checkpoint_weights(w: &WeightMap) -> WeightMap {
    use std::collections::HashMap;
    let mut map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    for name in w.keys() {
        let v = w.get(&name).unwrap().clone();
        let dst = if name == "emb.weight" {
            "tok.weight".to_string()
        } else if let Some(rest) = name.strip_prefix("blocks.") {
            format!("seq.blocks.{rest}")
        } else {
            name.clone()
        };
        map.insert(dst, v);
    }
    WeightMap::from_map(map)
}

/// Alias for [`normalize_checkpoint_weights`].
pub fn normalize_trainlm_weights(w: &WeightMap) -> WeightMap {
    normalize_checkpoint_weights(w)
}

pub fn chunk_size_from_meta(meta: Option<&serde_json::Value>, default: usize) -> usize {
    let Some(meta) = meta else { return default };
    meta.get("config")
        .and_then(|c| c.get("chunk_size"))
        .and_then(|v| v.as_u64())
        .or_else(|| meta.get("chunk_size").and_then(|v| v.as_u64()))
        .map(|v| v as usize)
        .filter(|v| *v > 0)
        .unwrap_or(default)
}

fn shape_of<'a>(shapes: &dyn Fn(&str) -> Option<&'a [usize]>, names: &[&str]) -> Option<&'a [usize]> {
    names.iter().find_map(|n| shapes(n))
}

/// Derive [`ModelInfo`] from loaded weights (either naming scheme).
pub fn info_from_weights(w: &WeightMap, meta: Option<&serde_json::Value>) -> ModelInfo {
    let normalized = normalize_checkpoint_weights(w);
    let seq_w = normalized.prefixed("seq.");
    let chunk = chunk_size_from_meta(meta, 16);
    let cfg = if seq_w.get("blocks.0.norm1.weight").is_some() {
        Some(ModelConfig::from_weights(&seq_w, chunk))
    } else {
        None
    };
    let get = |n: &str| normalized.get(n).map(|(s, _)| s.as_slice());
    let vocab = shape_of(&get, &["tok.weight", "emb.weight", "head.weight"])
        .and_then(|s| s.first().copied())
        .unwrap_or(0);
    let (d_model, n_heads, conv_kernel, ffn_mult, n_layers) = match cfg {
        Some(c) => (c.d_model, c.n_heads, c.conv_kernel, c.ffn_mult, c.n_layers),
        None => (0, 0, 0, 0, normalized.num_blocks()),
    };
    let head_dim = if n_heads > 0 { d_model / n_heads } else { 0 };
    let state_numel_batch1 = if n_heads > 0 {
        ModelConfig {
            d_model,
            n_heads,
            n_layers,
            conv_kernel,
            ffn_mult,
            chunk_size: chunk,
        }
        .state_numel(1)
    } else {
        0
    };
    ModelInfo {
        vocab,
        d_model,
        n_heads,
        n_layers,
        conv_kernel,
        ffn_mult,
        head_dim,
        chunk_size: chunk,
        num_tensors: normalized.len(),
        total_params: normalized.total_params(),
        state_numel_batch1,
        meta: meta.cloned().unwrap_or(serde_json::Value::Null),
    }
}

/// Derive [`ModelInfo`] from an HLGBIN header alone (payload not decoded).
pub fn info_from_header(header: &crate::binfmt::Header) -> ModelInfo {
    let get = |n: &str| header.shape(n);
    let vocab = shape_of(&get, &["emb.weight", "tok.weight", "head.weight"])
        .and_then(|s| s.first().copied())
        .unwrap_or(0);
    let d_model = shape_of(&get, &["blocks.0.norm1.weight", "seq.blocks.0.norm1.weight", "norm.weight"])
        .and_then(|s| s.first().copied())
        .unwrap_or(0);
    let n_heads = shape_of(&get, &["blocks.0.mixer.gate.weight", "seq.blocks.0.mixer.gate.weight"])
        .and_then(|s| s.first().copied())
        .map(|g| g / 2)
        .unwrap_or(0);
    let conv_kernel = shape_of(&get, &["blocks.0.mixer.conv.conv.weight", "seq.blocks.0.mixer.conv.conv.weight"])
        .and_then(|s| s.get(2).copied())
        .unwrap_or(0);
    let ffn_mult = if d_model > 0 {
        shape_of(&get, &["blocks.0.ffn.fc1.weight", "seq.blocks.0.ffn.fc1.weight"])
            .and_then(|s| s.first().copied())
            .map(|f| f / d_model)
            .unwrap_or(0)
    } else {
        0
    };
    // meta.config wins when present (it is authoritative for chunk_size).
    let meta_cfg = |k: &str| {
        header
            .meta
            .get("config")
            .and_then(|c| c.get(k))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
    };
    let n_layers = meta_cfg("n_layers").unwrap_or_else(|| {
        let n = header.num_blocks();
        if n > 0 { n } else { normalized_block_count(header) }
    });
    let chunk_size = chunk_size_from_meta(Some(&header.meta), 16);
    let head_dim = if n_heads > 0 { d_model / n_heads } else { 0 };
    let state_numel_batch1 = if n_heads > 0 {
        ModelConfig {
            d_model,
            n_heads,
            n_layers,
            conv_kernel,
            ffn_mult,
            chunk_size,
        }
        .state_numel(1)
    } else {
        0
    };
    ModelInfo {
        vocab: meta_cfg("vocab").unwrap_or(vocab),
        d_model: meta_cfg("d_model").unwrap_or(d_model),
        n_heads: meta_cfg("n_heads").unwrap_or(n_heads),
        n_layers,
        conv_kernel: meta_cfg("conv_kernel").unwrap_or(conv_kernel),
        ffn_mult: meta_cfg("ffn_mult").unwrap_or(ffn_mult),
        head_dim,
        chunk_size,
        num_tensors: header.num_tensors(),
        total_params: header.total_params(),
        state_numel_batch1,
        meta: header.meta.clone(),
    }
}

fn normalized_block_count(header: &crate::binfmt::Header) -> usize {
    // seq.blocks.N.* naming (HLGLM JSON exports; rare in HLGBIN headers).
    let mut n = 0;
    for t in &header.tensors {
        if let Some(rest) = t.name.strip_prefix("seq.blocks.") {
            if let Some(idx) = rest.split('.').next() {
                if let Ok(i) = idx.parse::<usize>() {
                    n = n.max(i + 1);
                }
            }
        }
    }
    n
}

/// Read architecture metadata from a `.hlgbin` checkpoint header only
/// (the ~100MB payload is not decoded).
pub fn checkpoint_info(path: &str) -> Result<ModelInfo, String> {
    let header = crate::binfmt::load_header(path)?;
    Ok(info_from_header(&header))
}

/// Alias for [`checkpoint_info`].
pub fn model_info(path: &str) -> Result<ModelInfo, String> {
    checkpoint_info(path)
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
