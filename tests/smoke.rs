//! Smoke tests: build a tiny HLGLM in memory (both naming schemes),
//! check forward/generation, the CPU scan-vs-chunked kernel, and an
//! HLGBIN write -> header-info -> load round-trip. No GPU, no fixtures.

use std::collections::HashMap;

use fixstate_infer::binfmt::{self, QuantTensor};
use fixstate_infer::lm::{checkpoint_info, sample_next_token, SamplingParams, SplitMix64, HLGLM};
use fixstate_infer::model::WeightMap;
use fixstate_infer::{wy_chunked, wy_scan, Shape};

const VOCAB: usize = 64;
const D: usize = 32;
const H: usize = 4;
const LAYERS: usize = 2;
const K: usize = 4;
const DH: usize = D / H;

fn filler(seed: usize, n: usize, scale: f32) -> Vec<f32> {
    // Deterministic xorshift-ish filler in [-scale, scale].
    let mut s = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x1234_5678);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 11) as f32) / ((1u64 << 53) as f32); // [0,1)
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn ones(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

/// Block tensor suffixes + shapes, identical for both naming schemes.
fn block_tensors(seed0: usize) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let mut out = Vec::new();
    for i in 0..LAYERS {
        let p = format!("blocks.{i}");
        let s = seed0 + i * 100;
        let add = |suffix: &str, shape: Vec<usize>, data: Vec<f32>, out: &mut Vec<_>| {
            out.push((format!("{p}.{suffix}"), shape, data));
        };
        add("norm1.weight", vec![D], ones(D), &mut out);
        add("mixer.qkv.weight", vec![3 * D, D], filler(s + 1, 3 * D * D, 0.1), &mut out);
        add(
            "mixer.conv.conv.weight",
            vec![3 * D, 1, K],
            filler(s + 2, 3 * D * K, 0.1),
            &mut out,
        );
        add("mixer.conv.conv.bias", vec![3 * D], filler(s + 3, 3 * D, 0.01), &mut out);
        add("mixer.gate.weight", vec![2 * H, D], filler(s + 4, 2 * H * D, 0.1), &mut out);
        add("mixer.gate.bias", vec![2 * H], filler(s + 5, 2 * H, 0.01), &mut out);
        add("mixer.o_norm.weight", vec![DH], ones(DH), &mut out);
        add("mixer.out.weight", vec![D, D], filler(s + 6, D * D, 0.1), &mut out);
        add("norm2.weight", vec![D], ones(D), &mut out);
        add("ffn.fc1.weight", vec![2 * D, D], filler(s + 7, 2 * D * D, 0.1), &mut out);
        add("ffn.fc1.bias", vec![2 * D], filler(s + 8, 2 * D, 0.01), &mut out);
        add("ffn.fc2.weight", vec![D, 2 * D], filler(s + 9, D * 2 * D, 0.1), &mut out);
        add("ffn.fc2.bias", vec![D], filler(s + 10, D, 0.01), &mut out);
    }
    out
}

fn hlglm_map() -> WeightMap {
    let mut map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    map.insert(
        "tok.weight".into(),
        (vec![VOCAB, D], filler(1, VOCAB * D, 0.1)),
    );
    map.insert("norm.weight".into(), (vec![D], ones(D)));
    // No explicit head.weight: tied-head path.
    for (name, shape, data) in block_tensors(1000) {
        map.insert(format!("seq.{name}"), (shape, data));
    }
    WeightMap::from_map(map)
}

fn trainlm_map_and_tensors() -> (WeightMap, Vec<(String, Vec<usize>, QuantTensor)>) {
    let mut map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    let mut tensors: Vec<(String, Vec<usize>, QuantTensor)> = Vec::new();
    let put = |name: &str, shape: Vec<usize>, data: Vec<f32>,
                   map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
                   tensors: &mut Vec<(String, Vec<usize>, QuantTensor)>| {
        tensors.push((name.to_string(), shape.clone(), QuantTensor::F32(data.clone())));
        map.insert(name.to_string(), (shape, data));
    };
    put("emb.weight", vec![VOCAB, D], filler(1, VOCAB * D, 0.1), &mut map, &mut tensors);
    for (name, shape, data) in block_tensors(1000) {
        put(&name, shape, data, &mut map, &mut tensors);
    }
    put("norm.weight", vec![D], ones(D), &mut map, &mut tensors);
    put(
        "head.weight",
        vec![VOCAB, D],
        filler(77, VOCAB * D, 0.1),
        &mut map,
        &mut tensors,
    );
    put("head.bias", vec![VOCAB], filler(78, VOCAB, 0.01), &mut map, &mut tensors);
    (WeightMap::from_map(map), tensors)
}

#[test]
fn tiny_hlglm_forward_and_generate() {
    let lm = HLGLM::from_weights(&hlglm_map(), 4);
    assert_eq!(lm.vocab, VOCAB);
    assert_eq!(lm.d_model, D);
    assert!(lm.state_numel(1) > 0);

    let idx: Vec<usize> = vec![10, 25, 100 % VOCAB, 3];
    let (logits, _states) = lm.forward(&idx, 1, idx.len(), None);
    assert_eq!(logits.len(), idx.len() * VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()));

    // forward_logits (train.rs naming) agrees with forward.
    assert_eq!(lm.forward_logits(&idx, 1, idx.len()), logits);

    let prompt = &idx[..3];
    let a = lm.generate(prompt, 8);
    let b = lm.generate(prompt, 8);
    assert_eq!(a, b, "greedy generation must be deterministic");
    assert_eq!(a.len(), prompt.len() + 8);
    assert_eq!(&a[..prompt.len()], prompt);
    // Incremental (state-carrying) generation matches the full-forward reference.
    assert_eq!(a, lm.generate_full(prompt, 8));
    assert!(a.iter().all(|&id| id < VOCAB));
}

#[test]
fn tiny_trainlm_named_weights_load_via_hlgbin_path() {
    let (w, _tensors) = trainlm_map_and_tensors();
    let meta = serde_json::json!({"config": {"chunk_size": 4}});
    let lm = HLGLM::from_hlgbin_weights(&w, Some(&meta));
    assert_eq!(lm.vocab, VOCAB);
    assert_eq!(lm.d_model, D);
    assert_eq!(lm.chunk_size, 4);
    // head.bias from the checkpoint naming scheme is honoured.
    assert!(lm.head.bias.is_some());

    let out = lm.generate(&[10, 25, 36], 4);
    assert_eq!(out.len(), 7);
    assert_eq!(out, lm.generate_full(&[10, 25, 36], 4));

    let info = lm.info_with_meta(meta);
    assert_eq!(info.n_heads, H);
    assert_eq!(info.n_layers, LAYERS);
    assert_eq!(info.head_dim, DH);
    assert_eq!(info.conv_kernel, K);
    assert_eq!(info.ffn_mult, 2);
}

#[test]
fn hlgbin_round_trip_and_header_info() {
    let (_w, tensors) = trainlm_map_and_tensors();
    let meta = serde_json::json!({
        "config": {
            "d_model": D, "n_heads": H, "n_layers": LAYERS, "conv_kernel": K,
            "ffn_mult": 2, "vocab": VOCAB, "chunk_size": 4
        }
    });
    let path = std::env::temp_dir().join(format!(
        "fixstate-infer-smoke-{}.hlgbin",
        std::process::id()
    ));
    let path_s = path.to_string_lossy().into_owned();
    let written = binfmt::write_binary(&path_s, &tensors, &meta).expect("write hlgbin");
    assert!(written > 0);

    // Header-only info (what `fixstate-infer info` prints).
    let info = checkpoint_info(&path_s).expect("checkpoint_info");
    assert_eq!(info.vocab, VOCAB);
    assert_eq!(info.d_model, D);
    assert_eq!(info.n_heads, H);
    assert_eq!(info.n_layers, LAYERS);
    assert_eq!(info.chunk_size, 4);
    assert_eq!(info.num_tensors, tensors.len());
    assert!(info.total_params > 0);
    assert!(info.state_numel_batch1 > 0);

    // Full load through the public HLGBIN entry point.
    let lm = HLGLM::load_hlgbin(&path_s).expect("load_hlgbin");
    assert_eq!(lm.generate(&[1, 2, 3], 3).len(), 6);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn splitmix64_is_deterministic() {
    let mut a = SplitMix64::new(42);
    let mut b = SplitMix64::new(42);
    let seq_a: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
    let seq_b: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
    assert_eq!(seq_a, seq_b, "same seed must give the same sequence");

    let mut c = SplitMix64::new(43);
    let seq_c: Vec<u64> = (0..8).map(|_| c.next_u64()).collect();
    assert_ne!(seq_a, seq_c, "different seeds must give different sequences");

    let mut r = SplitMix64::new(7);
    for _ in 0..1000 {
        let u = r.next_f32();
        assert!((0.0..1.0).contains(&u), "next_f32 out of [0,1): {u}");
    }
}

#[test]
fn sampling_greedy_matches_generate() {
    let lm = HLGLM::from_weights(&hlglm_map(), 4);
    let prompt = [10usize, 25, 3];
    let greedy = lm.generate(&prompt, 8);
    assert_eq!(greedy.len(), prompt.len() + 8);

    // Default / explicit greedy params, and temperature 0 with any seed.
    assert_eq!(greedy, lm.generate_sampled(&prompt, 8, &SamplingParams::default()));
    assert_eq!(greedy, lm.generate_sampled(&prompt, 8, &SamplingParams::greedy()));
    let temp_zero = SamplingParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 123,
    };
    assert!(temp_zero.is_greedy());
    assert_eq!(greedy, lm.generate_sampled(&prompt, 8, &temp_zero));
}

#[test]
fn sampling_top_k_one_matches_greedy() {
    let lm = HLGLM::from_weights(&hlglm_map(), 4);
    let prompt = [10usize, 25, 3];
    let greedy = lm.generate(&prompt, 8);
    for temperature in [0.8f32, 2.0] {
        let params = SamplingParams {
            temperature,
            top_k: 1,
            top_p: 0.9,
            seed: 42,
        };
        assert!(params.is_greedy());
        assert_eq!(greedy, lm.generate_sampled(&prompt, 8, &params));
    }
}

#[test]
fn sampling_is_deterministic_for_fixed_seed() {
    let lm = HLGLM::from_weights(&hlglm_map(), 4);
    let prompt = [10usize, 25, 3];
    let params = SamplingParams {
        temperature: 0.8,
        top_k: 0,
        top_p: 1.0,
        seed: 42,
    };
    let a = lm.generate_sampled(&prompt, 16, &params);
    let b = lm.generate_sampled(&prompt, 16, &params);
    assert_eq!(a, b, "same seed must reproduce the same sampled tokens");
    assert_eq!(a.len(), prompt.len() + 16);
    assert_eq!(&a[..prompt.len()], &prompt);
    assert!(a.iter().all(|&id| id < VOCAB));
}

#[test]
fn sampling_temperature_and_top_p_stay_in_vocab() {
    let lm = HLGLM::from_weights(&hlglm_map(), 4);
    let prompt = [10usize, 25, 3];
    let cases = [
        SamplingParams {
            temperature: 0.8,
            top_k: 0,
            top_p: 1.0,
            seed: 42,
        },
        SamplingParams {
            temperature: 2.0,
            top_k: 10,
            top_p: 0.9,
            seed: 1,
        },
        SamplingParams {
            temperature: 0.5,
            top_k: 5,
            top_p: 0.5,
            seed: 7,
        },
        SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.95,
            seed: 99,
        },
    ];
    for params in cases {
        let out = lm.generate_sampled(&prompt, 12, &params);
        assert_eq!(out.len(), prompt.len() + 12, "params {params:?}");
        assert_eq!(&out[..prompt.len()], &prompt, "params {params:?}");
        assert!(
            out.iter().all(|&id| id < VOCAB),
            "sampled id out of vocab for {params:?}: {out:?}"
        );
        // Each sampled run is also reproducible.
        assert_eq!(out, lm.generate_sampled(&prompt, 12, &params));
    }
}

#[test]
fn sample_next_token_greedy_picks_argmax_and_sampled_is_deterministic() {
    let logits = [0.1f32, 2.0, -1.0, 0.5];
    let mut rng = SplitMix64::new(42);
    assert_eq!(
        sample_next_token(&logits, &SamplingParams::default(), &mut rng),
        1
    );
    let top_k_one = SamplingParams {
        temperature: 0.8,
        top_k: 1,
        top_p: 1.0,
        seed: 42,
    };
    assert_eq!(sample_next_token(&logits, &top_k_one, &mut rng), 1);

    let sampled = SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.9,
        seed: 42,
    };
    let mut r1 = SplitMix64::new(42);
    let mut r2 = SplitMix64::new(42);
    let draws1: Vec<usize> = (0..32)
        .map(|_| sample_next_token(&logits, &sampled, &mut r1))
        .collect();
    let draws2: Vec<usize> = (0..32)
        .map(|_| sample_next_token(&logits, &sampled, &mut r2))
        .collect();
    assert_eq!(draws1, draws2);
    assert!(draws1.iter().all(|&id| id < logits.len()));
}

#[test]
fn cpu_scan_matches_chunked() {
    let (b, h, t, d) = (1usize, 2usize, 11usize, 8usize);
    let n = b * h * t * d;
    let q = filler(11, n, 0.5);
    let k = filler(12, n, 0.5);
    let v = filler(13, n, 0.5);
    // Gates in (0,1) like the sigmoid outputs in the mixer.
    let mut a = filler(14, b * h * t, 0.5);
    for x in &mut a {
        *x = (*x + 1.0) * 0.4 + 0.1;
    }
    let mut bb = filler(15, b * h * t, 0.5);
    for x in &mut bb {
        *x = (*x + 1.0) * 0.4 + 0.1;
    }
    let shape = Shape::new(b, h, t, d);
    let (out_scan, st_scan) = wy_scan(&q, &k, &v, &a, &bb, None, shape);
    let (out_chunk, st_chunk) = wy_chunked(&q, &k, &v, &a, &bb, None, 4, shape);
    let max_diff = out_scan
        .iter()
        .zip(&out_chunk)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "scan vs chunked max diff {max_diff:e}");
    let max_sdiff = st_scan
        .iter()
        .zip(&st_chunk)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_sdiff < 1e-4, "state diff {max_sdiff:e}");
}
