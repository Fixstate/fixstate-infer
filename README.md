# fixstate-infer

Standalone CPU inference for FixState models (`.hlgbin` checkpoints):
fixed-size-state streaming forward, no KV cache, no training code.

```text
idx -> Embedding -> HLG blocks (RMSNorm -> CoupledDelta mixer -> +res,
                                 RMSNorm -> FFN -> +res)
    -> RMSNorm -> Linear(d_model, vocab)
```

The mixer state per layer is `[H, d_h, d_h]` recurrent + `[3*d_model, K-1]`
conv history — independent of sequence length.

## Usage

```sh
cargo build --release
./target/release/fixstate-infer info --model <path.hlgbin>
./target/release/fixstate-infer generate --model <path.hlgbin> --prompt-ids 10,25,100 --max-new 32
./target/release/fixstate-infer generate --model <path.hlgbin> --prompt-ids 10,25,100 --max-new 32 --temperature 0.8 --seed 42
```

`generate` prints the full sequence (prompt + generated ids) as a JSON array.
Sampling is off by default: `--temperature 0` (the default) and `--top-k 1`
decode greedily, exactly as before. With `--temperature > 0`, tokens are
sampled with top-k (`--top-k`, `0` = off) and nucleus/top-p (`--top-p`,
`1.0` = off) truncation; `--seed` makes a sampled run reproducible (same
seed → same tokens). Library equivalents: `lm::SamplingParams`,
`HLGLM::generate_sampled`, `lm::sample_next_token`, backed by the
dependency-free `lm::SplitMix64` RNG.
Legacy FreqLM JSON exports are also accepted by `generate` (greedy only).

## Library

Crate `fixstate_infer` preserves the upstream `hlg-core-rs` public names
(`HLGLM`, `HLGSequenceModel`, `CoupledDeltaMixer`, `FreqLM`, `MultFreeLM`,
`BpeTokenizer`, `binfmt::load_binary_file`, `wy_chunked`/`wy_scan`, …) and adds
HLGBIN convenience entry points: `HLGLM::load_hlgbin`,
`HLGLM::from_hlgbin_weights` (TrainLM tensor naming: `emb.weight`,
`blocks.*`, `head.bias`), and header-only `lm::checkpoint_info` /
`binfmt::load_header` for architecture metadata.

CPU-only: GPU/wgpu paths from the source crate were cut; the CPU chunked and
scan kernels are mathematically identical closed forms.

See `PLAN.md` for the source map. Vendored from `hlg/rust` (`hlg-core-rs`)
inference modules: `lm`, `freq_lm`, `model`, `nn`, `multfree`, `binfmt`,
`tokenizer`, `cpu`, plus the `lm` CLI adapted into `src/bin/fixstate-infer.rs`.
