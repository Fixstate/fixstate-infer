//! `fixstate-infer`: standalone CPU inference CLI for FixState models.
//!
//! ```text
//! fixstate-infer info --model <path.hlgbin> [--json]
//! fixstate-infer generate --model <path.hlgbin> --prompt-ids 10,25,100 [--max-new 32] [--chunk-size N] [--temperature T --top-k K --top-p P --seed S]
//! ```
//!
//! `generate` prints the full token sequence (prompt + generated) as a JSON
//! array, matching the original `hlg lm` subcommand. Legacy FreqLM JSON
//! exports are also accepted for `generate` (detected by content).

use std::env;
use std::fs;
use std::io::Read;
use std::process::exit;

use fixstate_infer::binfmt;
use fixstate_infer::freq_lm::FreqLM;
use fixstate_infer::lm::{checkpoint_info, SamplingParams, HLGLM};

fn get<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    // Supports both `--name value` and `--name=value`.
    let prefix = format!("{name}=");
    args.iter().find_map(|a| {
        if let Some(v) = a.strip_prefix(&prefix) {
            Some(v)
        } else {
            None
        }
    })
    .or_else(|| {
        args.windows(2)
            .find(|w| w[0] == name)
            .map(|w| w[1].as_str())
    })
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn fail(msg: &str, code: i32) -> ! {
    eprintln!("{msg}");
    exit(code);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    match cmd {
        "info" => run_info(&args),
        "generate" => run_generate(&args),
        "help" | "--help" | "-h" => print_usage(),
        "" => {
            print_usage();
            exit(2);
        }
        other => {
            eprintln!("unknown command {other:?}");
            print_usage();
            exit(2);
        }
    }
}

fn print_usage() {
    eprintln!(
        "usage:\n  fixstate-infer info --model <path.hlgbin> [--json]\n  fixstate-infer generate --model <path.hlgbin> --prompt-ids 10,25,100 [--max-new 32] [--chunk-size N] [--temperature T --top-k K --top-p P --seed S]"
    );
}

fn required_model<'a>(args: &'a [String]) -> &'a str {
    get(args, "--model").unwrap_or_else(|| fail("--model required", 2))
}

fn is_hlgbin(path: &str) -> bool {
    let mut f = match fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return path.ends_with(".hlgbin"),
    };
    let mut magic = [0u8; 8];
    match f.read_exact(&mut magic) {
        Ok(()) => &magic == binfmt::MAGIC,
        Err(_) => false,
    }
}

fn run_info(args: &[String]) {
    let model_path = required_model(args);
    if !is_hlgbin(model_path) {
        // JSON export fallback: report what can be derived from the weights.
        let text = fs::read_to_string(model_path).unwrap_or_else(|e| {
            fail(&format!("cannot read {model_path}: {e}"), 1)
        });
        let w = fixstate_infer::model::WeightMap::from_json_str(&text).unwrap_or_else(|e| {
            fail(&format!("cannot parse {model_path}: {e}"), 1)
        });
        let info = fixstate_infer::lm::info_from_weights(&w, None);
        print_info(model_path, &info, has_flag(args, "--json"));
        return;
    }
    let info = checkpoint_info(model_path)
        .unwrap_or_else(|e| fail(&format!("cannot read {model_path}: {e}"), 1));
    print_info(model_path, &info, has_flag(args, "--json"));
}

fn print_info(path: &str, info: &fixstate_infer::lm::ModelInfo, json: bool) {
    if json {
        let mut v = info.to_json();
        v.as_object_mut()
            .unwrap()
            .insert("model".to_string(), serde_json::json!(path));
        println!("{}", serde_json::to_string(&v).unwrap());
        return;
    }
    println!("model: {path}");
    println!("format: HLGBIN1");
    println!("vocab: {}", info.vocab);
    println!("d_model: {}", info.d_model);
    println!("n_heads: {}", info.n_heads);
    println!("n_layers: {}", info.n_layers);
    println!("head_dim: {}", info.head_dim);
    println!("conv_kernel: {}", info.conv_kernel);
    println!("ffn_mult: {}", info.ffn_mult);
    println!("chunk_size: {}", info.chunk_size);
    println!("num_tensors: {}", info.num_tensors);
    println!("total_params: {}", info.total_params);
    println!("state_numel_batch1: {}", info.state_numel_batch1);
    println!("meta: {}", serde_json::to_string(&info.meta).unwrap_or_else(|_| "null".into()));
}

fn parse_prompt_ids(args: &[String]) -> Vec<usize> {
    let raw = get(args, "--prompt-ids").unwrap_or_else(|| {
        fail("--prompt-ids required (e.g. --prompt-ids 10,25,100)", 2)
    });
    let mut ids = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.parse::<usize>() {
            Ok(v) => ids.push(v),
            Err(_) => fail(&format!("invalid token id {part:?} in --prompt-ids"), 2),
        }
    }
    if ids.is_empty() {
        fail("--prompt-ids must contain at least one token id", 2);
    }
    ids
}

fn parse_sampling_params(args: &[String]) -> SamplingParams {
    // Defaults are greedy and reproduce the original output exactly:
    // temperature 0, top-k 0 (disabled), top-p 1.0 (disabled), seed 0.
    let mut params = SamplingParams::default();
    if let Some(raw) = get(args, "--temperature") {
        params.temperature = raw.parse::<f32>().unwrap_or_else(|_| {
            fail(&format!("invalid --temperature {raw:?} (expected a number >= 0)"), 2)
        });
        if !params.temperature.is_finite() || params.temperature < 0.0 {
            fail(&format!("invalid --temperature {raw:?} (expected a number >= 0)"), 2);
        }
    }
    if let Some(raw) = get(args, "--top-k") {
        params.top_k = raw.parse::<usize>().unwrap_or_else(|_| {
            fail(&format!("invalid --top-k {raw:?} (expected an integer >= 0)"), 2)
        });
    }
    if let Some(raw) = get(args, "--top-p") {
        params.top_p = raw.parse::<f32>().unwrap_or_else(|_| {
            fail(&format!("invalid --top-p {raw:?} (expected a number in (0, 1])"), 2)
        });
        if !params.top_p.is_finite() || params.top_p <= 0.0 || params.top_p > 1.0 {
            fail(&format!("invalid --top-p {raw:?} (expected a number in (0, 1])"), 2);
        }
    }
    if let Some(raw) = get(args, "--seed") {
        params.seed = raw.parse::<u64>().unwrap_or_else(|_| {
            fail(&format!("invalid --seed {raw:?} (expected an integer >= 0)"), 2)
        });
    }
    params
}

fn run_generate(args: &[String]) {
    let model_path = required_model(args);
    let prompt_ids = parse_prompt_ids(args);
    let max_new: usize = get(args, "--max-new")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let sampling = parse_sampling_params(args);

    let out: Vec<usize> = if is_hlgbin(model_path) {
        let (mut lm, _meta) = HLGLM::load_hlgbin_with_meta(model_path).unwrap_or_else(|e| {
            fail(&format!("cannot load {model_path}: {e}"), 1)
        });
        if let Some(chunk) = get(args, "--chunk-size").and_then(|s| s.parse::<usize>().ok()) {
            if chunk == 0 {
                fail("--chunk-size must be >= 1", 2);
            }
            lm.chunk_size = chunk;
            lm.seq.config.chunk_size = chunk;
            for b in &mut lm.seq.blocks {
                b.mixer.chunk_size = chunk;
            }
        }
        // Validate prompt ids up front for a clean error (forward asserts too).
        for &id in &prompt_ids {
            if id >= lm.vocab {
                fail(
                    &format!("prompt id {id} out of range for vocab {}", lm.vocab),
                    1,
                );
            }
        }
        lm.generate_sampled(&prompt_ids, max_new, &sampling)
    } else {
        if !sampling.is_greedy() {
            fail(
                "sampling (--temperature/--top-k/--top-p) is only supported for .hlgbin models, not legacy FreqLM JSON exports",
                2,
            );
        }
        // Legacy FreqLM JSON export (original `hlg lm` behaviour).
        let text = fs::read_to_string(model_path).unwrap_or_else(|e| {
            fail(&format!("cannot read {model_path}: {e}"), 1)
        });
        let model = FreqLM::from_json_str(&text);
        model.generate(&prompt_ids, max_new)
    };
    println!("{}", serde_json::json!(out).to_string());
}
