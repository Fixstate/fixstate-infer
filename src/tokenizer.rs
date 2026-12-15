//! BPE tokenizer compatible with the HuggingFace `tokenizers` JSON format
//! used by `data/tokenizer_8192.json` (Whitespace pre-tokenizer, no
//! prefixes/suffixes, unknown chars -> `<unk>`).
//!
//! Merge procedure mirrors the reference BPE: repeatedly merge the
//! lowest-rank adjacent pair (all occurrences, left-to-right).

use std::collections::HashMap;

pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    unk_id: u32,
}

impl BpeTokenizer {
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("invalid tokenizer json: {e}"))?;
        let model = root.get("model").ok_or("missing model")?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or("missing vocab")?;
        let mut vocab = HashMap::new();
        for (k, v) in vocab_obj {
            if let Some(id) = v.as_u64() {
                vocab.insert(k.clone(), id as u32);
            }
        }
        let unk_name = model
            .get("unk_token")
            .and_then(|v| v.as_str())
            .unwrap_or("<unk>");
        let unk_id = vocab.get(unk_name).copied().unwrap_or(1);
        let mut merges = HashMap::new();
        if let Some(arr) = model.get("merges").and_then(|m| m.as_array()) {
            for (rank, m) in arr.iter().enumerate() {
                if let Some(pair) = m.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                } else if let Some(s) = m.as_str() {
                    let parts: Vec<&str> = s.split_whitespace().collect();
                    if parts.len() == 2 {
                        merges.insert((parts[0].to_string(), parts[1].to_string()), rank);
                    }
                }
            }
        }
        Ok(Self { vocab, merges, unk_id })
    }

    pub fn from_file(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::from_json_str(&text)
    }

    fn encode_piece(&self, piece: &str) -> Vec<usize> {
        let mut syms: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        loop {
            // find lowest-rank adjacent pair
            let mut best: Option<(usize, usize)> = None; // (rank, pos)
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.is_none() || rank < best.unwrap().0 {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, pos)) = best else { break };
            let pair = (syms[pos].clone(), syms[pos + 1].clone());
            let merged = format!("{}{}", pair.0, pair.1);
            let mut out: Vec<String> = Vec::with_capacity(syms.len() - 1);
            let mut i = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == pair.0 && syms[i + 1] == pair.1 {
                    out.push(merged.clone());
                    i += 2;
                } else {
                    out.push(syms[i].clone());
                    i += 1;
                }
            }
            syms = out;
            if syms.len() <= 1 {
                break;
            }
        }
        syms.iter()
            .map(|s| self.vocab.get(s).copied().unwrap_or(self.unk_id) as usize)
            .collect()
    }

    /// Decode ids back to text (pieces joined by spaces; byte-level
    /// 'Ġ' markers mapped back to spaces for GPT-2-style vocabs).
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut inv: HashMap<u32, &String> = HashMap::with_capacity(self.vocab.len());
        for (k, v) in &self.vocab {
            inv.insert(*v, k);
        }
        let mut s = String::new();
        for &id in ids {
            if let Some(p) = inv.get(&(id as u32)) {
                s.push_str(&p.replace('\u{0120}', " "));
                s.push(' ');
            }
        }
        s
    }

    /// Decode ids by concatenating pieces directly (no inserted
    /// spaces; byte-level 'Ġ' mapped back to space). Used for
    /// token-level pattern detection where whitespace was dropped
    /// by the whitespace-split encoder.
    pub fn decode_concat(&self, ids: &[usize]) -> String {
        let mut inv: HashMap<u32, &String> = HashMap::with_capacity(self.vocab.len());
        for (k, v) in &self.vocab {
            inv.insert(*v, k);
        }
        let mut s = String::new();
        for &id in ids {
            if let Some(p) = inv.get(&(id as u32)) {
                s.push_str(&p.replace('\u{0120}', " "));
            }
        }
        s
    }

    /// Encode text: whitespace-split pieces, BPE each, concatenate.
    /// (Matches `Tokenizer.encode(text).ids` for this tokenizer config.)
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        for piece in text.split_whitespace() {
            ids.extend(self.encode_piece(piece));
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_matches_reference_fixture() {
        let tok_path = "../data/tokenizer_8192.json";
        let fix_path = "../tts/results/tok_fixture.json";
        if !std::path::Path::new(fix_path).exists() || !std::path::Path::new(tok_path).exists() {
            return;
        }
        let tok = BpeTokenizer::from_file(tok_path).unwrap();
        let root: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(fix_path).unwrap()).unwrap();
        for case in root["cases"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let want: Vec<usize> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(tok.encode(text), want, "text: {text:?}");
        }
    }
}
