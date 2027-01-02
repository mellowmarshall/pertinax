use super::pretok::pretokenize_gpt2;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    model: BpeModel,
    #[serde(default)]
    post_processor: Option<PostProcessor>,
}

#[derive(Debug, Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct BpeModel {
    vocab: HashMap<String, u32>,
    merges: Vec<MergeEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    Pair(String, String),
    Joined(String),
}

#[derive(Debug, Deserialize)]
struct PostProcessor {
    #[serde(default)]
    special_tokens: HashMap<String, SpecialEntry>,
}

#[derive(Debug, Deserialize)]
struct SpecialEntry {
    ids: Vec<u32>,
}

struct TrieNode {
    next: HashMap<u8, usize>,
    token_id: Option<u32>,
}

impl TrieNode {
    fn new() -> TrieNode {
        TrieNode { next: HashMap::new(), token_id: None }
    }
}

pub struct BpeTokenizer {
    byte_to_id: [u32; 256],
    merges: HashMap<(u32, u32), (u32, u32)>,
    non_special_trie: Vec<TrieNode>,
    pub specials: Vec<String>,
    pub cls_id: u32,
    pub sep_id: u32,
    pub pad_id: u32,
    cache: HashMap<String, Vec<u32>>,
}

fn gpt2_byte_to_char() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in 33u8..=126 {
        is_direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        is_direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        is_direct[b as usize] = true;
    }
    let mut out = ['\0'; 256];
    let mut extra = 256u32;
    for b in 0..256usize {
        if is_direct[b] {
            out[b] = char::from_u32(b as u32).unwrap();
        } else {
            out[b] = char::from_u32(extra).unwrap();
            extra += 1;
        }
    }
    out
}

pub fn truncate_longest_first(a: &mut Vec<u32>, b: &mut Vec<u32>, max_pair_tokens: usize) {
    let total = a.len() + b.len();
    if total <= max_pair_tokens {
        return;
    }
    let to_remove = total - max_pair_tokens;
    if a.len() > b.len() {
        let diff = to_remove.min(a.len() - b.len());
        a.truncate(a.len() - diff);
        let rem = to_remove - diff;
        if rem > 0 {
            let rem_b = rem.div_ceil(2);
            let rem_a = rem - rem_b;
            a.truncate(a.len().saturating_sub(rem_a));
            b.truncate(b.len().saturating_sub(rem_b));
        }
    } else {
        let diff = to_remove.min(b.len() - a.len());
        b.truncate(b.len() - diff);
        let rem = to_remove - diff;
        if rem > 0 {
            let rem_a = rem.div_ceil(2);
            let rem_b = rem - rem_a;
            a.truncate(a.len().saturating_sub(rem_a));
            b.truncate(b.len().saturating_sub(rem_b));
        }
    }
}

impl BpeTokenizer {
    pub fn from_file(path: &Path) -> Result<BpeTokenizer, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<BpeTokenizer, String> {
        let parsed: TokenizerJson = serde_json::from_str(raw).map_err(|e| format!("parse tokenizer.json: {e}"))?;
        let mut vocab = parsed.model.vocab;
        let mut added_specials = Vec::new();
        let mut trie = vec![TrieNode::new()];
        for tok in &parsed.added_tokens {
            vocab.entry(tok.content.clone()).or_insert(tok.id);
            if tok.special {
                if !tok.content.is_empty() {
                    added_specials.push(tok.content.clone());
                }
            } else if !tok.content.is_empty() {
                let mut node = 0usize;
                for &b in tok.content.as_bytes() {
                    let next = if let Some(&idx) = trie[node].next.get(&b) {
                        idx
                    } else {
                        let idx = trie.len();
                        trie.push(TrieNode::new());
                        trie[node].next.insert(b, idx);
                        idx
                    };
                    node = next;
                }
                trie[node].token_id = Some(tok.id);
            }
        }
        let mut specials: Vec<String> = parsed
            .post_processor
            .as_ref()
            .map(|p| p.special_tokens.keys().filter(|k| !k.is_empty()).cloned().collect())
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or(added_specials);
        specials.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
        specials.dedup();

        let find_special = |name: &str| -> Option<u32> {
            parsed
                .post_processor
                .as_ref()
                .and_then(|p| p.special_tokens.get(name))
                .and_then(|e| e.ids.first().copied())
                .or_else(|| vocab.get(name).copied())
        };
        let cls_id = find_special("[CLS]").ok_or("missing [CLS] token id")?;
        let sep_id = find_special("[SEP]").ok_or("missing [SEP] token id")?;
        let pad_id = find_special("[PAD]").ok_or("missing [PAD] token id")?;
        let unk_id = find_special("[UNK]").unwrap_or(0);

        let b2c = gpt2_byte_to_char();
        let mut byte_to_id = [unk_id; 256];
        for b in 0..256usize {
            let s = b2c[b].to_string();
            if let Some(&id) = vocab.get(&s) {
                byte_to_id[b] = id;
            }
        }

        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            let (left, right) = match entry {
                MergeEntry::Pair(l, r) => (l, r),
                MergeEntry::Joined(s) => {
                    let Some((l, r)) = s.split_once(' ') else { continue };
                    (l.to_string(), r.to_string())
                }
            };
            let (Some(&lid), Some(&rid)) = (vocab.get(&left), vocab.get(&right)) else { continue };
            let mut merged = String::with_capacity(left.len() + right.len());
            merged.push_str(&left);
            merged.push_str(&right);
            if let Some(&mid) = vocab.get(&merged) {
                merges.insert((lid, rid), (rank as u32, mid));
            }
        }

        Ok(BpeTokenizer { byte_to_id, merges, non_special_trie: trie, specials, cls_id, sep_id, pad_id, cache: HashMap::new() })
    }

    fn match_added(&self, bytes: &[u8]) -> Option<(usize, u32)> {
        let mut node = 0usize;
        let mut best = None;
        for (i, &b) in bytes.iter().enumerate() {
            let Some(&next) = self.non_special_trie[node].next.get(&b) else {
                break;
            };
            node = next;
            if let Some(id) = self.non_special_trie[node].token_id {
                best = Some((i + 1, id));
            }
        }
        best
    }

    fn bpe_piece(&mut self, piece: &str) -> Vec<u32> {
        if let Some(hit) = self.cache.get(piece) {
            return hit.clone();
        }
        let mut ids: Vec<u32> = piece.as_bytes().iter().map(|&b| self.byte_to_id[b as usize]).collect();
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;
            for w in ids.windows(2) {
                if let Some(&(rank, mid)) = self.merges.get(&(w[0], w[1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = (w[0], w[1]);
                    best_merged = mid;
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            let mut next = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                    next.push(best_merged);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            ids = next;
        }
        if self.cache.len() < 16_384 {
            self.cache.insert(piece.to_string(), ids.clone());
        }
        ids
    }

    pub fn encode_text(&mut self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut seg_start = 0usize;
        let mut pos = 0usize;
        while pos < bytes.len() {
            if let Some((mlen, tid)) = self.match_added(&bytes[pos..]) {
                if pos > seg_start {
                    for piece in pretokenize_gpt2(&text[seg_start..pos]) {
                        out.extend(self.bpe_piece(piece));
                    }
                }
                out.push(tid);
                pos += mlen;
                seg_start = pos;
            } else {
                pos += text[pos..].chars().next().map_or(1, char::len_utf8);
            }
        }
        if seg_start < bytes.len() {
            for piece in pretokenize_gpt2(&text[seg_start..]) {
                out.extend(self.bpe_piece(piece));
            }
        }
        out
    }

    pub fn encode_pair(&mut self, a: &str, b: &str, max_length: usize) -> Vec<u32> {
        let mut ids_a = self.encode_text(a);
        let mut ids_b = self.encode_text(b);
        let budget = max_length.saturating_sub(3);
        truncate_longest_first(&mut ids_a, &mut ids_b, budget);
        let mut out = Vec::with_capacity(ids_a.len() + ids_b.len() + 3);
        out.push(self.cls_id);
        out.extend_from_slice(&ids_a);
        out.push(self.sep_id);
        out.extend_from_slice(&ids_b);
        out.push(self.sep_id);
        out
    }
}

#[cfg(test)]
mod tests;
