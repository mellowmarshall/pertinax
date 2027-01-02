use super::gguf::{GgufVal, MappedGguf};
use std::collections::HashMap;

pub const TOK_ENDOFTEXT: i32 = 248044;
pub const TOK_IM_START: i32 = 248045;
pub const TOK_IM_END: i32 = 248046;
pub const TOK_THINK_OPEN: i32 = 248068;
pub const TOK_THINK_CLOSE: i32 = 248069;

pub struct Qwen4Tokenizer {
    pub id_to_token: Vec<String>,
    token_to_id: HashMap<String, i32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    byte_to_id: [u32; 256],
    pub eos_id: i32,
}

fn build_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs = Vec::with_capacity(256);
    for b in 33u8..=126 {
        bs.push(b);
    }
    for b in 161u8..=172 {
        bs.push(b);
    }
    for b in 174u8..=255 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_digit(c: char) -> bool {
    c.is_numeric()
}

fn is_mark(c: char) -> bool {
    let cp = c as u32;
    (0x0300..=0x036F).contains(&cp) || (0x1AB0..=0x1AFF).contains(&cp) || (0x1DC0..=0x1DFF).contains(&cp) || (0x20D0..=0x20FF).contains(&cp) || (0xFE20..=0xFE2F).contains(&cp)
}

fn match_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() >= 3 && b[0] == b'\'' {
        let pair = [b[1].to_ascii_lowercase(), b[2].to_ascii_lowercase()];
        if matches!(&pair, b"re" | b"ve" | b"ll") {
            return Some(3);
        }
    }
    if b.len() >= 2 && b[0] == b'\'' {
        let ch = b[1].to_ascii_lowercase();
        if matches!(ch, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
    }
    None
}

pub fn pretokenize_qwen4(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        let rest = &text[i..];
        if let Some(n) = match_contraction(rest) {
            out.push(&text[i..i + n]);
            i += n;
            continue;
        }
        let mut it = rest.char_indices();
        let (_, c0) = it.next().unwrap();

        if c0 != '\r'
            && c0 != '\n'
            && !is_letter(c0)
            && !is_digit(c0)
            && let Some((n1, c1)) = it.clone().next()
            && (is_letter(c1) || is_mark(c1))
        {
            let mut end = n1;
            for (pos, ch) in rest[n1..].char_indices() {
                if is_letter(ch) || is_mark(ch) {
                    end = n1 + pos + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }
        if is_letter(c0) || is_mark(c0) {
            let mut e = c0.len_utf8();
            for (pos, ch) in rest[c0.len_utf8()..].char_indices() {
                if is_letter(ch) || is_mark(ch) {
                    e = c0.len_utf8() + pos + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + e]);
            i += e;
            continue;
        }
        if is_digit(c0) {
            let n = c0.len_utf8();
            out.push(&text[i..i + n]);
            i += n;
            continue;
        }
        if c0 == ' '
            && let Some((n1, c1)) = it.clone().next()
            && !c1.is_whitespace()
            && !is_letter(c1)
            && !is_mark(c1)
            && !is_digit(c1)
        {
            let mut end = n1;
            for (pos, ch) in rest[n1..].char_indices() {
                if !ch.is_whitespace() && !is_letter(ch) && !is_mark(ch) && !is_digit(ch) {
                    end = n1 + pos + ch.len_utf8();
                } else {
                    break;
                }
            }
            while end < rest.len() && matches!(rest.as_bytes()[end], b'\r' | b'\n') {
                end += 1;
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }
        if !c0.is_whitespace() && !is_letter(c0) && !is_mark(c0) && !is_digit(c0) {
            let mut end = c0.len_utf8();
            for (pos, ch) in rest[end..].char_indices() {
                if !ch.is_whitespace() && !is_letter(ch) && !is_mark(ch) && !is_digit(ch) {
                    end = c0.len_utf8() + pos + ch.len_utf8();
                } else {
                    break;
                }
            }
            while end < rest.len() && matches!(rest.as_bytes()[end], b'\r' | b'\n') {
                end += 1;
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }
        if c0.is_whitespace() {
            let mut ws_end = 0;
            let mut last_nl = None;
            for (pos, ch) in rest.char_indices() {
                if ch.is_whitespace() {
                    ws_end = pos + ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_nl = Some(ws_end);
                    }
                } else {
                    break;
                }
            }
            if let Some(nl_end) = last_nl {
                out.push(&text[i..i + nl_end]);
                i += nl_end;
            } else if ws_end < rest.len() {
                let mut prev = 0;
                for (pos, _) in rest[..ws_end].char_indices() {
                    prev = pos;
                }
                let take = if prev > 0 { prev } else { ws_end };
                out.push(&text[i..i + take]);
                i += take;
            } else {
                out.push(&text[i..i + ws_end]);
                i += ws_end;
            }
            continue;
        }
        let n = c0.len_utf8();
        out.push(&text[i..i + n]);
        i += n;
    }
    out
}

impl Qwen4Tokenizer {
    pub fn from_gguf(gguf: &MappedGguf) -> Result<Qwen4Tokenizer, String> {
        let id_to_token = match gguf.kv.get("tokenizer.ggml.tokens") {
            Some(GgufVal::ArrStr(v)) => v.clone(),
            _ => return Err("missing tokenizer.ggml.tokens in gguf".into()),
        };
        let raw_merges = match gguf.kv.get("tokenizer.ggml.merges") {
            Some(GgufVal::ArrStr(v)) => v,
            _ => return Err("missing tokenizer.ggml.merges in gguf".into()),
        };
        let eos_id = gguf.kv.get("tokenizer.ggml.eos_token_id").and_then(GgufVal::as_u32).unwrap_or(TOK_IM_END as u32) as i32;

        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        for (i, t) in id_to_token.iter().enumerate() {
            token_to_id.insert(t.clone(), i as i32);
        }
        let (byte_to_char, char_to_byte) = build_byte_tables();
        let mut byte_to_id = [0u32; 256];
        for b in 0..256 {
            let mut s = String::with_capacity(4);
            s.push(byte_to_char[b]);
            byte_to_id[b] = token_to_id.get(&s).copied().unwrap_or(0) as u32;
        }
        let mut merges = HashMap::with_capacity(raw_merges.len());
        for (rank, line) in raw_merges.iter().enumerate() {
            let Some((a, b)) = line.split_once(' ') else { continue };
            let (Some(&ia), Some(&ib)) = (token_to_id.get(a), token_to_id.get(b)) else { continue };
            let mut merged = String::with_capacity(a.len() + b.len());
            merged.push_str(a);
            merged.push_str(b);
            if let Some(&im) = token_to_id.get(&merged) {
                merges.insert((ia as u32, ib as u32), (rank as u32, im as u32));
            }
        }
        Ok(Qwen4Tokenizer { id_to_token, token_to_id, merges, byte_to_char, char_to_byte, byte_to_id, eos_id })
    }

    pub fn encode_plain(&self, text: &str, out: &mut Vec<i32>) {
        let mut ids: Vec<u32> = Vec::with_capacity(64);
        let mut mapped = String::with_capacity(64);
        for piece in pretokenize_qwen4(text) {
            mapped.clear();
            for &b in piece.as_bytes() {
                mapped.push(self.byte_to_char[b as usize]);
            }
            if let Some(&exact_id) = self.token_to_id.get(&mapped) && exact_id < TOK_ENDOFTEXT {
                out.push(exact_id);
                continue;
            }
            ids.clear();
            for &b in piece.as_bytes() {
                ids.push(self.byte_to_id[b as usize]);
            }
            while ids.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_pos = usize::MAX;
                let mut best_id = 0u32;
                for p in 0..ids.len() - 1 {
                    if let Some(&(r, mid)) = self.merges.get(&(ids[p], ids[p + 1])) && r < best_rank {
                        best_rank = r;
                        best_pos = p;
                        best_id = mid;
                    }
                }
                if best_pos == usize::MAX {
                    break;
                }
                ids[best_pos] = best_id;
                ids.remove(best_pos + 1);
            }
            out.extend(ids.iter().map(|&id| id as i32));
        }
    }

    pub fn encode_chat_no_think(&self, messages: &[(String, String)]) -> Vec<i32> {
        let mut out = Vec::with_capacity(512);
        for (role, content) in messages {
            out.push(TOK_IM_START);
            self.encode_plain(role, &mut out);
            self.encode_plain("\n", &mut out);
            if role == "assistant" {
                out.push(TOK_THINK_OPEN);
                out.push(TOK_THINK_CLOSE);
                self.encode_plain(content.trim(), &mut out);
            } else {
                self.encode_plain(content, &mut out);
            }
            out.push(TOK_IM_END);
            self.encode_plain("\n", &mut out);
        }
        out.push(TOK_IM_START);
        self.encode_plain("assistant\n", &mut out);
        out.push(TOK_THINK_OPEN);
        out.push(TOK_THINK_CLOSE);
        out
    }

    pub fn decode_tokens(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < 0 || (id as usize) >= self.id_to_token.len() {
                continue;
            }
            if id >= TOK_ENDOFTEXT {
                continue;
            }
            for ch in self.id_to_token[id as usize].chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests;
