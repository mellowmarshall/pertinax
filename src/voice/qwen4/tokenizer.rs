use super::gguf::{GgufVal, MappedGguf};
use super::unicode_cat::{is_unicode_letter, is_unicode_mark, is_unicode_number};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub struct Qwen4Tokenizer {
    pub id_to_token: Vec<String>,
    token_to_id: HashMap<String, i32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    byte_to_id: [u32; 256],
    pub eos_id: i32,
    pub endoftext_id: i32,
    pub im_start_id: i32,
    pub im_end_id: i32,
    pub think_open_id: i32,
    pub think_close_id: i32,
    special_min_id: i32,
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
    is_unicode_letter(c)
}

fn is_digit(c: char) -> bool {
    is_unicode_number(c)
}

fn is_mark(c: char) -> bool {
    is_unicode_mark(c)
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

        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        for (i, t) in id_to_token.iter().enumerate() {
            token_to_id.insert(t.clone(), i as i32);
        }
        let req_tok = |name: &str| -> Result<i32, String> {
            token_to_id.get(name).copied().ok_or_else(|| format!("missing special token `{name}` in gguf"))
        };
        let endoftext_id = req_tok("<|endoftext|>")?;
        let im_start_id = req_tok("<|im_start|>")?;
        let im_end_id = req_tok("<|im_end|>")?;
        let think_open_id = req_tok("<think>")?;
        let think_close_id = req_tok("</think>")?;
        let eos_id = gguf.kv.get("tokenizer.ggml.eos_token_id").and_then(GgufVal::as_u32).map(|v| v as i32).unwrap_or(im_end_id);
        let special_min_id = endoftext_id.min(im_start_id).min(im_end_id).min(think_open_id).min(think_close_id);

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
        Ok(Qwen4Tokenizer {
            id_to_token,
            token_to_id,
            merges,
            byte_to_char,
            char_to_byte,
            byte_to_id,
            eos_id,
            endoftext_id,
            im_start_id,
            im_end_id,
            think_open_id,
            think_close_id,
            special_min_id,
        })
    }

    fn bpe_piece_bounded(&self, piece: &str, out: &mut Vec<i32>, max_tokens: usize) -> Result<(), String> {
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return Ok(());
        }
        if bytes.len() <= 256 {
            let mut mapped = String::with_capacity(bytes.len() * 2);
            for &b in bytes {
                mapped.push(self.byte_to_char[b as usize]);
            }
            if let Some(&exact_id) = self.token_to_id.get(&mapped) && exact_id < self.special_min_id {
                if out.len() >= max_tokens {
                    return Err("prompt exceeds context token budget".into());
                }
                out.push(exact_id);
                return Ok(());
            }
        }
        let n = bytes.len();
        let mut sym: Vec<u32> = bytes.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        if n == 1 {
            if out.len() >= max_tokens {
                return Err("prompt exceeds context token budget".into());
            }
            out.push(sym[0] as i32);
            return Ok(());
        }
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { usize::MAX } else { i - 1 }).collect();
        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 == n { usize::MAX } else { i + 1 }).collect();
        let mut alive = vec![true; n];
        let mut ver = vec![0u32; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some(&(rank, _)) = self.merges.get(&(sym[i], sym[i + 1])) {
                heap.push(Reverse((rank, i, 0, 0)));
            }
        }
        while let Some(Reverse((_, l, vl, vr))) = heap.pop() {
            if !alive[l] || ver[l] != vl {
                continue;
            }
            let r = next[l];
            if r == usize::MAX || !alive[r] || ver[r] != vr {
                continue;
            }
            let Some(&(_, mid)) = self.merges.get(&(sym[l], sym[r])) else { continue };
            sym[l] = mid;
            ver[l] = ver[l].wrapping_add(1);
            alive[r] = false;
            let nr = next[r];
            next[l] = nr;
            if nr != usize::MAX {
                prev[nr] = l;
            }
            let pl = prev[l];
            if pl != usize::MAX && let Some(&(rr, _)) = self.merges.get(&(sym[pl], sym[l])) {
                heap.push(Reverse((rr, pl, ver[pl], ver[l])));
            }
            if nr != usize::MAX && let Some(&(rr, _)) = self.merges.get(&(sym[l], sym[nr])) {
                heap.push(Reverse((rr, l, ver[l], ver[nr])));
            }
        }
        let mut cur = 0usize;
        while cur != usize::MAX {
            if out.len() >= max_tokens {
                return Err("prompt exceeds context token budget".into());
            }
            out.push(sym[cur] as i32);
            cur = next[cur];
        }
        Ok(())
    }

    pub fn encode_plain_bounded(&self, text: &str, out: &mut Vec<i32>, max_tokens: usize) -> Result<(), String> {
        for piece in pretokenize_qwen4(text) {
            if out.len() >= max_tokens {
                return Err("prompt exceeds context token budget".into());
            }
            self.bpe_piece_bounded(piece, out, max_tokens)?;
        }
        Ok(())
    }

    pub fn encode_chat_no_think_bounded(
        &self,
        messages: &[(String, String)],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, Option<usize>), String> {
        let mut out = Vec::with_capacity(512.min(max_tokens));
        let push_tok = |out: &mut Vec<i32>, tok: i32| -> Result<(), String> {
            if out.len() >= max_tokens {
                return Err("prompt exceeds context token budget".into());
            }
            out.push(tok);
            Ok(())
        };
        push_tok(&mut out, self.im_start_id)?;
        self.encode_plain_bounded("system\nReasoning effort is set to off.", &mut out, max_tokens)?;
        push_tok(&mut out, self.im_end_id)?;
        self.encode_plain_bounded("\n", &mut out, max_tokens)?;

        let mut sys_prefix_len = None;
        for (idx, (raw_role, content)) in messages.iter().enumerate() {
            let role = if raw_role == "developer" { "system" } else { raw_role.as_str() };
            match role {
                "system" | "user" => {
                    push_tok(&mut out, self.im_start_id)?;
                    let mut block = String::with_capacity(role.len() + 1 + content.len());
                    block.push_str(role);
                    block.push('\n');
                    block.push_str(content);
                    self.encode_plain_bounded(&block, &mut out, max_tokens)?;
                    push_tok(&mut out, self.im_end_id)?;
                    self.encode_plain_bounded("\n", &mut out, max_tokens)?;
                    if idx == 0 && role == "system" {
                        sys_prefix_len = Some(out.len());
                    }
                }
                "assistant" => {
                    push_tok(&mut out, self.im_start_id)?;
                    self.encode_plain_bounded("assistant\n", &mut out, max_tokens)?;
                    push_tok(&mut out, self.think_open_id)?;
                    push_tok(&mut out, self.think_close_id)?;
                    self.encode_plain_bounded(content.trim(), &mut out, max_tokens)?;
                    push_tok(&mut out, self.im_end_id)?;
                    self.encode_plain_bounded("\n", &mut out, max_tokens)?;
                }
                "tool" => {
                    push_tok(&mut out, self.im_start_id)?;
                    let mut block = String::with_capacity(6 + content.len());
                    block.push_str("tool\n");
                    block.push_str(content);
                    block.push('\n');
                    self.encode_plain_bounded(&block, &mut out, max_tokens)?;
                    push_tok(&mut out, self.im_end_id)?;
                    self.encode_plain_bounded("\n", &mut out, max_tokens)?;
                }
                _ => return Err(format!("unsupported message role `{raw_role}`")),
            }
        }
        push_tok(&mut out, self.im_start_id)?;
        self.encode_plain_bounded("assistant\n", &mut out, max_tokens)?;
        push_tok(&mut out, self.think_open_id)?;
        push_tok(&mut out, self.think_close_id)?;
        Ok((out, sys_prefix_len))
    }

    pub fn decode_tokens(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < 0 || (id as usize) >= self.id_to_token.len() || id >= self.special_min_id {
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
