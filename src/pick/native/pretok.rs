fn gpt2_is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn gpt2_is_number(c: char) -> bool {
    c.is_numeric()
}

fn match_contraction(s: &str) -> Option<usize> {
    if !s.starts_with('\'') {
        return None;
    }
    let b = s.as_bytes();
    if b.len() >= 3 {
        let two = &b[1..3];
        if two == b"re" || two == b"ve" || two == b"ll" {
            return Some(3);
        }
    }
    if b.len() >= 2 && matches!(b[1], b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

pub fn pretokenize_gpt2(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let len = text.len();
    while i < len {
        let tail = &text[i..];
        if let Some(n) = match_contraction(tail) {
            out.push(&text[i..i + n]);
            i += n;
            continue;
        }
        let mut it = tail.char_indices();
        let (_, c0) = it.next().unwrap();
        let after_c0 = c0.len_utf8();
        if c0 == ' ' {
            if let Some((_, c1)) = it.next() {
                if gpt2_is_letter(c1) {
                    let mut end = after_c0 + c1.len_utf8();
                    for (_, c) in it {
                        if gpt2_is_letter(c) {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
                if gpt2_is_number(c1) {
                    let mut end = after_c0 + c1.len_utf8();
                    for (_, c) in it {
                        if gpt2_is_number(c) {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
                if !c1.is_whitespace() && !gpt2_is_letter(c1) && !gpt2_is_number(c1) {
                    let mut end = after_c0 + c1.len_utf8();
                    for (_, c) in it {
                        if !c.is_whitespace() && !gpt2_is_letter(c) && !gpt2_is_number(c) {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
            }
        } else if gpt2_is_letter(c0) {
            let mut end = after_c0;
            for (_, c) in it {
                if gpt2_is_letter(c) {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        } else if gpt2_is_number(c0) {
            let mut end = after_c0;
            for (_, c) in it {
                if gpt2_is_number(c) {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        } else if !c0.is_whitespace() {
            let mut end = after_c0;
            for (_, c) in it {
                if !c.is_whitespace() && !gpt2_is_letter(c) && !gpt2_is_number(c) {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }
        let mut ws_end = 0usize;
        let mut last_ws_start = 0usize;
        let mut has_non_ws = false;
        for (off, c) in tail.char_indices() {
            if c.is_whitespace() {
                last_ws_start = off;
                ws_end = off + c.len_utf8();
            } else {
                has_non_ws = true;
                break;
            }
        }
        let take = if has_non_ws && last_ws_start > 0 { last_ws_start } else { ws_end };
        out.push(&text[i..i + take]);
        i += take;
    }
    out
}
