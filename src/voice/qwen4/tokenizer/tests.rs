use super::*;

#[test]
fn byte_tables_are_bijective_over_all_bytes() {
    let (b2c, c2b) = build_byte_tables();
    assert_eq!(c2b.len(), 256);
    for b in 0u8..=255 {
        let ch = b2c[b as usize];
        assert_eq!(c2b.get(&ch).copied(), Some(b));
    }
}

#[test]
fn pretokenize_handles_contractions_digits_whitespace_and_utf8() {
    assert_eq!(pretokenize_qwen4("don't click 12"), vec!["don", "'t", " click", " ", "1", "2"]);
    assert_eq!(pretokenize_qwen4("we're here\n\n"), vec!["we", "'re", " here", "\n\n"]);
    assert_eq!(pretokenize_qwen4("   hello"), vec!["  ", " hello"]);
    let utf = pretokenize_qwen4("Open 日本語 [niño] 🚀");
    assert_eq!(utf.concat(), "Open 日本語 [niño] 🚀");
    assert_eq!(pretokenize_qwen4(""), Vec::<&str>::new());
}

#[test]
fn synthetic_bpe_encode_decode_and_chat_template() {
    let (b2c, c2b) = build_byte_tables();
    let mut id_to_token: Vec<String> = (0..256).map(|b| b2c[b].to_string()).collect();
    let mut token_to_id = HashMap::new();
    let mut byte_to_id = [0u32; 256];
    for (i, s) in id_to_token.iter().enumerate() {
        token_to_id.insert(s.clone(), i as i32);
        byte_to_id[i] = i as u32;
    }
    let ab = format!("{}{}", b2c[b'a' as usize], b2c[b'b' as usize]);
    let ab_id = id_to_token.len() as i32;
    id_to_token.push(ab.clone());
    token_to_id.insert(ab, ab_id);
    let mut merges = HashMap::new();
    merges.insert((b'a' as u32, b'b' as u32), (0u32, ab_id as u32));

    let tok = Qwen4Tokenizer { id_to_token, token_to_id, merges, byte_to_char: b2c, char_to_byte: c2b, byte_to_id, eos_id: TOK_IM_END };
    let mut ids = Vec::new();
    tok.encode_plain("ab", &mut ids);
    assert_eq!(ids, vec![ab_id]);
    assert_eq!(tok.decode_tokens(&ids), "ab");
    assert_eq!(tok.decode_tokens(&[TOK_IM_START, ab_id, TOK_IM_END, -1, 999999]), "ab");

    let chat = tok.encode_chat_no_think(&[("user".into(), "ab".into())]);
    assert_eq!(chat.first().copied(), Some(TOK_IM_START));
    assert_eq!(chat[chat.len() - 2..], [TOK_THINK_OPEN, TOK_THINK_CLOSE]);
}

#[test]
fn optional_real_gguf_tokenizer_roundtrip() {
    let Ok(path) = std::env::var("PERTINAX_QWEN4_TEST_GGUF") else { return };
    let gguf = MappedGguf::open(std::path::Path::new(&path)).unwrap();
    let tok = Qwen4Tokenizer::from_gguf(&gguf).unwrap();
    let sample = r#"{"steps":[{"verb":"click","target":"e1"}],"reply":"Clicking Events"}"#;
    let mut ids = Vec::new();
    tok.encode_plain(sample, &mut ids);
    assert!(!ids.is_empty());
    assert_eq!(tok.decode_tokens(&ids), sample);
}
