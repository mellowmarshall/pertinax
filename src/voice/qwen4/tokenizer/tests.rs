use super::*;
use std::time::Instant;

fn synthetic_tokenizer() -> Qwen4Tokenizer {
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
    let aa = format!("{}{}", b2c[b'a' as usize], b2c[b'a' as usize]);
    let aa_id = id_to_token.len() as i32;
    id_to_token.push(aa.clone());
    token_to_id.insert(aa, aa_id);
    let mut merges = HashMap::new();
    merges.insert((b'a' as u32, b'b' as u32), (0u32, ab_id as u32));
    merges.insert((b'a' as u32, b'a' as u32), (1u32, aa_id as u32));

    let mut add_sp = |name: &str| -> i32 {
        let id = id_to_token.len() as i32;
        id_to_token.push(name.into());
        token_to_id.insert(name.into(), id);
        id
    };
    let endoftext_id = add_sp("<|endoftext|>");
    let im_start_id = add_sp("<|im_start|>");
    let im_end_id = add_sp("<|im_end|>");
    let think_open_id = add_sp("<think>");
    let think_close_id = add_sp("</think>");

    Qwen4Tokenizer {
        id_to_token,
        token_to_id,
        merges,
        byte_to_char: b2c,
        char_to_byte: c2b,
        byte_to_id,
        eos_id: im_end_id,
        endoftext_id,
        im_start_id,
        im_end_id,
        think_open_id,
        think_close_id,
        special_min_id: endoftext_id,
    }
}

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
fn pretokenize_matches_unicode_l_m_n_rules() {
    assert_eq!(pretokenize_qwen4("don't click 12"), vec!["don", "'t", " click", " ", "1", "2"]);
    assert_eq!(pretokenize_qwen4("we're here\n\n"), vec!["we", "'re", " here", "\n\n"]);
    assert_eq!(pretokenize_qwen4("   hello"), vec!["  ", " hello"]);
    assert_eq!(pretokenize_qwen4("नमस्ते"), vec!["नमस्ते"]);
    assert_eq!(pretokenize_qwen4("สวัสดี"), vec!["สวัสดี"]);
    assert_eq!(pretokenize_qwen4("বাংলা"), vec!["বাংলা"]);
    assert_eq!(pretokenize_qwen4("❤️"), vec!["❤️"]);
    assert_eq!(pretokenize_qwen4(" ⅷ"), vec![" ", "ⅷ"]);
    let utf = pretokenize_qwen4("Open 日本語 [niño] 🚀");
    assert_eq!(utf.concat(), "Open 日本語 [niño] 🚀");
    assert_eq!(pretokenize_qwen4(""), Vec::<&str>::new());
}

#[test]
fn heap_bpe_matches_left_to_right_and_bounds_long_inputs() {
    let tok = synthetic_tokenizer();
    let mut ids = Vec::new();
    tok.encode_plain_bounded("ab", &mut ids, usize::MAX).unwrap();
    assert_eq!(ids.len(), 1);
    assert_eq!(tok.decode_tokens(&ids), "ab");
    assert_eq!(tok.decode_tokens(&[tok.im_start_id, ids[0], tok.im_end_id, -1, 999999]), "ab");

    let mut aaa = Vec::new();
    tok.encode_plain_bounded("aaa", &mut aaa, usize::MAX).unwrap();
    assert_eq!(aaa, vec![257, b'a' as i32]);

    let mut aaaa = Vec::new();
    tok.encode_plain_bounded("aaaa", &mut aaaa, usize::MAX).unwrap();
    assert_eq!(aaaa, vec![257, 257]);

    let long_a = "a".repeat(8192);
    let t0 = Instant::now();
    let mut out = Vec::new();
    tok.encode_plain_bounded(&long_a, &mut out, usize::MAX).unwrap();
    assert_eq!(out.len(), 4096);
    assert!(t0.elapsed().as_millis() < 1000);

    let mut bounded = Vec::new();
    assert!(tok.encode_plain_bounded(&long_a, &mut bounded, 100).is_err());
}

#[test]
fn chat_template_includes_reasoning_off_developer_and_tool_newline() {
    let tok = synthetic_tokenizer();
    let (ids, pref) = tok
        .encode_chat_no_think_bounded(&[("developer".into(), "sys".into()), ("user".into(), "hi".into()), ("tool".into(), "ok}".into())], 2048)
        .unwrap();
    assert!(pref.is_some());
    assert_eq!(ids[0], tok.im_start_id);
    let rendered = tok.decode_tokens(&ids);
    assert!(rendered.starts_with("system\nReasoning effort is set to off.\nsystem\nsys\nuser\nhi\ntool\nok}\n\nassistant\n"));
    assert_eq!(ids[ids.len() - 2..], [tok.think_open_id, tok.think_close_id]);
    assert!(tok.encode_chat_no_think_bounded(&[("bogus".into(), "x".into())], 2048).is_err());
}

#[test]
fn optional_real_gguf_tokenizer_parity_and_speed() {
    let Ok(path) = std::env::var("PERTINAX_QWEN4_TEST_GGUF") else { return };
    let gguf = MappedGguf::open(std::path::Path::new(&path)).unwrap();
    let tok = Qwen4Tokenizer::from_gguf(&gguf).unwrap();
    let sample = r#"{"steps":[{"verb":"click","target":"e1"}],"reply":"Clicking Events"} नमस्ते สวัสดี বাংলা ❤️ ⅷ"#;
    let mut ids = Vec::new();
    tok.encode_plain_bounded(sample, &mut ids, usize::MAX).unwrap();
    assert!(!ids.is_empty());
    assert_eq!(tok.decode_tokens(&ids), sample);

    let (count_ids, sys_pref) = tok
        .encode_chat_no_think_bounded(&[("user".into(), "Count from 1 to 20 separated by spaces.".into())], 2048)
        .unwrap();
    assert_eq!(count_ids.len(), 35);
    assert!(sys_pref.is_none());

    let cjk = "中".repeat(8192);
    let t0 = Instant::now();
    let mut cjk_ids = Vec::new();
    tok.encode_plain_bounded(&cjk, &mut cjk_ids, usize::MAX).unwrap();
    assert!(!cjk_ids.is_empty());
    assert!(t0.elapsed().as_millis() < 1500);
}
