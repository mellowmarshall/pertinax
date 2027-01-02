use super::super::pretok::pretokenize_gpt2;
use super::*;

#[test]
fn longest_first_matches_hf_tie_breaking() {
    let cases = [(10, 10, 7, 3, 4), (10, 9, 7, 4, 3), (9, 10, 7, 3, 4), (10, 9, 9, 5, 4), (10, 10, 9, 4, 5)];
    for (na, nb, budget, ea, eb) in cases {
        let mut a = vec![1u32; na];
        let mut b = vec![2u32; nb];
        truncate_longest_first(&mut a, &mut b, budget);
        assert_eq!((a.len(), b.len()), (ea, eb), "case {na}/{nb}/{budget}");
    }
}

#[test]
fn pretokenizer_splits_contractions_and_spaces() {
    assert_eq!(pretokenize_gpt2("don't  foo"), vec!["don", "'t", " ", " foo"]);
    assert_eq!(pretokenize_gpt2("button | Save"), vec!["button", " |", " Save"]);
}

#[test]
fn real_fixture_tokenizer_and_format_parity() {
    let Ok(fixture) = std::env::var("PERTINAX_TOK_PARITY_FIXTURE") else {
        return;
    };
    let Ok(tok_path) = std::env::var("PERTINAX_TOK_JSON") else {
        return;
    };
    let mut tok = BpeTokenizer::from_file(Path::new(&tok_path)).unwrap();
    let cfg = crate::pick::native::SetConfig::default();
    let raw = std::fs::read_to_string(&fixture).unwrap();
    let rows: Vec<serde_json::Value> = serde_json::from_str(&raw).unwrap();
    let mut total_pairs = 0usize;
    let mut format_mismatches = 0usize;
    let mut tok_mismatches = 0usize;
    for (ri, r) in rows.iter().enumerate() {
        let q = r["query"].as_str().unwrap();
        let verb = r["verb"].as_str();
        let within = r["within"].as_str();
        let cands: Vec<String> = r["cands"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
        let got_pairs = crate::pick::native::format::format_pairs(q, &cands, &tok.specials, &cfg, within, verb);
        let exp_pairs = r["pairs"].as_array().unwrap();
        let exp_ids = r["ids"].as_array().unwrap();
        assert_eq!(got_pairs.len(), exp_pairs.len());
        for (pi, (ga, gb)) in got_pairs.iter().enumerate() {
            total_pairs += 1;
            let ea = exp_pairs[pi][0].as_str().unwrap();
            let eb = exp_pairs[pi][1].as_str().unwrap();
            if ga != ea || gb != eb {
                if format_mismatches < 5 {
                    eprintln!("FORMAT MISMATCH row={ri} pair={pi}: got=({ga:?}, {gb:?}) exp=({ea:?}, {eb:?})");
                }
                format_mismatches += 1;
            }
            let got = tok.encode_pair(ea, eb, cfg.max_length);
            let exp: Vec<u32> = exp_ids[pi].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            if got != exp {
                if tok_mismatches < 10 {
                    eprintln!("TOK MISMATCH row={ri} pair={pi}: a={ea:?} b={eb:?}\n  got={got:?}\n  exp={exp:?}");
                }
                tok_mismatches += 1;
            }
        }
    }
    eprintln!("checked {total_pairs} real pairs: format_mismatches={format_mismatches}, tok_mismatches={tok_mismatches}");
    assert_eq!(format_mismatches, 0);
    assert_eq!(tok_mismatches, 0);
}
