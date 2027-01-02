use super::*;
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn tensor_nbytes_matches_ggml_block_sizes() {
    assert_eq!(ggml_tensor_nbytes(0, &[2048, 256]).unwrap(), 2048 * 256 * 4);
    assert_eq!(ggml_tensor_nbytes(30, &[2048, 64]).unwrap(), 2048 * 64 * 2);
    assert_eq!(ggml_tensor_nbytes(8, &[2048, 12288]).unwrap(), (2048 / 32) * 34 * 12288);
    assert_eq!(ggml_tensor_nbytes(42, &[2048, 512, 256]).unwrap(), (2048 / 64) * 18 * 512 * 256);
    assert_eq!(ggml_tensor_nbytes(10, &[512, 2048, 256]).unwrap(), (512 / 256) * 84 * 2048 * 256);
    assert_eq!(ggml_tensor_nbytes(11, &[512, 2048]).unwrap(), 2 * 110 * 2048);
    assert_eq!(ggml_tensor_nbytes(12, &[4096, 2048]).unwrap(), 16 * 144 * 2048);
    assert_eq!(ggml_tensor_nbytes(13, &[2048, 248320]).unwrap(), 8 * 176 * 248320);
    assert_eq!(ggml_tensor_nbytes(20, &[128, 4]).unwrap(), 4 * 18 * 4);
    assert!(ggml_tensor_nbytes(42, &[32, 4]).is_err());
    assert!(ggml_tensor_nbytes(8, &[30, 4]).is_err());
    assert!(ggml_tensor_nbytes(99, &[256]).is_err());
}

#[test]
fn shard_discovery_expands_multipart_and_handles_utf8() {
    let sh = discover_shards(Path::new("/tmp/m-00001-of-00002.gguf"));
    assert_eq!(sh, vec![PathBuf::from("/tmp/m-00001-of-00002.gguf"), PathBuf::from("/tmp/m-00002-of-00002.gguf")]);
    let single = discover_shards(Path::new("/tmp/m.gguf"));
    assert_eq!(single, vec![PathBuf::from("/tmp/m.gguf")]);
    let huge = discover_shards(Path::new("/tmp/m-00001-of-00999.gguf"));
    assert_eq!(huge.len(), 1);
    let utf8 = discover_shards(Path::new("/tmp/m-00001-of-日本語.gguf"));
    assert_eq!(utf8, vec![PathBuf::from("/tmp/m-00001-of-日本語.gguf")]);
}

#[test]
fn synthetic_gguf_parses_architecture_and_rejects_corrupt_or_deep_arrays() {
    let uniq = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("pertinax-gguf-test-{uniq}"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    let arch_k = b"general.architecture";
    let arch_v = b"qwen4exp";
    buf.extend_from_slice(&(arch_k.len() as u64).to_le_bytes());
    buf.extend_from_slice(arch_k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(arch_v.len() as u64).to_le_bytes());
    buf.extend_from_slice(arch_v);
    let key = b"qwen4exp.embedding_length";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    let tname = b"token_embd.weight";
    buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    buf.extend_from_slice(tname);
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&4u64.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    buf.extend_from_slice(&30i32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    while !buf.len().is_multiple_of(32) {
        buf.push(0);
    }
    for v in [1.0f32, -2.0, 0.5, 4.0, 3.0, -0.5, 2.0, 8.0] {
        let bf = (v.to_bits() >> 16) as u16;
        buf.extend_from_slice(&bf.to_le_bytes());
    }
    std::fs::File::create(&path).unwrap().write_all(&buf).unwrap();

    let g = MappedGguf::open(&path).unwrap();
    assert_eq!(g.kv.get("general.architecture").and_then(GgufVal::as_str), Some("qwen4exp"));
    assert_eq!(g.kv.get("qwen4exp.embedding_length").and_then(GgufVal::as_u32), Some(4));
    let mut emb = [0.0f32; 4];
    g.lookup_token_embd_bf16(1, &mut emb).unwrap();
    assert_eq!(emb, [3.0, -0.5, 2.0, 8.0]);
    assert!(g.lookup_token_embd_bf16(2, &mut emb).is_err());

    let bad_path = dir.join("bad.gguf");
    let mut bad = Vec::new();
    bad.extend_from_slice(b"GGUF");
    bad.extend_from_slice(&3u32.to_le_bytes());
    bad.extend_from_slice(&99_000_000u64.to_le_bytes());
    bad.extend_from_slice(&0u64.to_le_bytes());
    std::fs::File::create(&bad_path).unwrap().write_all(&bad).unwrap();
    assert!(MappedGguf::open(&bad_path).is_err());

    let deep_path = dir.join("deep.gguf");
    let mut deep = Vec::new();
    deep.extend_from_slice(b"GGUF");
    deep.extend_from_slice(&3u32.to_le_bytes());
    deep.extend_from_slice(&0u64.to_le_bytes());
    deep.extend_from_slice(&1u64.to_le_bytes());
    let dk = b"nested";
    deep.extend_from_slice(&(dk.len() as u64).to_le_bytes());
    deep.extend_from_slice(dk);
    deep.extend_from_slice(&9u32.to_le_bytes());
    for _ in 0..8 {
        deep.extend_from_slice(&9u32.to_le_bytes());
        deep.extend_from_slice(&1u64.to_le_bytes());
    }
    deep.extend_from_slice(&4u32.to_le_bytes());
    deep.extend_from_slice(&0u64.to_le_bytes());
    std::fs::File::create(&deep_path).unwrap().write_all(&deep).unwrap();
    assert!(MappedGguf::open(&deep_path).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
