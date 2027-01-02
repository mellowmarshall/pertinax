use super::gguf::MappedGguf;

const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
const MAX_PLE_HEADS: usize = 32;

#[derive(Debug, Clone)]
pub struct PleParams {
    pub head_dim: usize,
    pub n_heads: usize,
    pub heads_per_ngram: usize,
    pub eos_token_id: i32,
    pub multipliers: [u64; 3],
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

pub fn validate_ple_ranges(gguf: &MappedGguf, ple: &PleParams) -> Result<(), String> {
    let (info, bytes) = gguf.tensor_bytes("per_layer_token_embd.weight")?;
    if ple.n_heads == 0
        || ple.n_heads > MAX_PLE_HEADS
        || ple.head_dim == 0
        || !ple.head_dim.is_multiple_of(32)
        || info.dtype != 20
        || info.dims.len() != 2
        || info.dims[0] != ple.head_dim
    {
        return Err("unexpected per_layer_token_embd layout".into());
    }
    if ple.head_offsets.len() < ple.n_heads || ple.head_vocab_sizes.len() < ple.n_heads {
        return Err("ple head metadata truncated".into());
    }
    let row_bytes = (ple.head_dim / 32).checked_mul(18).ok_or("ple row_bytes overflow")?;
    let total_rows = info.dims[1] as u64;
    for h in 0..ple.n_heads {
        let vocab = ple.head_vocab_sizes[h];
        if vocab == 0 {
            return Err(format!("zero ple head vocab size for head {h}"));
        }
        let end_row = ple.head_offsets[h].checked_add(vocab).ok_or("ple head range overflow")?;
        if end_row > total_rows {
            return Err(format!("ple head {h} range exceeds embedding table rows ({end_row} > {total_rows})"));
        }
        let end_bytes = usize::try_from(end_row).ok().and_then(|r| r.checked_mul(row_bytes)).ok_or("ple head byte offset overflow")?;
        if end_bytes > bytes.len() {
            return Err(format!("ple head {h} exceeds embedding tensor bytes"));
        }
    }
    Ok(())
}

pub fn prefetch_ple_rows(gguf: &MappedGguf, history: &[i32], start: usize, count: usize, ple: &PleParams) {
    let Ok((info, _)) = gguf.tensor_bytes("per_layer_token_embd.weight") else { return };
    if ple.head_dim == 0 || !ple.head_dim.is_multiple_of(32) {
        return;
    }
    let row_bytes = (ple.head_dim / 32) * 18;
    let eos = ple.eos_token_id;
    let (m0, m1, m2) = (ple.multipliers[0], ple.multipliers[1], ple.multipliers[2]);
    for i in 0..count {
        let idx = start + i;
        let cur = history[idx] as u64;
        let p1 = if idx >= 1 { history[idx - 1] } else { -1 };
        let p2 = if idx >= 2 { history[idx - 2] } else { -1 };
        let cut1 = p1 < 0 || p1 == eos;
        let c1 = if cut1 { eos as u64 } else { p1 as u64 };
        let cut2 = cut1 || p2 < 0 || p2 == eos;
        let c2 = if cut2 { eos as u64 } else { p2 as u64 };
        let mix2 = cur.wrapping_mul(m0) ^ c1.wrapping_mul(m1);
        let mix3 = mix2 ^ c2.wrapping_mul(m2);
        for h in 0..ple.n_heads {
            let vocab = ple.head_vocab_sizes[h];
            if vocab == 0 {
                continue;
            }
            let mixed = if h < ple.heads_per_ngram { mix2 } else { mix3 };
            let Some(row_u64) = (mixed % vocab).checked_add(ple.head_offsets[h]) else { continue };
            let Ok(r) = usize::try_from(row_u64) else { continue };
            let Some(byte_off) = r.checked_mul(row_bytes) else { continue };
            if byte_off.checked_add(row_bytes).is_some_and(|e| e <= info.nbytes) {
                gguf.prefetch_tensor_range(info, byte_off, row_bytes);
            }
        }
    }
}

pub fn compute_ple_embd(gguf: &MappedGguf, tok_cur: i32, tok_prev1: i32, tok_prev2: i32, ple: &PleParams, out: &mut [f32]) -> Result<(), String> {
    let (info, bytes) = gguf.tensor_bytes("per_layer_token_embd.weight")?;
    if ple.n_heads > MAX_PLE_HEADS || ple.head_dim == 0 || !ple.head_dim.is_multiple_of(32) || info.dtype != 20 || info.dims[0] != ple.head_dim || out.len() != ple.n_heads * ple.head_dim {
        return Err("unexpected per_layer_token_embd layout".into());
    }
    let eos = ple.eos_token_id;
    let c0 = tok_cur as u64;
    let cut1 = tok_prev1 < 0 || tok_prev1 == eos;
    let c1 = if cut1 { eos as u64 } else { tok_prev1 as u64 };
    let cut2 = cut1 || tok_prev2 < 0 || tok_prev2 == eos;
    let c2 = if cut2 { eos as u64 } else { tok_prev2 as u64 };

    let row_bytes = (ple.head_dim / 32) * 18;
    let m0 = ple.multipliers[0];
    let m1 = ple.multipliers[1];
    let m2 = ple.multipliers[2];
    let mix2 = c0.wrapping_mul(m0) ^ c1.wrapping_mul(m1);
    let mix3 = mix2 ^ c2.wrapping_mul(m2);

    let mut row_idxs = [0usize; MAX_PLE_HEADS];
    for (h, slot) in row_idxs.iter_mut().enumerate().take(ple.n_heads) {
        let vocab = ple.head_vocab_sizes[h];
        if vocab == 0 {
            return Err("zero ple head vocab size".into());
        }
        let mixed = if h < ple.heads_per_ngram { mix2 } else { mix3 };
        let row_u64 = (mixed % vocab).checked_add(ple.head_offsets[h]).ok_or("ple row index overflow")?;
        let r = usize::try_from(row_u64).map_err(|_| "ple row index usize overflow")?;
        let byte_off = r.checked_mul(row_bytes).ok_or("ple row offset overflow")?;
        if byte_off.checked_add(row_bytes).is_none_or(|e| e > bytes.len()) {
            return Err("ple row index out of bounds".into());
        }
        *slot = r;
        gguf.prefetch_tensor_range(info, byte_off, row_bytes);
    }
    for (h, &row_idx) in row_idxs.iter().enumerate().take(ple.n_heads) {
        let start = row_idx.checked_mul(row_bytes).ok_or("ple row offset overflow")?;
        let end = start.checked_add(row_bytes).ok_or("ple row end overflow")?;
        let row = bytes.get(start..end).ok_or("ple row index out of bounds")?;
        dequant_iq4_nl_row(row, &mut out[h * ple.head_dim..(h + 1) * ple.head_dim]);
    }
    Ok(())
}

pub fn fp16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x03FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut mm = m;
            let mut ee = 127 - 14;
            while (mm & 0x0400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            (s << 31) | (ee << 23) | ((mm & 0x03FF) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xFF << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

pub fn dequant_iq4_nl_row(src: &[u8], dst: &mut [f32]) {
    for (bi, blk) in src.as_chunks::<18>().0.iter().enumerate() {
        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let base = bi * 32;
        for j in 0..16 {
            let q = blk[2 + j];
            dst[base + j] = d * (KVALUES_IQ4NL[(q & 0x0F) as usize] as f32);
            dst[base + j + 16] = d * (KVALUES_IQ4NL[(q >> 4) as usize] as f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn fp16_and_iq4_nl_dequant_accuracy() {
        assert_eq!(fp16_to_f32(0x0000), 0.0);
        assert_eq!(fp16_to_f32(0x3C00), 1.0);
        assert_eq!(fp16_to_f32(0xBC00), -1.0);
        assert!((fp16_to_f32(0x3800) - 0.5).abs() < 1e-6);
        assert!(fp16_to_f32(0x0001) > 0.0 && fp16_to_f32(0x0001) < 1e-6);
        assert!(fp16_to_f32(0x7C00).is_infinite());

        let mut blk = [0u8; 18];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for j in 0..16 {
            blk[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let mut out = [0.0f32; 32];
        dequant_iq4_nl_row(&blk, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], KVALUES_IQ4NL[j] as f32);
            assert_eq!(out[j + 16], KVALUES_IQ4NL[15 - j] as f32);
        }
    }

    #[test]
    fn validate_ple_ranges_rejects_overflow_and_oob() {
        let uniq = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("pertinax-ple-test-{uniq}"));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        let tname = b"per_layer_token_embd.weight";
        buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        buf.extend_from_slice(tname);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(&20i32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.resize(buf.len() + 8 * 18, 0);
        std::fs::File::create(&path).unwrap().write_all(&buf).unwrap();

        let g = MappedGguf::open(&path).unwrap();
        let ok_ple = PleParams {
            head_dim: 32,
            n_heads: 2,
            heads_per_ngram: 1,
            eos_token_id: 0,
            multipliers: [3, 5, 7],
            head_offsets: vec![0, 4],
            head_vocab_sizes: vec![4, 4],
        };
        assert!(validate_ple_ranges(&g, &ok_ple).is_ok());

        let oob_ple = PleParams { head_offsets: vec![0, 5], ..ok_ple.clone() };
        assert!(validate_ple_ranges(&g, &oob_ple).is_err());

        let ovf_ple = PleParams { head_offsets: vec![u64::MAX - 1, 0], ..ok_ple };
        assert!(validate_ple_ranges(&g, &ovf_ple).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
