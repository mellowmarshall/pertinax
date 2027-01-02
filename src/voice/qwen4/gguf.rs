use std::collections::HashMap;
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_GGUF_STR: usize = 16 * 1024 * 1024;
const MAX_GGUF_ARR: usize = 4_000_000;
const MAX_GGUF_TENSORS: usize = 1_000_000;
const MAX_GGUF_KV: usize = 1_000_000;
const MAX_GGUF_SHARDS: usize = 64;

#[derive(Debug, Clone)]
pub enum GgufVal {
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    F64(f64),
    ArrU32(Vec<u32>),
    ArrI32(Vec<i32>),
    ArrU64(Vec<u64>),
    ArrBool(Vec<bool>),
    ArrStr(Vec<String>),
    Skipped,
}

impl GgufVal {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            GgufVal::U32(v) => Some(v),
            GgufVal::I32(v) if v >= 0 => Some(v as u32),
            GgufVal::U64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufVal::F32(v) => Some(v),
            GgufVal::F64(v) => Some(v as f32),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub shard_idx: usize,
    pub dtype: i32,
    pub dims: Vec<usize>,
    pub offset: usize,
    pub nbytes: usize,
}

pub struct MmapFile {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

impl MmapFile {
    pub fn open(path: &Path) -> Result<MmapFile, String> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file() || meta.uid() != unsafe { libc::geteuid() } {
            return Err(format!("{} is not a regular file owned by current user", path.display()));
        }
        let len = usize::try_from(meta.len()).map_err(|_| "gguf file too large")?;
        if len < 24 {
            return Err("gguf file truncated".into());
        }
        let mapped = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0) };
        if mapped == libc::MAP_FAILED {
            return Err(format!("mmap {}: {}", path.display(), std::io::Error::last_os_error()));
        }
        Ok(MmapFile { ptr: mapped as *const u8, len })
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn release_pages(&self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::madvise(self.ptr as *mut libc::c_void, self.len, libc::MADV_DONTNEED);
            }
        }
    }

    pub fn prefetch_range(&self, offset: usize, len: usize) {
        if self.ptr.is_null() || offset >= self.len || len == 0 {
            return;
        }
        let page = 4096usize;
        let start = offset & !(page - 1);
        let end = (offset + len).min(self.len);
        unsafe {
            libc::madvise(self.ptr.add(start) as *mut libc::c_void, end - start, libc::MADV_WILLNEED);
        }
    }
}

pub struct MappedGguf {
    shards: Vec<MmapFile>,
    data_starts: Vec<usize>,
    pub kv: HashMap<String, GgufVal>,
    pub tensors: HashMap<String, TensorInfo>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("gguf offset overflow")?;
        if end > self.buf.len() {
            return Err("unexpected eof in gguf".into());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn str(&mut self) -> Result<String, String> {
        let n = usize::try_from(self.u64()?).map_err(|_| "string length overflow")?;
        if n > MAX_GGUF_STR {
            return Err("gguf string exceeds limit".into());
        }
        let b = self.take(n)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
}

fn read_val(c: &mut Cursor<'_>, vtype: u32, keep_str_arr: bool) -> Result<GgufVal, String> {
    match vtype {
        0 | 1 | 7 => {
            let _ = c.u8()?;
            Ok(GgufVal::Skipped)
        }
        2 | 3 => {
            let _ = c.u16()?;
            Ok(GgufVal::Skipped)
        }
        4 => Ok(GgufVal::U32(c.u32()?)),
        5 => Ok(GgufVal::I32(c.i32()?)),
        6 => Ok(GgufVal::F32(c.f32()?)),
        8 => {
            let _ = c.str()?;
            Ok(GgufVal::Skipped)
        }
        10 => Ok(GgufVal::U64(c.u64()?)),
        11 => {
            let _ = c.u64()?;
            Ok(GgufVal::Skipped)
        }
        12 => Ok(GgufVal::F64(f64::from_le_bytes(c.take(8)?.try_into().unwrap()))),
        9 => {
            let et = c.u32()?;
            let n = usize::try_from(c.u64()?).map_err(|_| "array length overflow")?;
            if n > MAX_GGUF_ARR {
                return Err("gguf array exceeds limit".into());
            }
            match et {
                4 => {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(c.u32()?);
                    }
                    Ok(GgufVal::ArrU32(v))
                }
                5 => {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(c.i32()?);
                    }
                    Ok(GgufVal::ArrI32(v))
                }
                7 => {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(c.u8()? != 0);
                    }
                    Ok(GgufVal::ArrBool(v))
                }
                8 => {
                    if keep_str_arr {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(c.str()?);
                        }
                        Ok(GgufVal::ArrStr(v))
                    } else {
                        for _ in 0..n {
                            let slen = usize::try_from(c.u64()?).map_err(|_| "str len overflow")?;
                            c.take(slen)?;
                        }
                        Ok(GgufVal::Skipped)
                    }
                }
                10 => {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(c.u64()?);
                    }
                    Ok(GgufVal::ArrU64(v))
                }
                _ => {
                    for _ in 0..n {
                        let _ = read_val(c, et, false)?;
                    }
                    Ok(GgufVal::Skipped)
                }
            }
        }
        other => Err(format!("unsupported gguf value type {other}")),
    }
}

pub fn ggml_tensor_nbytes(dtype: i32, dims: &[usize]) -> Result<usize, String> {
    let ne0 = *dims.first().ok_or("empty tensor dims")?;
    let rows: usize = dims[1..].iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or("tensor rows overflow")?;
    let (bs, bb) = match dtype {
        0 => (1usize, 4usize),
        1 | 30 => (1, 2),
        8 => (32, 34),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        20 => (32, 18),
        42 => (64, 18),
        other => return Err(format!("unsupported ggml dtype {other}")),
    };
    if !ne0.is_multiple_of(bs) {
        return Err(format!("ne0 {ne0} not divisible by block size {bs} for dtype {dtype}"));
    }
    let row_bytes = (ne0 / bs).checked_mul(bb).ok_or("row bytes overflow")?;
    row_bytes.checked_mul(rows).ok_or_else(|| "tensor bytes overflow".into())
}

fn discover_shards(first: &Path) -> Vec<PathBuf> {
    let name = first.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if let Some(idx) = name.find("-00001-of-") {
        let prefix = &name[..idx];
        let rest = &name[idx + "-00001-of-".len()..];
        if rest.len() >= 5 && rest.ends_with(".gguf") && let Ok(total) = rest[..5].parse::<usize>() && (2..=MAX_GGUF_SHARDS).contains(&total) {
            let parent = first.parent().unwrap_or_else(|| Path::new("."));
            let mut out = Vec::with_capacity(total);
            for i in 1..=total {
                out.push(parent.join(format!("{prefix}-{i:05}-of-{total:05}.gguf")));
            }
            return out;
        }
    }
    vec![first.to_path_buf()]
}

impl MappedGguf {
    pub fn open(first_shard: &Path) -> Result<MappedGguf, String> {
        let paths = discover_shards(first_shard);
        let mut shards = Vec::with_capacity(paths.len());
        let mut data_starts = Vec::with_capacity(paths.len());
        let mut kv = HashMap::new();
        let mut tensors = HashMap::new();

        for (si, path) in paths.iter().enumerate() {
            let mmap = MmapFile::open(path)?;
            let mut c = Cursor { buf: mmap.as_bytes(), pos: 0 };
            if c.take(4)? != GGUF_MAGIC {
                return Err(format!("{} is not a GGUF file", path.display()));
            }
            let ver = c.u32()?;
            if !(2..=3).contains(&ver) {
                return Err(format!("unsupported gguf version {ver}"));
            }
            let n_tensors = usize::try_from(c.u64()?).map_err(|_| "n_tensors overflow")?;
            let n_kv = usize::try_from(c.u64()?).map_err(|_| "n_kv overflow")?;
            if n_tensors > MAX_GGUF_TENSORS || n_kv > MAX_GGUF_KV {
                return Err("gguf header counts exceed limit".into());
            }
            let mut alignment = 32usize;
            for _ in 0..n_kv {
                let key = c.str()?;
                let vt = c.u32()?;
                let keep_strs = matches!(key.as_str(), "tokenizer.ggml.tokens" | "tokenizer.ggml.merges");
                let val = read_val(&mut c, vt, keep_strs)?;
                if key == "general.alignment" && let Some(a) = val.as_u32() && a > 0 {
                    alignment = a as usize;
                }
                if si == 0 || !kv.contains_key(&key) {
                    kv.insert(key, val);
                }
            }
            let mut local_tensors = Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let name = c.str()?;
                let nd = c.u32()? as usize;
                if nd == 0 || nd > 4 {
                    return Err(format!("invalid tensor rank {nd} for {name}"));
                }
                let mut dims = Vec::with_capacity(nd);
                for _ in 0..nd {
                    dims.push(usize::try_from(c.u64()?).map_err(|_| "dim overflow")?);
                }
                let dtype = c.i32()?;
                let offset = usize::try_from(c.u64()?).map_err(|_| "offset overflow")?;
                let nbytes = ggml_tensor_nbytes(dtype, &dims)?;
                local_tensors.push((name, TensorInfo { shard_idx: si, dtype, dims, offset, nbytes }));
            }
            let data_start = c.pos.div_ceil(alignment) * alignment;
            let data_len = mmap.as_bytes().len().saturating_sub(data_start);
            for (name, info) in local_tensors {
                if info.offset.checked_add(info.nbytes).is_none_or(|e| e > data_len) {
                    return Err(format!("tensor {name} exceeds shard size"));
                }
                tensors.insert(name, info);
            }
            data_starts.push(data_start);
            shards.push(mmap);
        }
        Ok(MappedGguf { shards, data_starts, kv, tensors })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let info = self.tensors.get(name).ok_or_else(|| format!("missing gguf tensor `{name}`"))?;
        let base = self.data_starts[info.shard_idx] + info.offset;
        let bytes = &self.shards[info.shard_idx].as_bytes()[base..base + info.nbytes];
        Ok((info, bytes))
    }

    pub fn lookup_token_embd_bf16(&self, token_id: i32, out: &mut [f32]) -> Result<(), String> {
        let (info, bytes) = self.tensor_bytes("token_embd.weight")?;
        if info.dims.len() < 2 {
            return Err("unexpected token_embd rank".into());
        }
        let n_embd = info.dims[0];
        let n_vocab = info.dims[1];
        if info.dtype != 30 || out.len() != n_embd {
            return Err("unexpected token_embd dtype or length".into());
        }
        let tid = usize::try_from(token_id).ok().filter(|&v| v < n_vocab).ok_or("token_id out of range")?;
        let start = tid.checked_mul(n_embd).and_then(|v| v.checked_mul(2)).ok_or("token_embd offset overflow")?;
        let end = start.checked_add(n_embd * 2).ok_or("token_embd end overflow")?;
        let row = bytes.get(start..end).ok_or("token_embd slice out of range")?;
        for (dst, &ch) in out.iter_mut().zip(row.as_chunks::<2>().0) {
            let bits = u16::from_le_bytes(ch);
            *dst = f32::from_bits((bits as u32) << 16);
        }
        Ok(())
    }

    pub fn release_weight_shard_pages(&self) {
        if let Some(s0) = self.shards.first() {
            s0.release_pages();
        }
    }

    pub fn prefetch_tensor_range(&self, info: &TensorInfo, rel_off: usize, len: usize) {
        let base_off = self.data_starts[info.shard_idx] + info.offset;
        self.shards[info.shard_idx].prefetch_range(base_off.saturating_add(rel_off), len);
    }
}

#[cfg(test)]
mod tests;
