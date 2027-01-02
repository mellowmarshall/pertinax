use crate::bundle::sha256::Sha256;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Clone)]
pub struct TensorView {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub len: usize,
}

pub struct MappedSafetensors {
    ptr: *const u8,
    len: usize,
    data_start: usize,
    pub tensors: HashMap<String, TensorView>,
}

unsafe impl Send for MappedSafetensors {}
unsafe impl Sync for MappedSafetensors {}

impl Drop for MappedSafetensors {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

pub enum F32Tensor<'a> {
    Borrowed(&'a [f32]),
    Owned(Vec<f32>),
}

impl F32Tensor<'_> {
    pub fn as_ptr(&self) -> *const f32 {
        match self {
            F32Tensor::Borrowed(s) => s.as_ptr(),
            F32Tensor::Owned(v) => v.as_ptr(),
        }
    }

    pub fn is_empty(&self) -> bool {
        match self {
            F32Tensor::Borrowed(s) => s.is_empty(),
            F32Tensor::Owned(v) => v.is_empty(),
        }
    }
}

impl MappedSafetensors {
    pub fn open_verified(path: &Path, expected_sha256: Option<&str>) -> Result<MappedSafetensors, String> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file() || meta.uid() != unsafe { libc::geteuid() } {
            return Err(format!("{} is not a regular file owned by this user", path.display()));
        }
        let len = usize::try_from(meta.len()).map_err(|_| "safetensors file too large")?;
        if len < 8 {
            return Err("safetensors file truncated".into());
        }
        let mapped = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0) };
        if mapped == libc::MAP_FAILED {
            return Err(format!("mmap {}: {}", path.display(), std::io::Error::last_os_error()));
        }
        let mut guard = MappedSafetensors { ptr: mapped as *const u8, len, data_start: 0, tensors: HashMap::new() };
        let bytes = unsafe { std::slice::from_raw_parts(guard.ptr, guard.len) };
        if let Some(expected) = expected_sha256 {
            let mut hasher = Sha256::default();
            hasher.update(bytes);
            let actual = hasher.hex();
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(format!("weights sha256 mismatch: got {actual}, expected {expected}"));
            }
        }
        let header_len = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).map_err(|_| "header length overflow")?;
        if header_len == 0 || header_len > MAX_HEADER_BYTES || 8 + header_len > len {
            return Err("invalid safetensors header length".into());
        }
        let header_val: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len]).map_err(|e| format!("invalid safetensors header: {e}"))?;
        let Some(obj) = header_val.as_object() else {
            return Err("safetensors header is not a JSON object".into());
        };
        let data_start = 8 + header_len;
        let data_len = len - data_start;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let info: RawTensorInfo = serde_json::from_value(v.clone()).map_err(|e| format!("tensor {k}: {e}"))?;
            let [s, e] = info.data_offsets;
            if s > e || e > data_len {
                return Err(format!("tensor {k} offsets out of range"));
            }
            let elem_bytes = match info.dtype.as_str() {
                "F32" => 4usize,
                "F16" | "BF16" => 2usize,
                other => return Err(format!("unsupported dtype {other} for tensor {k}")),
            };
            let elems = info.shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| format!("shape overflow for {k}"))?;
            let expected_bytes = elems.checked_mul(elem_bytes).ok_or_else(|| format!("byte size overflow for {k}"))?;
            if e - s != expected_bytes {
                return Err(format!("tensor {k} size {} != expected {expected_bytes}", e - s));
            }
            tensors.insert(k.clone(), TensorView { dtype: info.dtype, shape: info.shape, offset: s, len: e - s });
        }
        guard.data_start = data_start;
        guard.tensors = tensors;
        Ok(guard)
    }

    pub fn tensor_f32(&self, name: &str, expected_shape: &[usize]) -> Result<F32Tensor<'_>, String> {
        let view = self.tensors.get(name).ok_or_else(|| format!("missing tensor `{name}`"))?;
        if view.dtype != "F32" {
            return Err(format!("tensor `{name}` dtype {} != F32", view.dtype));
        }
        if view.shape != expected_shape {
            return Err(format!("tensor `{name}` shape {:?} != {:?}", view.shape, expected_shape));
        }
        let data_ptr = unsafe { self.ptr.add(self.data_start + view.offset) };
        let raw = unsafe { std::slice::from_raw_parts(data_ptr, view.len) };
        if (data_ptr as usize).is_multiple_of(std::mem::align_of::<f32>()) && cfg!(target_endian = "little") {
            let slice = unsafe { std::slice::from_raw_parts(data_ptr as *const f32, view.len / 4) };
            if slice.iter().any(|v| !v.is_finite()) {
                return Err(format!("non-finite weight in tensor `{name}`"));
            }
            return Ok(F32Tensor::Borrowed(slice));
        }
        let mut out = Vec::with_capacity(view.len / 4);
        let (chunks, _) = raw.as_chunks::<4>();
        for &chunk in chunks {
            let v = f32::from_le_bytes(chunk);
            if !v.is_finite() {
                return Err(format!("non-finite weight in tensor `{name}`"));
            }
            out.push(v);
        }
        Ok(F32Tensor::Owned(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn reads_valid_safetensors_and_rejects_nan() {
        let dir = std::env::temp_dir().join(format!("pertinax-st-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.safetensors");
        let hdr = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr).unwrap();
        f.write_all(&1.5f32.to_le_bytes()).unwrap();
        f.write_all(&(-2.25f32).to_le_bytes()).unwrap();
        drop(f);
        let st = MappedSafetensors::open_verified(&path, None).unwrap();
        let got = st.tensor_f32("w", &[2]).unwrap();
        let vals = unsafe { std::slice::from_raw_parts(got.as_ptr(), 2) };
        assert_eq!(vals, &[1.5, -2.25]);
        assert!(st.tensor_f32("w", &[3]).is_err());

        let nan_path = dir.join("nan.safetensors");
        let mut nf = std::fs::File::create(&nan_path).unwrap();
        nf.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        nf.write_all(hdr).unwrap();
        nf.write_all(&f32::NAN.to_le_bytes()).unwrap();
        nf.write_all(&1.0f32.to_le_bytes()).unwrap();
        drop(nf);
        let st_nan = MappedSafetensors::open_verified(&nan_path, None).unwrap();
        assert!(st_nan.tensor_f32("w", &[2]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
