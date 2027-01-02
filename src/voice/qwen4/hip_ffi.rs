use super::ffi_types::{Qwen4Config, Qwen4HipInfo, Qwen4WeightsDesc};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};

type CreateFn = unsafe extern "C" fn(*const Qwen4Config, *const Qwen4WeightsDesc, *mut c_char, usize) -> *mut c_void;
type ResetFn = unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> i32;
type SavePrefixFn = unsafe extern "C" fn(*mut c_void, i32, *mut c_char, usize) -> i32;
type RestorePrefixFn = unsafe extern "C" fn(*mut c_void, *mut i32, *mut c_char, usize) -> i32;
type DecodeFn = unsafe extern "C" fn(*mut c_void, i32, *const f32, *const f32, *const u32, *mut i32, *mut f32, *mut c_char, usize) -> i32;
type PrefillFn = unsafe extern "C" fn(*mut c_void, i32, i32, *const f32, *const f32, i32, *const u32, *mut i32, *mut f32, *mut c_char, usize) -> i32;
type MtpDraftFn = unsafe extern "C" fn(*mut c_void, i32, i32, *const f32, *mut i32, *mut c_char, usize) -> i32;
type MtpVerifyFn = unsafe extern "C" fn(*mut c_void, i32, i32, *const f32, *const f32, *mut i32, *mut c_char, usize) -> i32;
type MtpCommitFn = unsafe extern "C" fn(*mut c_void, i32, i32, i32, *mut c_char, usize) -> i32;
type InfoFn = unsafe extern "C" fn(*const c_void, *mut Qwen4HipInfo) -> i32;
type DestroyFn = unsafe extern "C" fn(*mut c_void);

pub struct Qwen4HipLib {
    handle: *mut c_void,
    create_fn: CreateFn,
    reset_fn: ResetFn,
    save_prefix_fn: SavePrefixFn,
    restore_prefix_fn: RestorePrefixFn,
    decode_fn: DecodeFn,
    prefill_fn: PrefillFn,
    mtp_draft_fn: MtpDraftFn,
    mtp_verify_fn: MtpVerifyFn,
    mtp_commit_fn: MtpCommitFn,
    info_fn: InfoFn,
    destroy_fn: DestroyFn,
}

unsafe impl Send for Qwen4HipLib {}
unsafe impl Sync for Qwen4HipLib {}

impl Drop for Qwen4HipLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
        }
    }
}

fn dl_err() -> String {
    let p = unsafe { libc::dlerror() };
    if p.is_null() {
        "unknown dlopen error".into()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
    let ptr = unsafe { libc::dlsym(handle, name.as_ptr() as *const c_char) };
    if ptr.is_null() {
        return Err(format!("missing symbol {}: {}", String::from_utf8_lossy(name), dl_err()));
    }
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

pub fn default_qwen4_lib_candidates(explicit: Option<&Path>) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    if let Some(p) = explicit {
        if !p.is_absolute() {
            return Err(format!("--hip-lib path must be absolute: {}", p.display()));
        }
        out.push(p.to_path_buf());
        return Ok(out);
    }
    if let Ok(env) = std::env::var("PERTINAX_QWEN4_HIP_LIB")
        && !env.trim().is_empty()
    {
        let p = PathBuf::from(env.trim());
        if !p.is_absolute() {
            return Err(format!("PERTINAX_QWEN4_HIP_LIB must be an absolute path: {}", p.display()));
        }
        out.push(p);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join("libqwen4_hip.so"));
        if let Some(parent) = dir.parent() {
            out.push(parent.join("lib").join("libqwen4_hip.so"));
            out.push(parent.join("native").join("qwen4_hip").join("libqwen4_hip.so"));
            if let Some(grandparent) = parent.parent() {
                out.push(grandparent.join("native").join("qwen4_hip").join("libqwen4_hip.so"));
            }
        }
    }
    Ok(out)
}

impl Qwen4HipLib {
    pub fn load(path: &Path) -> Result<Qwen4HipLib, String> {
        let cpath = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| "invalid library path")?;
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(format!("dlopen {}: {}", path.display(), dl_err()));
        }
        let loaded = (|| -> Result<Qwen4HipLib, String> {
            unsafe {
                Ok(Qwen4HipLib {
                    handle,
                    create_fn: load_sym(handle, b"qwen4_hip_create\0")?,
                    reset_fn: load_sym(handle, b"qwen4_hip_reset\0")?,
                    save_prefix_fn: load_sym(handle, b"qwen4_hip_save_prefix\0")?,
                    restore_prefix_fn: load_sym(handle, b"qwen4_hip_restore_prefix\0")?,
                    decode_fn: load_sym(handle, b"qwen4_hip_step_decode\0")?,
                    prefill_fn: load_sym(handle, b"qwen4_hip_prefill_batch\0")?,
                    mtp_draft_fn: load_sym(handle, b"qwen4_hip_mtp_draft\0")?,
                    mtp_verify_fn: load_sym(handle, b"qwen4_hip_mtp_verify\0")?,
                    mtp_commit_fn: load_sym(handle, b"qwen4_hip_mtp_commit\0")?,
                    info_fn: load_sym(handle, b"qwen4_hip_info\0")?,
                    destroy_fn: load_sym(handle, b"qwen4_hip_destroy\0")?,
                })
            }
        })();
        if loaded.is_err() {
            unsafe {
                libc::dlclose(handle);
            }
        }
        loaded
    }
}

pub struct Qwen4Hip {
    ptr: *mut c_void,
    lib: Qwen4HipLib,
    n_embd: usize,
    n_vocab: usize,
}

unsafe impl Send for Qwen4Hip {}

impl Drop for Qwen4Hip {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                (self.lib.destroy_fn)(self.ptr);
            }
        }
    }
}

fn cstr_err(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

impl Qwen4Hip {
    pub fn create(lib: Qwen4HipLib, cfg: &Qwen4Config, weights: &Qwen4WeightsDesc) -> Result<Qwen4Hip, String> {
        let mut err = [0 as c_char; 512];
        let ptr = unsafe { (lib.create_fn)(cfg, weights, err.as_mut_ptr(), err.len()) };
        if ptr.is_null() {
            return Err(format!("qwen4_hip_create failed: {}", cstr_err(&err)));
        }
        Ok(Qwen4Hip { ptr, lib, n_embd: cfg.n_embd as usize, n_vocab: cfg.n_vocab as usize })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        let mut err = [0 as c_char; 512];
        let rc = unsafe { (self.lib.reset_fn)(self.ptr, err.as_mut_ptr(), err.len()) };
        if rc != 0 { Err(cstr_err(&err)) } else { Ok(()) }
    }

    pub fn save_prefix(&mut self, prefix_len: i32) -> Result<(), String> {
        let mut err = [0 as c_char; 512];
        let rc = unsafe { (self.lib.save_prefix_fn)(self.ptr, prefix_len, err.as_mut_ptr(), err.len()) };
        if rc != 0 { Err(cstr_err(&err)) } else { Ok(()) }
    }

    pub fn restore_prefix(&mut self) -> Result<i32, String> {
        let mut err = [0 as c_char; 512];
        let mut out_len = 0i32;
        let rc = unsafe { (self.lib.restore_prefix_fn)(self.ptr, &mut out_len, err.as_mut_ptr(), err.len()) };
        if rc != 0 { Err(cstr_err(&err)) } else { Ok(out_len) }
    }

    pub fn step_decode(
        &mut self,
        pos: i32,
        tok_embd: &[f32],
        ple_embd: &[f32],
        vocab_mask: Option<&[u32]>,
        out_logits: Option<&mut [f32]>,
    ) -> Result<i32, String> {
        if tok_embd.len() < self.n_embd || ple_embd.len() < self.n_embd {
            return Err("step_decode input buffer too small".into());
        }
        let mask_words = self.n_vocab.div_ceil(32);
        if vocab_mask.is_some_and(|m| m.len() < mask_words) || out_logits.as_ref().is_some_and(|l| l.len() < self.n_vocab) {
            return Err("step_decode output or mask buffer too small".into());
        }
        let mut err = [0 as c_char; 512];
        let mut argmax = 0i32;
        let mptr = vocab_mask.map_or(std::ptr::null(), |m| m.as_ptr());
        let lptr = out_logits.map_or(std::ptr::null_mut(), |l| l.as_mut_ptr());
        let rc = unsafe {
            (self.lib.decode_fn)(self.ptr, pos, tok_embd.as_ptr(), ple_embd.as_ptr(), mptr, &mut argmax, lptr, err.as_mut_ptr(), err.len())
        };
        if rc != 0 { Err(cstr_err(&err)) } else { Ok(argmax) }
    }

    pub fn prefill_batch(&mut self, pos0: i32, n_tokens: i32, tok_embds: &[f32], ple_embds: &[f32], compute_last: bool) -> Result<i32, String> {
        let need = usize::try_from(n_tokens).ok().and_then(|n| n.checked_mul(self.n_embd)).ok_or("prefill_batch size overflow")?;
        if tok_embds.len() < need || ple_embds.len() < need {
            return Err("prefill_batch input buffer too small".into());
        }
        let mut err = [0 as c_char; 512];
        let mut argmax = 0i32;
        let rc = unsafe {
            (self.lib.prefill_fn)(
                self.ptr,
                pos0,
                n_tokens,
                tok_embds.as_ptr(),
                ple_embds.as_ptr(),
                i32::from(compute_last),
                std::ptr::null(),
                &mut argmax,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 { Err(cstr_err(&err)) } else { Ok(argmax) }
    }

    pub fn mtp_draft(&mut self, pos: i32, from_trunk_pending: bool, tok_embd: &[f32]) -> Result<i32, String> {
        if tok_embd.len() < self.n_embd {
            return Err("mtp_draft input buffer too small".into());
        }
        let mut err = [0 as c_char; 512];
        let mut out_id = 0i32;
        let rc = unsafe {
            (self.lib.mtp_draft_fn)(self.ptr, pos, i32::from(from_trunk_pending), tok_embd.as_ptr(), &mut out_id, err.as_mut_ptr(), err.len())
        };
        if rc != 0 { Err(cstr_err(&err)) } else { Ok(out_id) }
    }

    pub fn mtp_verify(&mut self, pos0: i32, tok_embds: &[f32], ple_embds: &[f32], out_ids: &mut [i32]) -> Result<(), String> {
        let need = out_ids.len().checked_mul(self.n_embd).ok_or("mtp_verify size overflow")?;
        if out_ids.is_empty() || tok_embds.len() < need || ple_embds.len() < need {
            return Err("mtp_verify buffer too small".into());
        }
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            (self.lib.mtp_verify_fn)(
                self.ptr,
                pos0,
                out_ids.len() as i32,
                tok_embds.as_ptr(),
                ple_embds.as_ptr(),
                out_ids.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 { Err(cstr_err(&err)) } else { Ok(()) }
    }

    pub fn mtp_commit(&mut self, pos0: i32, n_committed: i32, n_verified: i32) -> Result<(), String> {
        let mut err = [0 as c_char; 512];
        let rc = unsafe { (self.lib.mtp_commit_fn)(self.ptr, pos0, n_committed, n_verified, err.as_mut_ptr(), err.len()) };
        if rc != 0 { Err(cstr_err(&err)) } else { Ok(()) }
    }

    pub fn info(&self) -> Qwen4HipInfo {
        let mut out = Qwen4HipInfo::default();
        unsafe {
            let _ = (self.lib.info_fn)(self.ptr, &mut out);
        }
        out
    }
}

#[cfg(test)]
mod tests;
