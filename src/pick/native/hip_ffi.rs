use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};

#[repr(C)]
pub struct EttinConfig {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub local_half_window: i32,
    pub global_every_n: i32,
    pub max_seq_len: i32,
    pub max_chunk_pairs: i32,
    pub max_chunk_tokens: i32,
    pub max_total_pairs: i32,
    pub use_cls_pooling: i32,
    pub set_dim: i32,
    pub set_heads: i32,
    pub set_layers: i32,
    pub set_ffn: i32,
    pub enable_graphs: i32,
    pub norm_eps: f32,
    pub rope_theta: f32,
}

#[repr(C)]
pub struct EttinLayerWeights {
    pub attn_norm: *const f32,
    pub wqkv: *const f32,
    pub wo: *const f32,
    pub mlp_norm: *const f32,
    pub wi: *const f32,
    pub wo_mlp: *const f32,
}

#[repr(C)]
pub struct EttinSetLayerWeights {
    pub norm1_w: *const f32,
    pub norm1_b: *const f32,
    pub in_proj_w: *const f32,
    pub in_proj_b: *const f32,
    pub out_proj_w: *const f32,
    pub out_proj_b: *const f32,
    pub norm2_w: *const f32,
    pub norm2_b: *const f32,
    pub lin1_w: *const f32,
    pub lin1_b: *const f32,
    pub lin2_w: *const f32,
    pub lin2_b: *const f32,
}

#[repr(C)]
pub struct EttinWeights {
    pub tok_embeddings: *const f32,
    pub emb_norm: *const f32,
    pub final_norm: *const f32,
    pub layers: *const EttinLayerWeights,
    pub dense_w: *const f32,
    pub norm_w: *const f32,
    pub norm_b: *const f32,
    pub base_out_w: *const f32,
    pub base_out_b: *const f32,
    pub proj_w: *const f32,
    pub proj_b: *const f32,
    pub none_vec: *const f32,
    pub none_logit: *const f32,
    pub set_layers: *const EttinSetLayerWeights,
    pub delta_w: *const f32,
    pub delta_b: *const f32,
}

#[repr(C)]
pub struct EttinChunkDesc {
    pub input_ids: *const i32,
    pub seq_lens: *const i32,
    pub batch_size: i32,
    pub seq_len: i32,
}

#[repr(C)]
pub struct EttinHipInfo {
    pub vram_weights_bytes: u64,
    pub vram_workspace_bytes: u64,
    pub graphs_enabled: i32,
    pub cached_graphs: i32,
    pub device_name: [c_char; 128],
    pub arch_name: [c_char; 64],
}

type CreateFn = unsafe extern "C" fn(*const EttinConfig, *const EttinWeights, *mut c_char, usize) -> *mut c_void;
type ScoreFn = unsafe extern "C" fn(
    *mut c_void,
    *const EttinChunkDesc,
    i32,
    *const i32,
    i32,
    *const i32,
    i32,
    *mut f32,
    i32,
    *mut c_char,
    usize,
) -> i32;
type InfoFn = unsafe extern "C" fn(*const c_void, *mut EttinHipInfo) -> i32;
type DestroyFn = unsafe extern "C" fn(*mut c_void);

pub struct HipLib {
    handle: *mut c_void,
    create_fn: CreateFn,
    score_fn: ScoreFn,
    info_fn: InfoFn,
    destroy_fn: DestroyFn,
}

unsafe impl Send for HipLib {}
unsafe impl Sync for HipLib {}

impl Drop for HipLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
        }
    }
}

fn dl_err() -> String {
    unsafe {
        let p = libc::dlerror();
        if p.is_null() { "unknown dlerror".into() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
    let cname = CStr::from_bytes_with_nul(name).map_err(|_| "invalid symbol name")?;
    let ptr = unsafe { libc::dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("missing symbol {}: {}", cname.to_string_lossy(), dl_err()));
    }
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

pub fn default_hip_lib_candidates(explicit: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(p) = explicit {
        out.push(p.to_path_buf());
        return out;
    }
    if let Ok(env) = std::env::var("PERTINAX_HIP_LIB")
        && !env.trim().is_empty()
    {
        out.push(PathBuf::from(env.trim()));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join("libettin_hip.so"));
        if let Some(parent) = dir.parent() {
            out.push(parent.join("lib").join("libettin_hip.so"));
            out.push(parent.join("native").join("ettin_hip").join("libettin_hip.so"));
        }
    }
    out.push(PathBuf::from("native/ettin_hip/libettin_hip.so"));
    out
}

impl HipLib {
    pub fn load(path: &Path) -> Result<HipLib, String> {
        let cpath = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| "invalid library path")?;
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(format!("dlopen {}: {}", path.display(), dl_err()));
        }
        let loaded = (|| -> Result<HipLib, String> {
            let create_fn: CreateFn = unsafe { load_sym(handle, b"ettin_hip_create\0")? };
            let score_fn: ScoreFn = unsafe { load_sym(handle, b"ettin_hip_score\0")? };
            let info_fn: InfoFn = unsafe { load_sym(handle, b"ettin_hip_info\0")? };
            let destroy_fn: DestroyFn = unsafe { load_sym(handle, b"ettin_hip_destroy\0")? };
            Ok(HipLib { handle, create_fn, score_fn, info_fn, destroy_fn })
        })();
        if loaded.is_err() {
            unsafe {
                libc::dlclose(handle);
            }
        }
        loaded
    }
}

pub struct HipEngine {
    lib: HipLib,
    ptr: *mut c_void,
}

unsafe impl Send for HipEngine {}

impl Drop for HipEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                (self.lib.destroy_fn)(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct HipRuntimeInfo {
    pub vram_weights_bytes: u64,
    pub vram_workspace_bytes: u64,
    pub graphs_enabled: bool,
    pub cached_graphs: i32,
    pub device_name: String,
    pub arch_name: String,
}

fn cstr_buf(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

impl HipEngine {
    pub fn create(lib: HipLib, cfg: &EttinConfig, weights: &EttinWeights) -> Result<HipEngine, String> {
        let mut err_buf = [0 as c_char; 512];
        let ptr = unsafe { (lib.create_fn)(cfg, weights, err_buf.as_mut_ptr(), err_buf.len()) };
        if ptr.is_null() {
            let msg = cstr_buf(&err_buf);
            return Err(if msg.is_empty() { "ettin_hip_create failed".into() } else { msg });
        }
        Ok(HipEngine { lib, ptr })
    }

    pub fn score(
        &mut self,
        chunks: &[EttinChunkDesc],
        restore_idx: &[i32],
        query_sizes: &[i32],
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            (self.lib.score_fn)(
                self.ptr,
                chunks.as_ptr(),
                chunks.len() as i32,
                restore_idx.as_ptr(),
                restore_idx.len() as i32,
                query_sizes.as_ptr(),
                query_sizes.len() as i32,
                out_logits.as_mut_ptr(),
                out_logits.len() as i32,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = cstr_buf(&err_buf);
            return Err(if msg.is_empty() { format!("ettin_hip_score failed ({rc})") } else { msg });
        }
        Ok(())
    }

    pub fn info(&self) -> Result<HipRuntimeInfo, String> {
        let mut raw = EttinHipInfo {
            vram_weights_bytes: 0,
            vram_workspace_bytes: 0,
            graphs_enabled: 0,
            cached_graphs: 0,
            device_name: [0; 128],
            arch_name: [0; 64],
        };
        let rc = unsafe { (self.lib.info_fn)(self.ptr, &mut raw) };
        if rc != 0 {
            return Err(format!("ettin_hip_info failed ({rc})"));
        }
        Ok(HipRuntimeInfo {
            vram_weights_bytes: raw.vram_weights_bytes,
            vram_workspace_bytes: raw.vram_workspace_bytes,
            graphs_enabled: raw.graphs_enabled != 0,
            cached_graphs: raw.cached_graphs,
            device_name: cstr_buf(&raw.device_name),
            arch_name: cstr_buf(&raw.arch_name),
        })
    }
}
