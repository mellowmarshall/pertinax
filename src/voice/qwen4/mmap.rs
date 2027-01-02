use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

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
