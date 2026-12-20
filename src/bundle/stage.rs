use std::fs::{DirBuilder, File, OpenOptions};
use std::io::copy;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::Path;

const MAX_DEPTH: usize = 4;
const MAX_FILES: usize = 256;

fn euid() -> u32 {
    unsafe { libc::geteuid() }
}

pub struct StoreLock(File);

impl StoreLock {
    pub fn acquire(root: &Path) -> Result<StoreLock, String> {
        let path = root.join(".lock");
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&path)
            .map_err(|e| format!("lock {}: {e}", path.display()))?;
        let m = f.metadata().map_err(|e| e.to_string())?;
        if !m.is_file() || m.uid() != euid() {
            return Err("bundle lock is not a regular file owned by this user".into());
        }
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return Err(format!("flock: {}", std::io::Error::last_os_error()));
        }
        Ok(StoreLock(f))
    }
}

impl Drop for StoreLock {
    fn drop(&mut self) {
        unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
    }
}

pub fn fsync_dir(p: &Path) -> Result<(), String> {
    File::open(p).and_then(|d| d.sync_all()).map_err(|e| format!("fsync {}: {e}", p.display()))
}

pub fn private_subdir(p: &Path) -> Result<(), String> {
    DirBuilder::new().mode(0o700).create(p).map_err(|e| format!("mkdir {}: {e}", p.display()))
}

fn copy_file(src: &Path, dst: &Path) -> Result<(), String> {
    let mut from = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(src)
        .map_err(|e| format!("open {}: {e}", src.display()))?;
    let m = from.metadata().map_err(|e| e.to_string())?;
    if !m.is_file() || m.uid() != euid() {
        return Err(format!("{} is not a regular file owned by this user", src.display()));
    }
    let mut to = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(dst)
        .map_err(|e| format!("create {}: {e}", dst.display()))?;
    copy(&mut from, &mut to).and_then(|_| to.sync_all()).map_err(|e| format!("copy {}: {e}", src.display()))
}

pub fn copy_tree(src: &Path, dst: &Path, skip: &[&str]) -> Result<usize, String> {
    let mut count = 0;
    walk(src, dst, skip, 0, &mut count)?;
    Ok(count)
}

fn walk(src: &Path, dst: &Path, skip: &[&str], depth: usize, count: &mut usize) -> Result<(), String> {
    if depth > MAX_DEPTH {
        return Err(format!("{} nests deeper than {MAX_DEPTH}", src.display()));
    }
    let mut entries: Vec<_> = std::fs::read_dir(src).map_err(|e| format!("read {}: {e}", src.display()))?.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || (depth == 0 && skip.contains(&name.as_str())) || name == "__pycache__" {
            continue;
        }
        let ft = e.file_type().map_err(|e| e.to_string())?;
        let (from, to) = (e.path(), dst.join(&name));
        if ft.is_symlink() {
            return Err(format!("refusing symlink {} in bundle source", from.display()));
        } else if ft.is_dir() {
            private_subdir(&to)?;
            walk(&from, &to, skip, depth + 1, count)?;
            fsync_dir(&to)?;
        } else if ft.is_file() {
            *count += 1;
            if *count > MAX_FILES {
                return Err(format!("bundle source has more than {MAX_FILES} files"));
            }
            copy_file(&from, &to)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_regular_files_and_refuses_symlinks() {
        let s = crate::bundle::store::scratch("stage");
        let (src, dst) = (s.join("src"), s.join("dst"));
        std::fs::create_dir_all(src.join("weights/__pycache__")).unwrap();
        std::fs::write(src.join("manifest.json"), "{}").unwrap();
        std::fs::write(src.join("a.bin"), "A").unwrap();
        std::fs::write(src.join("weights/b.bin"), "B").unwrap();
        std::fs::write(src.join(".hidden"), "H").unwrap();
        private_subdir(&dst).unwrap();
        assert_eq!(copy_tree(&src, &dst, &["manifest.json"]).unwrap(), 2);
        assert!(dst.join("weights/b.bin").is_file() && !dst.join("manifest.json").exists() && !dst.join(".hidden").exists());
        std::os::unix::fs::symlink("/etc/passwd", src.join("evil")).unwrap();
        private_subdir(&s.join("dst2")).unwrap();
        assert!(copy_tree(&src, &s.join("dst2"), &[]).unwrap_err().contains("symlink"));
        let _lock = StoreLock::acquire(&s).unwrap();
        let _ = std::fs::remove_dir_all(&s);
    }
}
