use std::path::PathBuf;

const MAX_REPLAY_BYTES: usize = 32_768;

#[derive(Debug, Clone)]
pub struct BinaryStamp {
    path: PathBuf,
    id: (u64, u64),
    failed_id: Option<(u64, u64)>,
}

#[cfg(unix)]
fn dev_ino(path: &std::path::Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(path).ok()?;
    m.is_file().then_some((m.dev(), m.ino()))
}

#[cfg(not(unix))]
fn dev_ino(_path: &std::path::Path) -> Option<(u64, u64)> {
    None
}

fn clean_exe_path(raw: PathBuf) -> PathBuf {
    let s = raw.to_string_lossy();
    match s.strip_suffix(" (deleted)") {
        Some(orig) => PathBuf::from(orig),
        None => raw,
    }
}

impl BinaryStamp {
    pub fn current() -> Option<BinaryStamp> {
        let raw = std::env::current_exe().ok()?;
        #[cfg(target_os = "linux")]
        let running_id = dev_ino(std::path::Path::new("/proc/self/exe")).or_else(|| dev_ino(&raw));
        #[cfg(not(target_os = "linux"))]
        let running_id = dev_ino(&raw);
        let path = clean_exe_path(raw);
        let id = running_id?;
        Some(BinaryStamp { path, id, failed_id: None })
    }

    pub fn is_replaced(&self) -> bool {
        dev_ino(&self.path).is_some_and(|now| now != self.id && self.failed_id != Some(now))
    }

    pub fn mark_failed_current(&mut self) {
        self.failed_id = dev_ino(&self.path);
    }

    pub fn can_replay_line(line: &str) -> bool {
        line.len() <= MAX_REPLAY_BYTES && !line.contains('\0')
    }

    #[cfg(unix)]
    pub fn exec_with_line(&self, line: &str) -> std::io::Error {
        use std::io::Write;
        use std::os::unix::io::FromRawFd;
        use std::os::unix::process::CommandExt;

        let mut fds = [0 as libc::c_int; 2];
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return std::io::Error::last_os_error();
        }
        let (rfd, wfd) = (fds[0], fds[1]);
        unsafe {
            libc::fcntl(rfd, libc::F_SETFD, 0);
            libc::fcntl(wfd, libc::F_SETFD, libc::FD_CLOEXEC);
        }
        let write_res = {
            let mut wf = unsafe { std::fs::File::from_raw_fd(wfd) };
            wf.write_all(line.as_bytes())
        };
        if let Err(e) = write_res {
            unsafe {
                libc::close(rfd);
            }
            return e;
        }
        let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
        let err = std::process::Command::new(&self.path)
            .args(args)
            .env("PERTINAX_REEXEC_FD", rfd.to_string())
            .exec();
        unsafe {
            libc::close(rfd);
        }
        err
    }

    #[cfg(not(unix))]
    pub fn exec_with_line(&self, _line: &str) -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::Unsupported, "reexec unsupported")
    }
}

pub fn take_replay_line() -> Option<String> {
    let raw = std::env::var("PERTINAX_REEXEC_FD").ok();
    if raw.is_some() {
        unsafe {
            std::env::remove_var("PERTINAX_REEXEC_FD");
        }
    }
    #[cfg(unix)]
    {
        use std::io::Read;
        use std::os::unix::io::FromRawFd;
        let fd: libc::c_int = raw?.trim().parse().ok()?;
        if fd < 3 {
            return None;
        }
        let rf = unsafe { std::fs::File::from_raw_fd(fd) };
        let mut buf = Vec::new();
        if rf.take((MAX_REPLAY_BYTES + 1) as u64).read_to_end(&mut buf).is_err() || buf.is_empty() || buf.len() > MAX_REPLAY_BYTES {
            return None;
        }
        let text = String::from_utf8(buf).ok()?;
        (!text.contains('\0')).then_some(text)
    }
    #[cfg(not(unix))]
    {
        let _ = raw;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_deleted_suffix_and_bounds_replay_lines() {
        assert_eq!(clean_exe_path(PathBuf::from("/bin/pertinax (deleted)")), PathBuf::from("/bin/pertinax"));
        assert_eq!(clean_exe_path(PathBuf::from("/bin/pertinax")), PathBuf::from("/bin/pertinax"));
        assert!(BinaryStamp::can_replay_line(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#));
        assert!(BinaryStamp::can_replay_line(r#"{"params":{"url":"https://example.test/?t=1"}}"#));
        assert!(!BinaryStamp::can_replay_line("bad\0line"));
        assert!(!BinaryStamp::can_replay_line(&"a".repeat(MAX_REPLAY_BYTES + 1)));
    }

    #[test]
    fn detects_inode_replacement_and_latches_failed_inode() {
        let dir = std::env::temp_dir().join(format!("pertinax-reexec-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("bin");
        let tmp = dir.join("bin.new");
        std::fs::write(&file, b"v1").unwrap();
        let mut stamp = BinaryStamp { path: file.clone(), id: dev_ino(&file).unwrap(), failed_id: None };
        assert!(!stamp.is_replaced());
        std::fs::write(&tmp, b"v2").unwrap();
        std::fs::rename(&tmp, &file).unwrap();
        assert!(stamp.is_replaced());
        stamp.mark_failed_current();
        assert!(!stamp.is_replaced());
        std::fs::write(&tmp, b"v3").unwrap();
        std::fs::rename(&tmp, &file).unwrap();
        assert!(stamp.is_replaced());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
