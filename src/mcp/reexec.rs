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

#[cfg(target_os = "linux")]
fn create_replay_fd(bytes: &[u8]) -> std::io::Result<libc::c_int> {
    use std::io::{Seek, SeekFrom, Write};
    use std::os::unix::io::{FromRawFd, IntoRawFd};

    let fd = unsafe { libc::memfd_create(c"pertinax-reexec".as_ptr(), 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
    file.write_all(bytes)?;
    file.seek(SeekFrom::Start(0))?;
    let raw = file.into_raw_fd();
    unsafe {
        libc::fcntl(raw, libc::F_SETFD, 0);
    }
    Ok(raw)
}

#[cfg(all(unix, not(target_os = "linux")))]
fn create_replay_fd(bytes: &[u8]) -> std::io::Result<libc::c_int> {
    use std::io::{Seek, SeekFrom, Write};
    use std::os::unix::io::{FromRawFd, IntoRawFd};

    let template = std::env::temp_dir().join("pertinax-reexec-XXXXXX");
    let c_tmpl = std::ffi::CString::new(template.as_os_str().as_encoded_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "bad temp path"))?;
    let mut buf = c_tmpl.into_bytes_with_nul();
    let fd = unsafe { libc::mkstemp(buf.as_mut_ptr().cast()) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    unsafe {
        libc::unlink(buf.as_ptr().cast());
    }
    let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
    file.write_all(bytes)?;
    file.seek(SeekFrom::Start(0))?;
    let raw = file.into_raw_fd();
    unsafe {
        libc::fcntl(raw, libc::F_SETFD, 0);
    }
    Ok(raw)
}

#[cfg(unix)]
fn read_replay_fd(fd: libc::c_int) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    use std::os::unix::io::FromRawFd;

    if fd < 3 {
        return None;
    }
    let mut rf = unsafe { std::fs::File::from_raw_fd(fd) };
    let _ = rf.seek(SeekFrom::Start(0));
    let mut buf = Vec::new();
    if rf.take((MAX_REPLAY_BYTES + 1) as u64).read_to_end(&mut buf).is_err() || buf.is_empty() || buf.len() > MAX_REPLAY_BYTES {
        return None;
    }
    let text = String::from_utf8(buf).ok()?;
    (!text.contains('\0')).then_some(text)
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
        use std::os::unix::process::CommandExt;

        let rfd = match create_replay_fd(line.as_bytes()) {
            Ok(fd) => fd,
            Err(e) => return e,
        };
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
        let fd: libc::c_int = raw?.trim().parse().ok()?;
        read_replay_fd(fd)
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

    #[cfg(unix)]
    #[test]
    fn replay_fd_round_trips_max_size_without_blocking() {
        let payload = "x".repeat(MAX_REPLAY_BYTES);
        let fd = create_replay_fd(payload.as_bytes()).unwrap();
        assert!(fd >= 3);
        let got = read_replay_fd(fd).unwrap();
        assert_eq!(got.len(), MAX_REPLAY_BYTES);
        assert_eq!(got, payload);
    }
}
