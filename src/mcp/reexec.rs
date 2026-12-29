use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct BinaryStamp {
    path: PathBuf,
    id: (u64, u64),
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
        let path = clean_exe_path(std::env::current_exe().ok()?);
        let id = dev_ino(&path)?;
        Some(BinaryStamp { path, id })
    }

    pub fn is_replaced(&self) -> bool {
        dev_ino(&self.path).is_some_and(|now| now != self.id)
    }

    pub fn can_replay_line(line: &str) -> bool {
        line.len() <= 32_768 && !line.contains("\"value\"")
    }

    #[cfg(unix)]
    pub fn exec_with_line(&self, line: &str) -> std::io::Error {
        use std::os::unix::process::CommandExt;
        let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
        std::process::Command::new(&self.path)
            .args(args)
            .env("PERTINAX_REEXEC_LINE", line)
            .exec()
    }

    #[cfg(not(unix))]
    pub fn exec_with_line(&self, _line: &str) -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::Unsupported, "reexec unsupported")
    }
}

pub fn take_replay_line() -> Option<String> {
    let val = std::env::var("PERTINAX_REEXEC_LINE").ok().filter(|s| !s.is_empty());
    if val.is_some() {
        unsafe {
            std::env::remove_var("PERTINAX_REEXEC_LINE");
        }
    }
    val
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_deleted_suffix_and_skips_value_replay() {
        assert_eq!(clean_exe_path(PathBuf::from("/bin/pertinax (deleted)")), PathBuf::from("/bin/pertinax"));
        assert_eq!(clean_exe_path(PathBuf::from("/bin/pertinax")), PathBuf::from("/bin/pertinax"));
        assert!(BinaryStamp::can_replay_line(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#));
        assert!(!BinaryStamp::can_replay_line(r#"{"params":{"value":"secret"}}"#));
        assert!(!BinaryStamp::can_replay_line(&"a".repeat(32_769)));
    }

    #[test]
    fn detects_inode_replacement_on_disk() {
        let dir = std::env::temp_dir().join(format!("pertinax-reexec-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("bin");
        let tmp = dir.join("bin.new");
        std::fs::write(&file, b"v1").unwrap();
        let stamp = BinaryStamp { path: file.clone(), id: dev_ino(&file).unwrap() };
        assert!(!stamp.is_replaced());
        std::fs::write(&tmp, b"v2").unwrap();
        std::fs::rename(&tmp, &file).unwrap();
        assert!(stamp.is_replaced());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
