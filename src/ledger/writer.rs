use super::fsguard::{self, GuardError, io, private_dir, secure_root};
use serde::Serialize;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

pub struct Ledger {
    pub path: PathBuf,
    file: File,
}

pub fn default_root() -> Option<PathBuf> {
    fsguard::state_dir("PERTINAX_LEDGER_DIR", "ledger")
}

pub fn utc_date(ms: u128) -> String {
    let days = (ms / 86_400_000) as i64;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

impl Ledger {
    pub fn open(root: &Path) -> Result<Ledger, GuardError> {
        let root = secure_root(root)?;
        let day = root.join(utc_date(super::record::now_ms()));
        private_dir(&day)?;
        let path = day.join("steps.jsonl");
        let file = fsguard::open_append(&path)?;
        Ok(Ledger { path, file })
    }

    pub fn append<T: Serialize>(&mut self, rec: &T) -> Result<(), GuardError> {
        let mut line = serde_json::to_string(rec).map_err(|e| GuardError::Io(e.to_string()))?;
        line.push('\n');
        self.file.write_all(line.as_bytes()).map_err(io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    fn scratch(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("pertinax-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn civil_date_conversion() {
        assert_eq!(utc_date(0), "1970-01-01");
        assert_eq!(utc_date(1_798_243_200_000), "2026-12-26");
        assert_eq!(utc_date(951_782_400_000), "2000-02-29");
    }

    #[test]
    fn refuses_inside_git_worktree() {
        let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("ledger-should-not-exist");
        assert!(matches!(Ledger::open(&here), Err(GuardError::InsideGitWorktree(_))));
        assert!(!here.exists());
    }

    #[test]
    fn refuses_git_worktree_reached_through_symlink() {
        let s = scratch("gitlink");
        let link = s.join("repo-link");
        symlink(env!("CARGO_MANIFEST_DIR"), &link).unwrap();
        assert!(matches!(Ledger::open(&link.join("ledger")), Err(GuardError::InsideGitWorktree(_))));
        assert!(!Path::new(env!("CARGO_MANIFEST_DIR")).join("ledger").exists());
        assert!(matches!(Ledger::open(&s.join("a/../b")), Err(GuardError::Unsafe(_))));
        let _ = std::fs::remove_dir_all(&s);
    }

    #[test]
    fn refuses_symlinked_ledger_file() {
        let s = scratch("filelink");
        let root = s.join("ledger");
        let day = root.join(utc_date(super::super::record::now_ms()));
        std::fs::create_dir_all(&day).unwrap();
        let victim = s.join("victim");
        std::fs::write(&victim, "keep").unwrap();
        symlink(&victim, day.join("steps.jsonl")).unwrap();
        assert!(matches!(Ledger::open(&root), Err(GuardError::Unsafe(_))));
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "keep");
        let _ = std::fs::remove_dir_all(&s);
    }

    #[test]
    fn creates_private_dir_and_file() {
        let s = scratch("ledger");
        let root = s.join("nested/ledger");
        let mut l = Ledger::open(&root).unwrap();
        l.append(&serde_json::json!({"k": 1})).unwrap();
        let fmode = std::fs::metadata(&l.path).unwrap().permissions().mode() & 0o777;
        let dmode = std::fs::metadata(l.path.parent().unwrap()).unwrap().permissions().mode() & 0o777;
        assert_eq!((fmode, dmode), (0o600, 0o700));
        let _ = std::fs::remove_dir_all(&s);
    }
}
