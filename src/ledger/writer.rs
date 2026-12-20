use serde::Serialize;
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

pub const DEFAULT_ROOT: &str = "/data/Dev/domstep/ledger";

pub struct Ledger {
    pub path: PathBuf,
    file: File,
}

#[derive(Debug, PartialEq)]
pub enum LedgerError {
    InsideGitWorktree(PathBuf),
    Io(String),
}

impl std::fmt::Display for LedgerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LedgerError::InsideGitWorktree(p) => write!(f, "refusing ledger inside git worktree at {}", p.display()),
            LedgerError::Io(e) => write!(f, "ledger io: {e}"),
        }
    }
}

pub fn default_root() -> PathBuf {
    std::env::var("DOMSTEP_LEDGER_DIR").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(DEFAULT_ROOT))
}

pub fn git_root_above(path: &Path) -> Option<PathBuf> {
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().ok()?.join(path) };
    let mut cur: Option<&Path> = Some(&abs);
    while let Some(p) = cur {
        if p.join(".git").exists() {
            return Some(p.to_path_buf());
        }
        cur = p.parent();
    }
    None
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

fn private_dir(p: &Path) -> Result<(), LedgerError> {
    DirBuilder::new().recursive(true).mode(0o700).create(p).map_err(|e| LedgerError::Io(e.to_string()))?;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o700)).map_err(|e| LedgerError::Io(e.to_string()))
}

impl Ledger {
    pub fn open(root: &Path) -> Result<Ledger, LedgerError> {
        if let Some(g) = git_root_above(root) {
            return Err(LedgerError::InsideGitWorktree(g));
        }
        private_dir(root)?;
        let day = root.join(utc_date(super::record::now_ms()));
        private_dir(&day)?;
        let path = day.join("steps.jsonl");
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(&path)
            .map_err(|e| LedgerError::Io(e.to_string()))?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).map_err(|e| LedgerError::Io(e.to_string()))?;
        Ok(Ledger { path, file })
    }

    pub fn append<T: Serialize>(&mut self, rec: &T) -> Result<(), LedgerError> {
        let mut line = serde_json::to_string(rec).map_err(|e| LedgerError::Io(e.to_string()))?;
        line.push('\n');
        self.file.write_all(line.as_bytes()).map_err(|e| LedgerError::Io(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_date_conversion() {
        assert_eq!(utc_date(0), "1970-01-01");
        assert_eq!(utc_date(1_798_243_200_000), "2026-12-26");
        assert_eq!(utc_date(951_782_400_000), "2000-02-29");
    }

    #[test]
    fn refuses_inside_git_worktree() {
        let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("ledger-should-not-exist");
        match Ledger::open(&here) {
            Err(LedgerError::InsideGitWorktree(_)) => {}
            other => panic!("expected refusal, got {:?}", other.map(|l| l.path)),
        }
        assert!(!here.exists());
    }

    #[test]
    fn creates_private_dir_and_file() {
        let root = std::env::temp_dir().join(format!("domstep-ledger-{}", std::process::id()));
        let mut l = Ledger::open(&root).unwrap();
        l.append(&serde_json::json!({"k": 1})).unwrap();
        let fmode = std::fs::metadata(&l.path).unwrap().permissions().mode() & 0o777;
        let dmode = std::fs::metadata(l.path.parent().unwrap()).unwrap().permissions().mode() & 0o777;
        assert_eq!((fmode, dmode), (0o600, 0o700));
        let _ = std::fs::remove_dir_all(&root);
    }
}
