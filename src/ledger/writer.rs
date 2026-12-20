use serde::Serialize;
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};

pub struct Ledger {
    pub path: PathBuf,
    file: File,
}

#[derive(Debug, PartialEq)]
pub enum LedgerError {
    InsideGitWorktree(PathBuf),
    Unsafe(String),
    Io(String),
}

impl std::fmt::Display for LedgerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LedgerError::InsideGitWorktree(p) => write!(f, "refusing ledger inside git worktree at {}", p.display()),
            LedgerError::Unsafe(e) => write!(f, "refusing unsafe ledger path: {e}"),
            LedgerError::Io(e) => write!(f, "ledger io: {e}"),
        }
    }
}

fn io(e: std::io::Error) -> LedgerError {
    LedgerError::Io(e.to_string())
}

pub fn default_root() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DOMSTEP_LEDGER_DIR").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(p));
    }
    let state = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))?;
    Some(state.join("domstep").join("ledger"))
}

fn deepest_existing(path: &Path) -> Result<(PathBuf, PathBuf), LedgerError> {
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().map_err(io)?.join(path) };
    if abs.components().any(|c| c == Component::ParentDir) {
        return Err(LedgerError::Unsafe("`..` in ledger path".into()));
    }
    let mut base = abs.clone();
    let mut tail = PathBuf::new();
    while std::fs::symlink_metadata(&base).is_err() {
        let name = base.file_name().ok_or_else(|| LedgerError::Unsafe("no existing ancestor".into()))?.to_owned();
        tail = Path::new(&name).join(&tail);
        base = base.parent().ok_or_else(|| LedgerError::Unsafe("no existing ancestor".into()))?.to_path_buf();
    }
    Ok((base.canonicalize().map_err(io)?, tail))
}

fn verify_owned_dir(p: &Path) -> Result<(), LedgerError> {
    let m = std::fs::symlink_metadata(p).map_err(io)?;
    if m.file_type().is_symlink() || !m.is_dir() {
        return Err(LedgerError::Unsafe(format!("{} is not a real directory", p.display())));
    }
    if m.uid() != unsafe { libc::geteuid() } {
        return Err(LedgerError::Unsafe(format!("{} is owned by another user", p.display())));
    }
    Ok(())
}

fn private_dir(p: &Path) -> Result<(), LedgerError> {
    DirBuilder::new().recursive(true).mode(0o700).create(p).map_err(io)?;
    verify_owned_dir(p)?;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o700)).map_err(io)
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
    pub fn open(root: &Path) -> Result<Ledger, LedgerError> {
        let (base, tail) = deepest_existing(root)?;
        if let Some(g) = base.ancestors().find(|p| std::fs::symlink_metadata(p.join(".git")).is_ok()) {
            return Err(LedgerError::InsideGitWorktree(g.to_path_buf()));
        }
        let root = base.join(tail);
        private_dir(&root)?;
        let day = root.join(utc_date(super::record::now_ms()));
        private_dir(&day)?;
        let path = day.join("steps.jsonl");
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&path)
            .map_err(|e| LedgerError::Unsafe(format!("open {}: {e}", path.display())))?;
        let meta = file.metadata().map_err(io)?;
        if !meta.is_file() || meta.uid() != unsafe { libc::geteuid() } {
            return Err(LedgerError::Unsafe("ledger file is not a regular file owned by this user".into()));
        }
        file.set_permissions(std::fs::Permissions::from_mode(0o600)).map_err(io)?;
        Ok(Ledger { path, file })
    }

    pub fn append<T: Serialize>(&mut self, rec: &T) -> Result<(), LedgerError> {
        let mut line = serde_json::to_string(rec).map_err(|e| LedgerError::Io(e.to_string()))?;
        line.push('\n');
        self.file.write_all(line.as_bytes()).map_err(io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn scratch(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("domstep-{tag}-{}", std::process::id()));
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
        assert!(matches!(Ledger::open(&here), Err(LedgerError::InsideGitWorktree(_))));
        assert!(!here.exists());
    }

    #[test]
    fn refuses_git_worktree_reached_through_symlink() {
        let s = scratch("gitlink");
        let link = s.join("repo-link");
        symlink(env!("CARGO_MANIFEST_DIR"), &link).unwrap();
        assert!(matches!(Ledger::open(&link.join("ledger")), Err(LedgerError::InsideGitWorktree(_))));
        assert!(!Path::new(env!("CARGO_MANIFEST_DIR")).join("ledger").exists());
        assert!(matches!(Ledger::open(&s.join("a/../b")), Err(LedgerError::Unsafe(_))));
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
        assert!(matches!(Ledger::open(&root), Err(LedgerError::Unsafe(_))));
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
