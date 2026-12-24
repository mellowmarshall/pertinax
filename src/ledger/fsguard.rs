use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};

#[derive(Debug, PartialEq)]
pub enum GuardError {
    InsideGitWorktree(PathBuf),
    Unsafe(String),
    Io(String),
}

impl std::fmt::Display for GuardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GuardError::InsideGitWorktree(p) => write!(f, "refusing state inside git worktree at {}", p.display()),
            GuardError::Unsafe(e) => write!(f, "refusing unsafe path: {e}"),
            GuardError::Io(e) => write!(f, "io: {e}"),
        }
    }
}

pub fn io(e: std::io::Error) -> GuardError {
    GuardError::Io(e.to_string())
}

pub fn state_dir(env_key: &str, leaf: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(env_key).filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(p));
    }
    let state = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))?;
    Some(state.join("pertinax").join(leaf))
}

fn deepest_existing(path: &Path) -> Result<(PathBuf, PathBuf), GuardError> {
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().map_err(io)?.join(path) };
    if abs.components().any(|c| c == Component::ParentDir) {
        return Err(GuardError::Unsafe("`..` in state path".into()));
    }
    let mut base = abs.clone();
    let mut tail = PathBuf::new();
    while std::fs::symlink_metadata(&base).is_err() {
        let name = base.file_name().ok_or_else(|| GuardError::Unsafe("no existing ancestor".into()))?.to_owned();
        tail = Path::new(&name).join(&tail);
        base = base.parent().ok_or_else(|| GuardError::Unsafe("no existing ancestor".into()))?.to_path_buf();
    }
    Ok((base.canonicalize().map_err(io)?, tail))
}

fn euid() -> u32 {
    unsafe { libc::geteuid() }
}

pub fn verify_owned_dir(p: &Path) -> Result<(), GuardError> {
    let m = std::fs::symlink_metadata(p).map_err(io)?;
    if m.file_type().is_symlink() || !m.is_dir() {
        return Err(GuardError::Unsafe(format!("{} is not a real directory", p.display())));
    }
    if m.uid() != euid() {
        return Err(GuardError::Unsafe(format!("{} is owned by another user", p.display())));
    }
    Ok(())
}

pub fn private_dir(p: &Path) -> Result<(), GuardError> {
    DirBuilder::new().recursive(true).mode(0o700).create(p).map_err(io)?;
    verify_owned_dir(p)?;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o700)).map_err(io)
}

pub fn secure_root(root: &Path) -> Result<PathBuf, GuardError> {
    let (base, tail) = deepest_existing(root)?;
    if let Some(g) = base.ancestors().find(|p| std::fs::symlink_metadata(p.join(".git")).is_ok()) {
        return Err(GuardError::InsideGitWorktree(g.to_path_buf()));
    }
    let root = base.join(tail);
    private_dir(&root)?;
    Ok(root)
}

fn check_owned_file(f: &File) -> Result<(), GuardError> {
    let meta = f.metadata().map_err(io)?;
    if !meta.is_file() || meta.uid() != euid() {
        return Err(GuardError::Unsafe("not a regular file owned by this user".into()));
    }
    Ok(())
}

pub fn open_append(path: &Path) -> Result<File, GuardError> {
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .map_err(|e| GuardError::Unsafe(format!("open {}: {e}", path.display())))?;
    check_owned_file(&file)?;
    file.set_permissions(std::fs::Permissions::from_mode(0o600)).map_err(io)?;
    Ok(file)
}

pub fn read_private(path: &Path, max: u64) -> Result<Vec<u8>, GuardError> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .map_err(|e| GuardError::Unsafe(format!("open {}: {e}", path.display())))?;
    check_owned_file(&file)?;
    let mut buf = Vec::new();
    file.take(max + 1).read_to_end(&mut buf).map_err(io)?;
    if buf.len() as u64 > max {
        return Err(GuardError::Unsafe(format!("{} exceeds {max} bytes", path.display())));
    }
    Ok(buf)
}

fn tmp_name(path: &Path) -> Result<PathBuf, GuardError> {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let name = path.file_name().ok_or_else(|| GuardError::Unsafe("no file name".into()))?.to_string_lossy().to_string();
    Ok(path.with_file_name(format!(".{name}.tmp-{}-{n}", std::process::id())))
}

pub fn write_private(path: &Path, bytes: &[u8], mode: u32) -> Result<(), GuardError> {
    let tmp = tmp_name(path)?;
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&tmp)
        .map_err(|e| GuardError::Unsafe(format!("open {}: {e}", tmp.display())))?;
    let res = f.write_all(bytes).and_then(|_| f.sync_all()).and_then(|_| std::fs::rename(&tmp, path));
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(io(e));
    }
    Ok(())
}

pub fn replace_symlink(link: &Path, target: &str) -> Result<(), GuardError> {
    let tmp = tmp_name(link)?;
    std::os::unix::fs::symlink(target, &tmp).map_err(io)?;
    std::fs::rename(&tmp, link).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        io(e)
    })
}

pub fn read_symlink_name(link: &Path) -> Option<String> {
    let m = std::fs::symlink_metadata(link).ok()?;
    if !m.file_type().is_symlink() || m.uid() != euid() {
        return None;
    }
    let t = std::fs::read_link(link).ok()?;
    let mut comps = t.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(n)), None) => n.to_str().map(String::from),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("pertinax-guard-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn write_read_and_link_are_private_and_nofollow() {
        let s = scratch("rw");
        let root = secure_root(&s.join("state")).unwrap();
        let f = root.join("x.json");
        write_private(&f, b"{}", 0o600).unwrap();
        assert_eq!(std::fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(read_private(&f, 16).unwrap(), b"{}");
        assert!(read_private(&f, 1).is_err());
        let victim = s.join("victim");
        std::fs::write(&victim, "keep").unwrap();
        std::os::unix::fs::symlink(&victim, root.join("evil")).unwrap();
        assert!(read_private(&root.join("evil"), 64).is_err());
        assert_eq!(read_symlink_name(&root.join("evil")), None);
        replace_symlink(&root.join("cur"), "b1").unwrap();
        replace_symlink(&root.join("cur"), "b2").unwrap();
        assert_eq!(read_symlink_name(&root.join("cur")).as_deref(), Some("b2"));
        let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("state-should-not-exist");
        assert!(matches!(secure_root(&here), Err(GuardError::InsideGitWorktree(_))));
        let _ = std::fs::remove_dir_all(&s);
    }
}
