use super::manifest::{Manifest, valid_id};
use super::sha256::file_sha256;
use super::stage::{StoreLock, copy_tree, fsync_dir, private_subdir};
use crate::ledger::fsguard::{self, read_private, read_symlink_name, replace_symlink, secure_root, verify_owned_dir, write_private};
use crate::ledger::record::now_ms;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const CURRENT: &str = "current";
const PREVIOUS: &str = "previous";
const FROZEN: &str = "promotions_frozen";
const MANIFEST: &str = "manifest.json";
const MAX_MANIFEST: u64 = 256 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Frozen {
    pub reason: String,
    pub ts_ms: u64,
    #[serde(default)]
    pub rolled_back_from: Option<String>,
    #[serde(default)]
    pub restored: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Rollback {
    pub from: Option<String>,
    pub restored: Option<String>,
    pub frozen: Frozen,
}

pub struct Store {
    pub root: PathBuf,
}

pub struct Txn<'a> {
    st: &'a Store,
    _lock: StoreLock,
}

pub fn default_root() -> Option<PathBuf> {
    fsguard::state_dir("PERTINAX_BUNDLE_DIR", "bundles")
}

fn s<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

fn remove_link(p: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_symlink() => std::fs::remove_file(p).map_err(s),
        Ok(_) => Err(format!("{} is not a symlink", p.display())),
        Err(_) => Ok(()),
    }
}

fn verify_adapter(dir: &Path, m: &Manifest) -> Result<(), String> {
    let Some(rel) = m.adapter_file.as_deref() else {
        return Ok(());
    };
    let path = dir.join(rel);
    let real = path.canonicalize().map_err(|e| format!("adapter_file {rel}: {e}"))?;
    if !real.starts_with(dir.canonicalize().map_err(s)?) {
        return Err(format!("adapter_file {rel} escapes the bundle"));
    }
    let got = file_sha256(&path)?;
    if got != m.weights_sha256 {
        return Err(format!("bundle `{}` adapter sha256 {got} != manifest {}", m.id, m.weights_sha256));
    }
    Ok(())
}

impl Store {
    pub fn open(root: &Path) -> Result<Store, String> {
        Ok(Store { root: secure_root(root).map_err(s)? })
    }

    pub fn open_existing(root: &Path) -> Result<Option<Store>, String> {
        if std::fs::symlink_metadata(root).is_err() {
            return Ok(None);
        }
        Store::open(root).map(Some)
    }

    pub fn txn(&self) -> Result<Txn<'_>, String> {
        Ok(Txn { st: self, _lock: StoreLock::acquire(&self.root)? })
    }

    fn dir(&self, id: &str) -> Result<PathBuf, String> {
        if !valid_id(id) {
            return Err(format!("invalid bundle id `{id}`"));
        }
        Ok(self.root.join(id))
    }

    fn read_manifest(&self, id: &str) -> Result<Manifest, String> {
        let dir = self.dir(id)?;
        verify_owned_dir(&dir).map_err(|e| format!("bundle `{id}`: {e}"))?;
        let raw = read_private(&dir.join(MANIFEST), MAX_MANIFEST).map_err(|e| format!("bundle `{id}`: {e}"))?;
        let m: Manifest = serde_json::from_slice(&raw).map_err(|e| format!("bundle `{id}` manifest: {e}"))?;
        if m.id != id {
            return Err(format!("bundle `{id}` manifest names `{}`", m.id));
        }
        m.validate()?;
        Ok(m)
    }

    pub fn get(&self, id: &str) -> Result<Manifest, String> {
        let m = self.read_manifest(id)?;
        verify_adapter(&self.dir(id)?, &m)?;
        Ok(m)
    }

    pub fn list(&self) -> Result<Vec<Manifest>, String> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(&self.root).map_err(s)?.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if valid_id(&name) && e.file_type().is_ok_and(|t| t.is_dir()) {
                out.push(self.read_manifest(&name)?);
            }
        }
        out.sort_by(|a, b| a.created_ts_ms.cmp(&b.created_ts_ms).then(a.id.cmp(&b.id)));
        Ok(out)
    }

    fn link(&self, name: &str) -> Result<Option<String>, String> {
        let p = self.root.join(name);
        if std::fs::symlink_metadata(&p).is_err() {
            return Ok(None);
        }
        read_symlink_name(&p).filter(|id| valid_id(id)).map(Some).ok_or_else(|| format!("`{name}` is not a valid bundle link; refusing"))
    }

    pub fn current_id(&self) -> Result<Option<String>, String> {
        self.link(CURRENT)
    }

    pub fn previous_id(&self) -> Result<Option<String>, String> {
        self.link(PREVIOUS)
    }

    pub fn current(&self) -> Result<Option<Manifest>, String> {
        self.current_id()?.map(|id| self.get(&id)).transpose()
    }

    pub fn current_manifest(&self) -> Result<Option<Manifest>, String> {
        self.current_id()?.map(|id| self.read_manifest(&id)).transpose()
    }

    pub fn frozen(&self) -> Option<Frozen> {
        let path = self.root.join(FROZEN);
        let marker = |reason: &str| Frozen { reason: reason.into(), ts_ms: 0, rolled_back_from: None, restored: None };
        match read_private(&path, MAX_MANIFEST) {
            Ok(raw) => Some(serde_json::from_slice(&raw).unwrap_or_else(|_| marker("unreadable freeze marker"))),
            Err(_) if std::fs::symlink_metadata(&path).is_ok() => Some(marker("unsafe freeze marker")),
            Err(_) => None,
        }
    }

    pub fn create(&self, m: Manifest, source: Option<&Path>) -> Result<Manifest, String> {
        self.txn()?.create(m, source)
    }

    pub fn adopt(&self, dir: &Path) -> Result<Manifest, String> {
        let raw = read_private(&dir.join(MANIFEST), MAX_MANIFEST).map_err(s)?;
        let m: Manifest = serde_json::from_slice(&raw).map_err(|e| format!("{}: {e}", dir.join(MANIFEST).display()))?;
        self.create(m, Some(dir))
    }

    #[cfg(test)]
    pub fn promote(&self, id: &str) -> Result<(), String> {
        self.txn()?.promote(id)
    }

    pub fn rollback(&self, reason: &str) -> Result<Rollback, String> {
        self.txn()?.rollback(reason)
    }

    pub fn unfreeze(&self) -> Result<bool, String> {
        self.txn()?.unfreeze()
    }
}

impl Txn<'_> {
    pub fn store(&self) -> &Store {
        self.st
    }

    pub fn create(&self, mut m: Manifest, source: Option<&Path>) -> Result<Manifest, String> {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if m.created_ts_ms == 0 {
            m.created_ts_ms = now_ms() as u64;
        }
        if m.id.is_empty() {
            m.id = format!("b{}-{}", m.created_ts_ms, m.fingerprint());
        }
        m.validate()?;
        if m.adapter_file.is_some() && source.is_none() {
            return Err("adapter_file needs a source bundle directory".into());
        }
        let root = &self.st.root;
        let dir = self.st.dir(&m.id)?;
        if std::fs::symlink_metadata(&dir).is_ok() {
            return Err(format!("bundle `{}` already exists and is immutable", m.id));
        }
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let stage = root.join(format!(".stage-{}-{}-{n}", m.id, std::process::id()));
        private_subdir(&stage)?;
        let staged = (|| {
            if let Some(src) = source {
                copy_tree(src, &stage, &[MANIFEST, "sha256"])?;
            }
            write_private(&stage.join(MANIFEST), &serde_json::to_vec_pretty(&m).map_err(s)?, 0o400).map_err(s)?;
            verify_adapter(&stage, &m)?;
            fsync_dir(&stage)?;
            std::fs::rename(&stage, &dir).map_err(|e| format!("publish {}: {e}", m.id))?;
            fsync_dir(root)
        })();
        if let Err(e) = staged {
            let _ = std::fs::remove_dir_all(&stage);
            return Err(e);
        }
        Ok(m)
    }

    pub fn promote(&self, id: &str) -> Result<(), String> {
        if let Some(f) = self.st.frozen() {
            return Err(format!("promotions frozen: {}", f.reason));
        }
        self.st.get(id)?;
        let cur = self.st.current_id()?;
        if cur.as_deref() == Some(id) {
            return Ok(());
        }
        if let Some(c) = cur {
            replace_symlink(&self.st.root.join(PREVIOUS), &c).map_err(s)?;
        }
        replace_symlink(&self.st.root.join(CURRENT), id).map_err(s)?;
        fsync_dir(&self.st.root)
    }

    pub fn rollback(&self, reason: &str) -> Result<Rollback, String> {
        let root = &self.st.root;
        let from = self.st.current_id().ok().flatten();
        let restored = self.st.previous_id().ok().flatten().filter(|p| self.st.get(p).is_ok());
        let frozen = Frozen { reason: reason.chars().take(512).collect(), ts_ms: now_ms() as u64, rolled_back_from: from.clone(), restored: restored.clone() };
        write_private(&root.join(FROZEN), &serde_json::to_vec_pretty(&frozen).map_err(s)?, 0o600).map_err(s)?;
        match &restored {
            Some(p) => replace_symlink(&root.join(CURRENT), p).map_err(s)?,
            None => remove_link(&root.join(CURRENT))?,
        }
        remove_link(&root.join(PREVIOUS))?;
        fsync_dir(root)?;
        Ok(Rollback { from, restored, frozen })
    }

    pub fn unfreeze(&self) -> Result<bool, String> {
        match std::fs::remove_file(self.st.root.join(FROZEN)) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e.to_string()),
        }
    }
}

#[cfg(test)]
pub fn scratch(tag: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let p = std::env::temp_dir().join(format!("pertinax-bundle-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

#[cfg(test)]
mod tests;
