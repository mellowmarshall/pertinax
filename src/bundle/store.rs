use super::manifest::{Manifest, SERIALIZER_VERSION, valid_id};
use crate::ledger::fsguard::{self, io, private_dir, read_private, read_symlink_name, replace_symlink, secure_root, verify_owned_dir, write_private};
use crate::ledger::record::now_ms;
use serde::{Deserialize, Serialize};
use std::os::unix::fs::DirBuilderExt;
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

pub fn default_root() -> Option<PathBuf> {
    fsguard::state_dir("DOMSTEP_BUNDLE_DIR", "bundles")
}

fn s<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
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

    fn dir(&self, id: &str) -> Result<PathBuf, String> {
        if !valid_id(id) {
            return Err(format!("invalid bundle id `{id}`"));
        }
        Ok(self.root.join(id))
    }

    pub fn create(&self, mut m: Manifest) -> Result<Manifest, String> {
        m.created_ts_ms = now_ms() as u64;
        m.serializer_version = SERIALIZER_VERSION;
        if m.id.is_empty() {
            m.id = format!("b{}-{}", m.created_ts_ms, m.fingerprint());
        }
        m.validate()?;
        let dir = self.dir(&m.id)?;
        if std::fs::symlink_metadata(&dir).is_ok() {
            return Err(format!("bundle `{}` already exists and is immutable", m.id));
        }
        std::fs::DirBuilder::new().mode(0o700).create(&dir).map_err(|e| format!("create {}: {e}", m.id))?;
        private_dir(&dir).map_err(s)?;
        let body = serde_json::to_vec_pretty(&m).map_err(s)?;
        write_private(&dir.join(MANIFEST), &body, 0o400).map_err(s)?;
        Ok(m)
    }

    pub fn get(&self, id: &str) -> Result<Manifest, String> {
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

    pub fn list(&self) -> Result<Vec<Manifest>, String> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(&self.root).map_err(s)?.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if valid_id(&name) && e.file_type().is_ok_and(|t| t.is_dir()) {
                out.push(self.get(&name)?);
            }
        }
        out.sort_by(|a, b| a.created_ts_ms.cmp(&b.created_ts_ms).then(a.id.cmp(&b.id)));
        Ok(out)
    }

    fn link(&self, name: &str) -> Option<String> {
        read_symlink_name(&self.root.join(name)).filter(|id| valid_id(id))
    }

    pub fn current_id(&self) -> Option<String> {
        self.link(CURRENT)
    }

    pub fn previous_id(&self) -> Option<String> {
        self.link(PREVIOUS)
    }

    pub fn current(&self) -> Result<Option<Manifest>, String> {
        match self.current_id() {
            Some(id) => self.get(&id).map(Some),
            None => Ok(None),
        }
    }

    pub fn frozen(&self) -> Option<Frozen> {
        let path = self.root.join(FROZEN);
        match read_private(&path, MAX_MANIFEST) {
            Ok(raw) => Some(serde_json::from_slice(&raw).unwrap_or(Frozen { reason: "unreadable freeze marker".into(), ts_ms: 0, rolled_back_from: None, restored: None })),
            Err(_) if std::fs::symlink_metadata(&path).is_ok() => Some(Frozen { reason: "unsafe freeze marker".into(), ts_ms: 0, rolled_back_from: None, restored: None }),
            Err(_) => None,
        }
    }

    pub fn unfreeze(&self) -> Result<bool, String> {
        match std::fs::remove_file(self.root.join(FROZEN)) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(io(e).to_string()),
        }
    }

    pub fn promote(&self, id: &str) -> Result<(), String> {
        if let Some(f) = self.frozen() {
            return Err(format!("promotions frozen: {}", f.reason));
        }
        self.get(id)?;
        let cur = self.current_id();
        if cur.as_deref() == Some(id) {
            return Ok(());
        }
        if let Some(c) = cur {
            replace_symlink(&self.root.join(PREVIOUS), &c).map_err(s)?;
        }
        replace_symlink(&self.root.join(CURRENT), id).map_err(s)
    }

    pub fn rollback(&self, reason: &str) -> Result<Rollback, String> {
        let from = self.current_id();
        let restored = self.previous_id().filter(|p| self.get(p).is_ok());
        let frozen = Frozen { reason: reason.chars().take(512).collect(), ts_ms: now_ms() as u64, rolled_back_from: from.clone(), restored: restored.clone() };
        write_private(&self.root.join(FROZEN), &serde_json::to_vec_pretty(&frozen).map_err(s)?, 0o600).map_err(s)?;
        match &restored {
            Some(p) => replace_symlink(&self.root.join(CURRENT), p).map_err(s)?,
            None => remove_link(&self.root.join(CURRENT))?,
        }
        remove_link(&self.root.join(PREVIOUS))?;
        Ok(Rollback { from, restored, frozen })
    }
}

fn remove_link(p: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_symlink() => std::fs::remove_file(p).map_err(s),
        Ok(_) => Err(format!("{} is not a symlink", p.display())),
        Err(_) => Ok(()),
    }
}

#[cfg(test)]
pub fn scratch(tag: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let p = std::env::temp_dir().join(format!("domstep-bundle-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::manifest::sample;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn create_is_immutable_private_and_validated() {
        let root = scratch("create");
        let st = Store::open(&root).unwrap();
        let m = st.create(sample("b1", 0.9, 0.2)).unwrap();
        assert!(st.create(sample("b1", 0.9, 0.2)).unwrap_err().contains("immutable"));
        assert_eq!(std::fs::metadata(root.join("b1")).unwrap().permissions().mode() & 0o777, 0o700);
        assert_eq!(std::fs::metadata(root.join("b1/manifest.json")).unwrap().permissions().mode() & 0o777, 0o400);
        assert_eq!(st.get("b1").unwrap(), m);
        let auto = st.create(sample("", 0.9, 0.2)).unwrap();
        assert!(auto.id.starts_with('b') && st.get(&auto.id).is_ok());
        assert!(st.create(sample("current", 0.9, 0.2)).is_err());
        assert!(st.get("../etc").is_err());
        assert_eq!(st.list().unwrap().len(), 2);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn promote_rollback_freeze_unfreeze() {
        let root = scratch("promote");
        let st = Store::open(&root).unwrap();
        st.create(sample("b1", 0.9, 0.2)).unwrap();
        st.create(sample("b2", 0.92, 0.2)).unwrap();
        st.promote("b1").unwrap();
        assert_eq!((st.current_id().as_deref(), st.previous_id()), (Some("b1"), None));
        st.promote("b2").unwrap();
        assert_eq!((st.current_id().as_deref(), st.previous_id().as_deref()), (Some("b2"), Some("b1")));
        let rb = st.rollback("manual").unwrap();
        assert_eq!((rb.from.as_deref(), rb.restored.as_deref()), (Some("b2"), Some("b1")));
        assert_eq!(st.current_id().as_deref(), Some("b1"));
        assert!(st.promote("b2").unwrap_err().contains("frozen"));
        assert_eq!(st.frozen().unwrap().rolled_back_from.as_deref(), Some("b2"));
        assert!(st.unfreeze().unwrap());
        assert!(!st.unfreeze().unwrap());
        st.promote("b2").unwrap();
        assert_eq!(st.current_id().as_deref(), Some("b2"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rollback_without_previous_clears_current_and_refuses_git() {
        let root = scratch("noprev");
        let st = Store::open(&root).unwrap();
        st.create(sample("b1", 0.9, 0.2)).unwrap();
        st.promote("b1").unwrap();
        let rb = st.rollback("canary").unwrap();
        assert_eq!(rb.restored, None);
        assert_eq!(st.current().unwrap(), None);
        assert!(Store::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("bundles-should-not-exist")).is_err());
        assert!(Store::open_existing(&root.join("missing")).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hostile_current_link_is_ignored() {
        let root = scratch("hostile");
        let st = Store::open(&root).unwrap();
        std::os::unix::fs::symlink("/etc", root.join("current")).unwrap();
        assert_eq!(st.current_id(), None);
        std::fs::remove_file(root.join("current")).unwrap();
        std::os::unix::fs::symlink("nope", root.join("current")).unwrap();
        assert!(st.current().is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
}
