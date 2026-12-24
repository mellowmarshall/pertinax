use super::gate::{ListwiseCal, Platt, Thresholds};
use crate::bundle::manifest::{Manifest, PICKER_MODES};
use crate::bundle::store::{Store, default_root};
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct Policy {
    pub platt: Platt,
    pub listwise: Option<ListwiseCal>,
    pub thresholds: Thresholds,
    pub picker_mode: String,
    pub bundle_id: Option<String>,
}

impl Policy {
    pub fn builtin() -> Policy {
        Policy { platt: Platt::IDENTITY_SIGMOID, listwise: None, thresholds: Thresholds::DEFAULT, picker_mode: "auto".into(), bundle_id: None }
    }

    pub fn from_manifest(m: &Manifest) -> Policy {
        Policy { platt: m.platt, listwise: m.listwise, thresholds: m.thresholds, picker_mode: m.picker_mode.clone(), bundle_id: Some(m.id.clone()) }
    }

    pub fn from_store_root(root: &Path) -> Policy {
        match Store::open_existing(root).and_then(|s| s.map(|s| s.current_manifest()).transpose().map(Option::flatten)) {
            Ok(Some(m)) => Policy::from_manifest(&m),
            Ok(None) => Policy::builtin(),
            Err(e) => {
                eprintln!("pertinax: ignoring bundle store: {e}");
                Policy::builtin()
            }
        }
    }

    pub fn from_picker_socket(path: &Path) -> Option<Policy> {
        let raw = super::wire::get(path, "/v1/policy", std::time::Duration::from_millis(500)).ok()?;
        let m: Manifest = serde_json::from_slice(&raw).ok()?;
        m.validate().ok()?;
        Some(Policy::from_manifest(&m))
    }

    pub fn with_overrides(mut self, platt: Option<&str>, mode: Option<&str>) -> Policy {
        if let Some(p) = platt.and_then(Platt::parse) {
            self.platt = p;
            self.bundle_id = None;
        }
        if let Some(m) = mode.filter(|m| PICKER_MODES.contains(m)) {
            self.picker_mode = m.to_string();
            self.bundle_id = None;
        }
        self
    }

    pub fn active() -> Policy {
        let from_store = default_root()
            .and_then(|r| match Store::open_existing(&r).and_then(|s| s.map(|s| s.current_manifest()).transpose().map(Option::flatten)) {
                Ok(m) => m.map(|m| Policy::from_manifest(&m)),
                Err(e) => {
                    eprintln!("pertinax: ignoring bundle store: {e}");
                    None
                }
            });
        let base = from_store
            .or_else(|| super::wire::default_socket().as_deref().and_then(Policy::from_picker_socket))
            .unwrap_or_else(Policy::builtin);
        let platt = std::env::var("PERTINAX_PLATT").ok();
        let mode = std::env::var("PERTINAX_PICKER_MODE").ok();
        base.with_overrides(platt.as_deref(), mode.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::manifest::sample;
    use crate::bundle::store::scratch;

    #[test]
    fn current_bundle_drives_policy_and_env_overrides_win() {
        let root = scratch("policy");
        assert_eq!(Policy::from_store_root(&root), Policy::builtin());
        let st = Store::open(&root).unwrap();
        let mut m = sample("b7", 0.9, 0.1);
        m.platt = Platt { a: -1.5, b: 0.25 };
        m.thresholds = Thresholds { tau_abs: 0.6, tau_margin: 0.2, tau_none: 0.1 };
        m.picker_mode = "laya".into();
        st.create(m, None).unwrap();
        assert_eq!(Policy::from_store_root(&root), Policy::builtin());
        st.promote("b7").unwrap();
        let p = Policy::from_store_root(&root);
        assert_eq!((p.platt, p.thresholds.tau_abs, p.picker_mode.as_str(), p.bundle_id.as_deref()), (Platt { a: -1.5, b: 0.25 }, 0.6, "laya", Some("b7")));
        let o = p.clone().with_overrides(Some("-2,0.5"), Some("gte"));
        assert_eq!((o.platt, o.picker_mode.as_str(), o.thresholds.tau_abs, o.bundle_id), (Platt { a: -2.0, b: 0.5 }, "gte", 0.6, None));
        assert_eq!(p.clone().with_overrides(None, Some("auto")).bundle_id, None);
        assert_eq!(p.clone().with_overrides(Some("-3,0"), None).bundle_id, None);
        assert_eq!(p.clone().with_overrides(Some("bad"), Some("evil")), p);
        std::fs::remove_file(root.join("current")).unwrap();
        std::os::unix::fs::symlink("/etc", root.join("current")).unwrap();
        assert_eq!(Policy::from_store_root(&root), Policy::builtin());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn policy_fetches_manifest_from_picker_socket() {
        use std::io::{Read, Write};
        use std::os::unix::net::UnixListener;

        let dir = scratch("policy-sock");
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("picker.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let mut m = sample("b9-set", 0.92, 0.08);
        m.listwise = Some(ListwiseCal { temperature: 1.31, lexical_weight: 0.75, logit_floor: -0.25 });
        m.thresholds = Thresholds { tau_abs: 0.62, tau_margin: 0.55, tau_none: 0.2 };
        let body = serde_json::to_vec(&m).unwrap();
        let body_clone = body.clone();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req = [0u8; 512];
            let n = stream.read(&mut req).unwrap();
            let req_str = String::from_utf8_lossy(&req[..n]);
            assert!(req_str.starts_with("GET /v1/policy HTTP/1.1\r\n"), "{req_str}");
            let head = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body_clone.len());
            stream.write_all(head.as_bytes()).unwrap();
            stream.write_all(&body_clone).unwrap();
        });
        let got = Policy::from_picker_socket(&sock).expect("policy from socket");
        handle.join().unwrap();
        assert_eq!(got.bundle_id.as_deref(), Some("b9-set"));
        assert_eq!(got.listwise, m.listwise);
        assert_eq!(got.thresholds, m.thresholds);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
