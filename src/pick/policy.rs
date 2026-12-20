use super::gate::{Platt, Thresholds};
use crate::bundle::manifest::{Manifest, PICKER_MODES, SERIALIZER_VERSION};
use crate::bundle::store::{Store, default_root};
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct Policy {
    pub platt: Platt,
    pub thresholds: Thresholds,
    pub picker_mode: String,
    pub bundle_id: Option<String>,
}

impl Policy {
    pub fn builtin() -> Policy {
        Policy { platt: Platt::IDENTITY_SIGMOID, thresholds: Thresholds::DEFAULT, picker_mode: "auto".into(), bundle_id: None }
    }

    pub fn from_manifest(m: &Manifest) -> Policy {
        Policy { platt: m.platt, thresholds: m.thresholds, picker_mode: m.picker_mode.clone(), bundle_id: Some(m.id.clone()) }
    }

    pub fn from_store_root(root: &Path) -> Policy {
        let m = Store::open_existing(root).ok().flatten().and_then(|s| s.current().ok().flatten());
        match m {
            Some(m) if m.serializer_version == SERIALIZER_VERSION => Policy::from_manifest(&m),
            _ => Policy::builtin(),
        }
    }

    pub fn with_overrides(mut self, platt: Option<&str>, mode: Option<&str>) -> Policy {
        if let Some(p) = platt.and_then(Platt::parse) {
            self.platt = p;
        }
        if let Some(m) = mode.filter(|m| PICKER_MODES.contains(m)) {
            self.picker_mode = m.to_string();
        }
        self
    }

    pub fn active() -> Policy {
        let base = default_root().map(|r| Policy::from_store_root(&r)).unwrap_or_else(Policy::builtin);
        let platt = std::env::var("DOMSTEP_PLATT").ok();
        let mode = std::env::var("DOMSTEP_PICKER_MODE").ok();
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
        st.create(m).unwrap();
        assert_eq!(Policy::from_store_root(&root), Policy::builtin());
        st.promote("b7").unwrap();
        let p = Policy::from_store_root(&root);
        assert_eq!((p.platt, p.thresholds.tau_abs, p.picker_mode.as_str(), p.bundle_id.as_deref()), (Platt { a: -1.5, b: 0.25 }, 0.6, "laya", Some("b7")));
        let o = p.clone().with_overrides(Some("-2,0.5"), Some("gte"));
        assert_eq!((o.platt, o.picker_mode.as_str(), o.thresholds.tau_abs), (Platt { a: -2.0, b: 0.5 }, "gte", 0.6));
        assert_eq!(p.clone().with_overrides(Some("bad"), Some("evil")), p);
        let _ = std::fs::remove_dir_all(&root);
    }
}
