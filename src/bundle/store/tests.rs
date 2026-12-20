use super::*;
use crate::bundle::manifest::sample;
use crate::bundle::sha256::Sha256;
use std::os::unix::fs::PermissionsExt;
use std::time::{Duration, Instant};

const ADAPTER: &[u8] = b"fake safetensors payload";

fn adapter_sha() -> String {
    let mut h = Sha256::default();
    h.update(ADAPTER);
    h.hex()
}

fn trainer_dir(root: &Path, id: &str, sha: &str) -> PathBuf {
    let dir = root.join("train").join(id);
    std::fs::create_dir_all(dir.join("weights")).unwrap();
    std::fs::write(dir.join("lora_adapter.safetensors"), ADAPTER).unwrap();
    std::fs::write(dir.join("weights/adapter_config.json"), "{}").unwrap();
    std::fs::write(dir.join("metrics.json"), "{}").unwrap();
    std::fs::write(dir.join("sha256"), "stale").unwrap();
    let mut m = sample(id, 0.9, 0.2);
    m.weights_sha256 = sha.into();
    m.adapter_file = Some("lora_adapter.safetensors".into());
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
    dir
}

#[test]
fn create_is_immutable_private_and_validated() {
    let root = scratch("create");
    let st = Store::open(&root).unwrap();
    let m = st.create(sample("b1", 0.9, 0.2), None).unwrap();
    assert!(st.create(sample("b1", 0.9, 0.2), None).unwrap_err().contains("immutable"));
    assert_eq!(std::fs::metadata(root.join("b1")).unwrap().permissions().mode() & 0o777, 0o700);
    assert_eq!(std::fs::metadata(root.join("b1/manifest.json")).unwrap().permissions().mode() & 0o777, 0o400);
    assert_eq!(st.get("b1").unwrap(), m);
    let auto = st.create(sample("", 0.9, 0.2), None).unwrap();
    assert!(auto.id.starts_with('b') && st.get(&auto.id).is_ok());
    assert!(st.create(sample("current", 0.9, 0.2), None).is_err());
    let mut wrong_version = sample("b9", 0.9, 0.2);
    wrong_version.serializer_version = 7;
    assert!(st.create(wrong_version, None).unwrap_err().contains("serializer_version"));
    let mut orphan = sample("b8", 0.9, 0.2);
    orphan.adapter_file = Some("a.bin".into());
    assert!(st.create(orphan, None).unwrap_err().contains("source"));
    assert!(st.get("../etc").is_err());
    assert_eq!(st.list().unwrap().len(), 2);
    assert!(std::fs::read_dir(&root).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().starts_with(".stage")));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn adopts_trainer_bundle_and_verifies_adapter_sha256() {
    let root = scratch("adopt");
    let st = Store::open(&root.join("bundles")).unwrap();
    let src = trainer_dir(&root, "lora-ok", &adapter_sha());
    let m = st.adopt(&src).unwrap();
    assert_eq!((m.id.as_str(), m.adapter_file.as_deref()), ("lora-ok", Some("lora_adapter.safetensors")));
    let dir = st.root.join("lora-ok");
    assert!(dir.join("weights/adapter_config.json").is_file() && dir.join("metrics.json").is_file() && !dir.join("sha256").exists());
    st.promote("lora-ok").unwrap();
    assert_eq!(st.current().unwrap().unwrap().weights_sha256, adapter_sha());

    let adapter = dir.join("lora_adapter.safetensors");
    std::fs::write(&adapter, b"tampered").unwrap();
    assert!(st.get("lora-ok").unwrap_err().contains("sha256"));
    assert!(st.current().is_err());
    assert!(st.promote("lora-ok").is_err());

    let bad = trainer_dir(&root, "lora-bad", &"0".repeat(64));
    assert!(st.adopt(&bad).unwrap_err().contains("sha256"));
    assert!(!st.root.join("lora-bad").exists());
    assert!(std::fs::read_dir(&st.root).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().starts_with(".stage")));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn promote_rollback_freeze_unfreeze() {
    let root = scratch("promote");
    let st = Store::open(&root).unwrap();
    st.create(sample("b1", 0.9, 0.2), None).unwrap();
    st.create(sample("b2", 0.92, 0.2), None).unwrap();
    st.promote("b1").unwrap();
    assert_eq!((st.current_id().unwrap().as_deref(), st.previous_id().unwrap()), (Some("b1"), None));
    st.promote("b2").unwrap();
    assert_eq!((st.current_id().unwrap().as_deref(), st.previous_id().unwrap().as_deref()), (Some("b2"), Some("b1")));
    let rb = st.rollback("manual").unwrap();
    assert_eq!((rb.from.as_deref(), rb.restored.as_deref()), (Some("b2"), Some("b1")));
    assert_eq!(st.current_id().unwrap().as_deref(), Some("b1"));
    assert!(st.promote("b2").unwrap_err().contains("frozen"));
    assert_eq!(st.frozen().unwrap().rolled_back_from.as_deref(), Some("b2"));
    assert!(st.unfreeze().unwrap());
    assert!(!st.unfreeze().unwrap());
    st.promote("b2").unwrap();
    assert_eq!(st.current_id().unwrap().as_deref(), Some("b2"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn rollback_without_previous_clears_current_and_refuses_git() {
    let root = scratch("noprev");
    let st = Store::open(&root).unwrap();
    st.create(sample("b1", 0.9, 0.2), None).unwrap();
    st.promote("b1").unwrap();
    let rb = st.rollback("canary").unwrap();
    assert_eq!(rb.restored, None);
    assert_eq!(st.current().unwrap(), None);
    assert!(Store::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("bundles-should-not-exist")).is_err());
    assert!(Store::open_existing(&root.join("missing")).unwrap().is_none());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn hostile_current_link_fails_closed() {
    let root = scratch("hostile");
    let st = Store::open(&root).unwrap();
    st.create(sample("b1", 0.9, 0.2), None).unwrap();
    std::os::unix::fs::symlink("/etc", root.join("current")).unwrap();
    assert!(st.current_id().is_err());
    assert!(st.current().is_err());
    assert!(st.promote("b1").is_err());
    std::fs::remove_file(root.join("current")).unwrap();
    std::os::unix::fs::symlink("nope", root.join("current")).unwrap();
    assert!(st.current().is_err());
    std::fs::remove_file(root.join("current")).unwrap();
    std::fs::create_dir(root.join("current")).unwrap();
    assert!(st.current_id().is_err());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn store_lock_serializes_writers() {
    let root = scratch("lock");
    let st = Store::open(&root).unwrap();
    st.create(sample("b1", 0.9, 0.2), None).unwrap();
    let held = st.txn().unwrap();
    let r2 = st.root.clone();
    let t0 = Instant::now();
    let h = std::thread::spawn(move || {
        Store { root: r2 }.promote("b1").unwrap();
        t0.elapsed()
    });
    std::thread::sleep(Duration::from_millis(250));
    assert_eq!(held.store().current_id().unwrap(), None);
    drop(held);
    assert!(h.join().unwrap() >= Duration::from_millis(240));
    assert_eq!(st.current_id().unwrap().as_deref(), Some("b1"));
    let _ = std::fs::remove_dir_all(&root);
}
