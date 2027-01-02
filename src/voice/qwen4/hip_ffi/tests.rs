use super::*;

#[test]
fn lib_candidates_prefer_explicit_and_never_search_cwd() {
    let explicit = default_qwen4_lib_candidates(Some(Path::new("/opt/custom/libqwen4_hip.so")));
    assert_eq!(explicit, vec![PathBuf::from("/opt/custom/libqwen4_hip.so")]);
    let auto = default_qwen4_lib_candidates(None);
    assert!(auto.iter().all(|p| p.is_absolute()));
    assert!(!auto.iter().any(|p| p == Path::new("native/qwen4_hip/libqwen4_hip.so")));
}
