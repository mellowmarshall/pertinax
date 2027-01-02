use super::*;

#[test]
fn lib_candidates_prefer_explicit_and_require_absolute_paths() {
    let explicit = default_qwen4_lib_candidates(Some(Path::new("/opt/custom/libqwen4_hip.so"))).unwrap();
    assert_eq!(explicit, vec![PathBuf::from("/opt/custom/libqwen4_hip.so")]);
    assert!(default_qwen4_lib_candidates(Some(Path::new("native/qwen4_hip/libqwen4_hip.so"))).is_err());
    let auto = default_qwen4_lib_candidates(None).unwrap();
    assert!(auto.iter().all(|p| p.is_absolute()));
    assert!(!auto.iter().any(|p| p == Path::new("native/qwen4_hip/libqwen4_hip.so")));
    if let Ok(exe) = std::env::current_exe()
        && let Some(gp) = exe.parent().and_then(|d| d.parent()).and_then(|p| p.parent())
    {
        assert!(auto.contains(&gp.join("native").join("qwen4_hip").join("libqwen4_hip.so")));
    }
}
