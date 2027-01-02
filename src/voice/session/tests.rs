use super::*;

#[test]
fn voice_base_plan_uses_zero_overlay_hold_ms() {
    let session = VoiceSession {
        cfg: VoiceConfig {
            use_panel: false,
            foreground: true,
            close_owned: false,
            allow_origins: Vec::new(),
            fallback_url: None,
            fallback_model: "local".into(),
            fallback_cmd: None,
            stt_bin: None,
            stt_lib: None,
            stt_model: None,
            threads: None,
            silence_ms: None,
        },
        ledger: None,
        browse: None,
        desktop: None,
        last_tab: None,
        owned_tabs: Vec::new(),
        last_web_window_id: None,
        last_desktop: None,
        last_disambig: None,
        last_focused_hit: None,
        watch: WatchHook::new(),
    };
    let plan = session.base_plan_for(
        &ActiveTarget::Web { tab: "1".into(), window_id: None, geom: None },
        Vec::new(),
        "Click Send",
    );
    assert_eq!(plan.overlay_hold_ms, Some(0));
}
