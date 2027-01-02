use super::*;
use crate::voice::keys::key_combo;

#[test]
fn parses_controls_navigation_keys_and_typing() {
    assert_eq!(parse_utterance("Exit voice mode."), VoiceIntent::Exit);
    assert_eq!(parse_utterance("Stop!"), VoiceIntent::Stop);
    assert_eq!(parse_utterance("scroll down"), VoiceIntent::Scroll { value: "600".into() });
    assert_eq!(parse_utterance("please go back"), VoiceIntent::HistoryNav { dir: HistoryDir::Back });
    assert_eq!(parse_utterance("press enter"), VoiceIntent::PressKey { key: key_combo("Enter", "Return", "Enter") });
    assert_eq!(
        parse_utterance("press control c"),
        VoiceIntent::PressKey { key: key_combo("Control+c", "ctrl+c", "Ctrl+C") }
    );
    assert_eq!(parse_utterance("type hello world"), VoiceIntent::TypeText { text: "hello world".into() });
    assert_eq!(
        parse_utterance("Fourth tab."),
        VoiceIntent::PressKey { key: key_combo("Control+4", "ctrl+4", "Ctrl+4") }
    );
    assert_eq!(
        parse_utterance("Switch to the second tab"),
        VoiceIntent::PressKey { key: key_combo("Control+2", "ctrl+2", "Ctrl+2") }
    );
    assert_eq!(
        parse_utterance("go to tab 4"),
        VoiceIntent::PressKey { key: key_combo("Control+4", "ctrl+4", "Ctrl+4") }
    );
    assert_eq!(
        parse_utterance("last tab"),
        VoiceIntent::PressKey { key: key_combo("Control+9", "ctrl+9", "Ctrl+9") }
    );
    assert_eq!(
        parse_utterance("open exp.quest"),
        VoiceIntent::OpenUrl { url: "https://exp.quest".into() }
    );
    assert_eq!(
        parse_utterance("open new tab"),
        VoiceIntent::PressKey { key: key_combo("Control+t", "ctrl+t", "Ctrl+T") }
    );
    assert!(matches!(parse_utterance("open close tab"), VoiceIntent::ClickTarget { .. }));
    assert!(matches!(parse_utterance("select close tab"), VoiceIntent::ClickTarget { .. }));
    assert!(matches!(parse_utterance("open tab"), VoiceIntent::ClickTarget { .. }));
    assert!(matches!(parse_utterance("go to tab"), VoiceIntent::ClickTarget { .. }));
    assert!(matches!(parse_utterance("open alt tab"), VoiceIntent::ClickTarget { .. }));
    assert!(matches!(parse_utterance("open the settings tab"), VoiceIntent::ClickTarget { .. }));
}

#[test]
fn parses_apps_urls_focus_and_dom_targets() {
    assert_eq!(parse_utterance("open Chrome"), VoiceIntent::AppAction { launch: true, app: "Chrome".into() });
    assert_eq!(parse_utterance("use Chrome"), VoiceIntent::AppAction { launch: true, app: "Chrome".into() });
    assert_eq!(parse_utterance("open github.com"), VoiceIntent::OpenUrl { url: "https://github.com".into() });
    assert_eq!(
        parse_utterance("find the send button and press enter"),
        VoiceIntent::FocusDom {
            target: "send".into(),
            role_hint: Some("button".into()),
            within: None,
            press_enter: true,
            explicit_find: true,
        }
    );
    assert_eq!(
        parse_utterance("click Save in Billing"),
        VoiceIntent::ClickTarget { target: "Save".into(), role_hint: None, within: Some("Billing".into()) }
    );
    assert_eq!(
        parse_utterance("search for rust async"),
        VoiceIntent::Fill {
            target: "search".into(),
            role_hint: Some("searchbox".into()),
            within: None,
            value: "rust async".into(),
            submit: true,
        }
    );
    assert_eq!(
        parse_utterance("put 30101 in origin zip"),
        VoiceIntent::Fill {
            target: "origin zip".into(),
            role_hint: None,
            within: None,
            value: "30101".into(),
            submit: false,
        }
    );
    assert_eq!(
        parse_utterance("right click Settings"),
        VoiceIntent::MouseClick { target: Some("Settings".into()), within: None, double: false, right: true }
    );
}

#[test]
fn routes_unprefixed_phrases_to_decision_model_click() {
    assert_eq!(parse_utterance("pricing"), VoiceIntent::ClickTarget { target: "pricing".into(), role_hint: None, within: None });
    assert_eq!(parse_utterance("the second one"), VoiceIntent::PickChoice { index: 1, raw: "the second one".into() });
    assert_eq!(parse_utterance("click 2"), VoiceIntent::PickChoice { index: 1, raw: "click 2".into() });
    assert_eq!(
        parse_utterance("click the second one"),
        VoiceIntent::PickChoice { index: 1, raw: "click the second one".into() }
    );
    assert_eq!(parse_utterance("none of those"), VoiceIntent::EscalateFallback { clarification: None });
    assert_eq!(
        parse_utterance("none of those, open upcoming concerts"),
        VoiceIntent::EscalateFallback { clarification: Some("open upcoming concerts".into()) }
    );
    assert_eq!(parse_utterance("try fallback"), VoiceIntent::EscalateFallback { clarification: None });
    assert_eq!(
        parse_utterance("fallback click events in the header"),
        VoiceIntent::EscalateFallback { clarification: Some("click events in the header".into()) }
    );
    assert!(is_disambig_refinement("Its events in the nav bar"));
    assert!(is_disambig_refinement("no, the one at the top"));
    assert!(!is_disambig_refinement("Close pop-ups"));
}
