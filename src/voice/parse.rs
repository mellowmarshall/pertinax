use super::keys::{KeyCombo, known_app_command, normalize_url_candidate, parse_key_phrase, parse_tab_nav_phrase, split_target_and_role};
use phrases::{
    clean_utterance, parse_choice_index, parse_explicit_fallback, split_fill_pair, strip_ci_prefix, strip_enter_suffix,
};
use serde::Serialize;

mod phrases;
#[cfg(test)]
mod tests;

pub use phrases::is_disambig_refinement;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryDir {
    Back,
    Forward,
    Reload,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VoiceIntent {
    Empty,
    Exit,
    Stop,
    EscalateFallback { clarification: Option<String> },
    PickChoice { index: usize, raw: String },
    Scroll { value: String },
    HistoryNav { dir: HistoryDir },
    PressKey { key: KeyCombo },
    TypeText { text: String },
    MouseClick { target: Option<String>, within: Option<String>, double: bool, right: bool },
    FocusDom { target: String, role_hint: Option<String>, within: Option<String>, press_enter: bool, explicit_find: bool },
    OpenUrl { url: String },
    AppAction { launch: bool, app: String },
    Fill { target: String, role_hint: Option<String>, within: Option<String>, value: String, submit: bool },
    Select { target: String, within: Option<String>, value: String },
    ClickTarget { target: String, role_hint: Option<String>, within: Option<String> },
}

pub fn parse_utterance(raw: &str) -> VoiceIntent {
    let cleaned = clean_utterance(raw);
    if cleaned.is_empty() {
        return VoiceIntent::Empty;
    }
    let lower = cleaned.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "exit" | "exit voice mode" | "quit" | "quit voice mode" | "stop voice mode" | "close voice mode" | "close pertinax" | "exit pertinax" | "goodbye"
    ) {
        return VoiceIntent::Exit;
    }
    if matches!(lower.as_str(), "stop" | "cancel" | "abort" | "halt") {
        return VoiceIntent::Stop;
    }
    if let Some(clarification) = parse_explicit_fallback(&cleaned, &lower) {
        return VoiceIntent::EscalateFallback { clarification };
    }
    if let Some(index) = parse_choice_index(&lower) {
        return VoiceIntent::PickChoice { index, raw: cleaned };
    }
    match lower.as_str() {
        "scroll down" | "scroll" => return VoiceIntent::Scroll { value: "600".into() },
        "scroll up" => return VoiceIntent::Scroll { value: "-600".into() },
        "scroll way down" | "scroll down more" => return VoiceIntent::Scroll { value: "1000".into() },
        "scroll way up" | "scroll up more" => return VoiceIntent::Scroll { value: "-1000".into() },
        "scroll to top" | "scroll top" | "go to top" | "top" | "top of page" => return VoiceIntent::Scroll { value: "top".into() },
        "scroll to bottom" | "scroll bottom" | "go to bottom" | "bottom" | "bottom of page" => return VoiceIntent::Scroll { value: "bottom".into() },
        "go back" | "back" | "previous page" => return VoiceIntent::HistoryNav { dir: HistoryDir::Back },
        "go forward" | "forward" | "next page" => return VoiceIntent::HistoryNav { dir: HistoryDir::Forward },
        "reload" | "refresh" | "reload page" | "refresh page" => return VoiceIntent::HistoryNav { dir: HistoryDir::Reload },
        "click here" | "left click" | "mouse click" => return VoiceIntent::MouseClick { target: None, within: None, double: false, right: false },
        "double click" | "double click here" => return VoiceIntent::MouseClick { target: None, within: None, double: true, right: false },
        "right click" | "right click here" => return VoiceIntent::MouseClick { target: None, within: None, double: false, right: true },
        _ => {}
    }
    if let Some(key) = parse_key_phrase(&lower) {
        return VoiceIntent::PressKey { key };
    }
    for prefix in ["press ", "hit ", "tap key ", "send key "] {
        if let Some(rest) = lower.strip_prefix(prefix)
            && let Some(key) = parse_key_phrase(rest)
        {
            return VoiceIntent::PressKey { key };
        }
    }
    for prefix in ["go to ", "switch to ", "open ", "select "] {
        if let Some(rest) = lower.strip_prefix(prefix)
            && let Some(key) = parse_tab_nav_phrase(rest, prefix == "open ")
        {
            return VoiceIntent::PressKey { key };
        }
    }
    if let Some(rest) = strip_ci_prefix(&cleaned, "double click ") {
        let (target, _, within) = split_target_and_role(rest);
        if !target.is_empty() {
            return VoiceIntent::MouseClick { target: Some(target), within, double: true, right: false };
        }
    }
    if let Some(rest) = strip_ci_prefix(&cleaned, "right click ") {
        let (target, _, within) = split_target_and_role(rest);
        if !target.is_empty() {
            return VoiceIntent::MouseClick { target: Some(target), within, double: false, right: true };
        }
    }
    for (prefix, explicit_find) in [("find ", true), ("locate ", true), ("highlight ", true), ("focus on ", false), ("focus ", false)] {
        if let Some(rest) = strip_ci_prefix(&cleaned, prefix) {
            if !explicit_find
                && let Some(app_rest) = strip_ci_prefix(rest, "app ")
                && !app_rest.is_empty()
            {
                return VoiceIntent::AppAction { launch: false, app: app_rest.to_string() };
            }
            let (body, press_enter) = strip_enter_suffix(rest);
            let (target, role_hint, within) = split_target_and_role(body);
            if !target.is_empty() {
                return VoiceIntent::FocusDom { target, role_hint, within, press_enter, explicit_find };
            }
        }
    }
    for prefix in ["switch to ", "switch app ", "activate "] {
        if let Some(rest) = strip_ci_prefix(&cleaned, prefix)
            && !rest.is_empty()
        {
            return VoiceIntent::AppAction { launch: false, app: rest.to_string() };
        }
    }
    for prefix in ["launch ", "start app ", "open app "] {
        if let Some(rest) = strip_ci_prefix(&cleaned, prefix)
            && !rest.is_empty()
        {
            return VoiceIntent::AppAction { launch: true, app: rest.to_string() };
        }
    }
    if let Some(rest) = strip_ci_prefix(&cleaned, "use ")
        && known_app_command(rest).is_some()
    {
        return VoiceIntent::AppAction { launch: true, app: rest.to_string() };
    }
    for prefix in ["open url ", "go to url ", "navigate to ", "visit ", "open ", "go to "] {
        if let Some(rest) = strip_ci_prefix(&cleaned, prefix) {
            if let Some(url) = normalize_url_candidate(rest) {
                return VoiceIntent::OpenUrl { url };
            }
            if prefix == "open " && known_app_command(rest).is_some() {
                return VoiceIntent::AppAction { launch: true, app: rest.to_string() };
            }
            if matches!(prefix, "open " | "go to ") {
                let (target, role_hint, within) = split_target_and_role(rest);
                if !target.is_empty() {
                    return VoiceIntent::ClickTarget { target, role_hint, within };
                }
            }
        }
    }
    for prefix in ["search for ", "search "] {
        if let Some(val) = strip_ci_prefix(&cleaned, prefix)
            && !val.is_empty()
        {
            return VoiceIntent::Fill { target: "search".into(), role_hint: Some("searchbox".into()), within: None, value: val.to_string(), submit: true };
        }
    }
    for prefix in ["fill out ", "fill in ", "fill "] {
        if let Some(rest) = strip_ci_prefix(&cleaned, prefix)
            && let Some((target_raw, value)) = split_fill_pair(rest, &[" with ", " as ", " to "])
        {
            let (target, role_hint, within) = split_target_and_role(&target_raw);
            return VoiceIntent::Fill { target, role_hint, within, value, submit: false };
        }
    }
    for prefix in ["type ", "put ", "enter ", "write "] {
        if let Some(rest) = strip_ci_prefix(&cleaned, prefix) {
            if let Some((value, target_raw)) = split_fill_pair(rest, &[" into the ", " in the ", " into ", " in "]) {
                let (target, role_hint, within) = split_target_and_role(&target_raw);
                return VoiceIntent::Fill { target, role_hint, within, value, submit: false };
            }
            if matches!(prefix, "type " | "write ") && !rest.is_empty() {
                return VoiceIntent::TypeText { text: rest.to_string() };
            }
        }
    }
    if let Some(rest) = strip_ci_prefix(&cleaned, "dictate ")
        && !rest.is_empty()
    {
        return VoiceIntent::TypeText { text: rest.to_string() };
    }
    for prefix in ["select ", "choose "] {
        if let Some(rest) = strip_ci_prefix(&cleaned, prefix) {
            if let Some((value, target_raw)) = split_fill_pair(rest, &[" from the ", " in the ", " from ", " in "]) {
                let (target, _, within) = split_target_and_role(&target_raw);
                return VoiceIntent::Select { target, within, value };
            }
            let (target, role_hint, within) = split_target_and_role(rest);
            if !target.is_empty() {
                return VoiceIntent::ClickTarget { target, role_hint, within };
            }
        }
    }
    for prefix in ["click on ", "click ", "tap on ", "tap ", "press ", "hit ", "check ", "uncheck ", "toggle ", "show "] {
        if let Some(rest) = strip_ci_prefix(&cleaned, prefix) {
            let (target, role_hint, within) = split_target_and_role(rest);
            if !target.is_empty() {
                return VoiceIntent::ClickTarget { target, role_hint, within };
            }
        }
    }
    let (target, role_hint, within) = split_target_and_role(&cleaned);
    VoiceIntent::ClickTarget { target, role_hint, within }
}
