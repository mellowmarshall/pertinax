use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusMode {
    Focus,
    Background,
}

impl Default for FocusMode {
    fn default() -> Self {
        FocusMode::Focus
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    Natural,
    Dom,
}

impl Default for InputMode {
    fn default() -> Self {
        InputMode::Natural
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserPrefs {
    pub full_auto: bool,
    pub focus_mode: FocusMode,
    pub input_mode: InputMode,
    pub dock_side: String,
    pub collapsed: bool,
}

impl Default for UserPrefs {
    fn default() -> Self {
        UserPrefs {
            full_auto: !cfg!(test),
            focus_mode: FocusMode::Focus,
            input_mode: InputMode::Natural,
            dock_side: "left".to_string(),
            collapsed: false,
        }
    }
}

pub fn prefs_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PERTINAX_PREFS_PATH") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if cfg!(test) {
        return None;
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg.trim()).join("pertinax").join("prefs.json"));
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .map(|h| PathBuf::from(h.trim()).join(".config").join("pertinax").join("prefs.json"))
}

pub fn effective_foreground(explicit: Option<bool>) -> bool {
    if let Some(v) = explicit {
        return v;
    }
    match load().focus_mode {
        FocusMode::Background => false,
        FocusMode::Focus => {
            std::env::var("PERTINAX_FOREGROUND").ok().as_deref() == Some("1")
                || prefs_path().is_some()
        }
    }
}

pub fn load() -> UserPrefs {
    let Some(path) = prefs_path() else {
        return UserPrefs::default();
    };
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return UserPrefs::default();
    };
    let mut p: UserPrefs = serde_json::from_str(&raw).unwrap_or_default();
    if p.dock_side != "right" {
        p.dock_side = "left".to_string();
    }
    p
}

#[cfg(test)]
pub fn save(prefs: &UserPrefs) -> Result<(), String> {
    let Some(path) = prefs_path() else {
        return Ok(());
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_file_name(format!(".{}.tmp.{}", "prefs.json", std::process::id()));
    let body = serde_json::to_string_pretty(prefs).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_prefs_safe_in_tests_and_round_trips_via_env() {
        let def = UserPrefs::default();
        assert!(!def.full_auto);
        assert_eq!(def.focus_mode, FocusMode::Focus);
        assert_eq!(def.input_mode, InputMode::Natural);
        assert_eq!(def.dock_side, "left");
        assert!(!def.collapsed);

        let dir = std::env::temp_dir().join(format!("pertinax-prefs-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("prefs.json");
        unsafe { std::env::set_var("PERTINAX_PREFS_PATH", &path); }
        let want = UserPrefs {
            full_auto: true,
            focus_mode: FocusMode::Background,
            input_mode: InputMode::Dom,
            dock_side: "right".into(),
            collapsed: true,
        };
        save(&want).unwrap();
        assert_eq!(load(), want);
        std::fs::write(&path, r#"{"full_auto":false,"dock_side":"bogus"}"#).unwrap();
        let norm = load();
        assert!(!norm.full_auto && norm.dock_side == "left");
        assert!(!effective_foreground(Some(false)));
        assert!(effective_foreground(Some(true)));
        assert!(effective_foreground(None));
        save(&UserPrefs { focus_mode: FocusMode::Background, ..want }).unwrap();
        assert!(!effective_foreground(None));
        unsafe { std::env::remove_var("PERTINAX_PREFS_PATH"); }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
