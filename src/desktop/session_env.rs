use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionEnv {
    pub xdg_runtime_dir: Option<String>,
    pub dbus_addr: Option<String>,
    pub wayland_display: Option<String>,
    pub display: Option<String>,
    pub xauthority: Option<String>,
    pub ydotool_socket: Option<String>,
}

impl SessionEnv {
    pub fn has_display(&self) -> bool {
        self.display.is_some() || self.wayland_display.is_some()
    }

    pub fn apply_to(&self, cmd: &mut Command) {
        if let Some(v) = &self.xdg_runtime_dir {
            cmd.env("XDG_RUNTIME_DIR", v);
        }
        if let Some(v) = &self.dbus_addr {
            cmd.env("DBUS_SESSION_BUS_ADDRESS", v);
        }
        if let Some(v) = &self.wayland_display {
            cmd.env("WAYLAND_DISPLAY", v);
        }
        if let Some(v) = &self.display {
            cmd.env("DISPLAY", v);
        }
        if let Some(v) = &self.xauthority {
            cmd.env("XAUTHORITY", v);
        }
        if let Some(v) = &self.ydotool_socket {
            cmd.env("YDOTOOL_SOCKET", v);
        }
    }
}

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

fn owned_by(path: &Path, uid: u32) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.uid() == uid)
}

fn find_x11_display(uid: u32) -> Option<String> {
    let dir = Path::new("/tmp/.X11-unix");
    let mut fallback: Option<String> = None;
    for i in 0..=9 {
        let sock = dir.join(format!("X{i}"));
        if !sock.exists() {
            continue;
        }
        if owned_by(&sock, uid) {
            return Some(format!(":{i}"));
        }
        if fallback.is_none() {
            fallback = Some(format!(":{i}"));
        }
    }
    fallback
}

fn find_xauthority(runtime_dir: Option<&str>, uid: u32) -> Option<String> {
    if let Some(rt) = runtime_dir {
        let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
        if let Ok(entries) = std::fs::read_dir(rt) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if !name.to_string_lossy().starts_with(".mutter-Xwaylandauth.") {
                    continue;
                }
                let path = entry.path();
                let Ok(meta) = std::fs::metadata(&path) else { continue };
                if !meta.is_file() || meta.uid() != uid {
                    continue;
                }
                let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                if best.as_ref().is_none_or(|(t, _)| mtime > *t) {
                    best = Some((mtime, path));
                }
            }
        }
        if let Some((_, p)) = best {
            return Some(p.display().to_string());
        }
    }
    if let Some(home) = non_empty_env("HOME") {
        let p = PathBuf::from(home).join(".Xauthority");
        if p.is_file() {
            return Some(p.display().to_string());
        }
    }
    None
}

pub fn discover() -> SessionEnv {
    let uid = unsafe { libc::getuid() };
    let xdg_runtime_dir = non_empty_env("XDG_RUNTIME_DIR").or_else(|| {
        let p = PathBuf::from(format!("/run/user/{uid}"));
        (p.is_dir() && owned_by(&p, uid)).then(|| p.display().to_string())
    });
    let rt = xdg_runtime_dir.as_deref();
    let dbus_addr = non_empty_env("DBUS_SESSION_BUS_ADDRESS").or_else(|| {
        let bus = PathBuf::from(rt?).join("bus");
        bus.exists().then(|| format!("unix:path={}", bus.display()))
    });
    let wayland_display = non_empty_env("WAYLAND_DISPLAY").or_else(|| {
        let r = Path::new(rt?);
        ["wayland-0", "wayland-1"]
            .into_iter()
            .find(|name| r.join(name).exists())
            .map(String::from)
    });
    let display = non_empty_env("DISPLAY").or_else(|| find_x11_display(uid));
    let xauthority = non_empty_env("XAUTHORITY").or_else(|| find_xauthority(rt, uid));
    let ydotool_socket = non_empty_env("YDOTOOL_SOCKET").or_else(|| {
        let sock = PathBuf::from(rt?).join(".ydotool_socket");
        sock.exists().then(|| sock.display().to_string())
    });
    SessionEnv { xdg_runtime_dir, dbus_addr, wayland_display, display, xauthority, ydotool_socket }
}

pub fn is_protected_ui_blocked(structured: Option<&serde_json::Value>) -> bool {
    let Some(s) = structured else { return false };
    s.pointer("/tab/protected_ui/blocked").and_then(serde_json::Value::as_bool) == Some(true)
        || s.pointer("/protected_ui/blocked").and_then(serde_json::Value::as_bool) == Some(true)
}

pub fn is_extension_popup_err(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("extension's popup")
        || (lower.contains("extension") && lower.contains("covering the page"))
        || (lower.contains("protected_ui") && lower.contains("blocked"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_only_chrome_extension_popup_errors() {
        assert!(is_extension_popup_err("Another extension's popup (a password manager or passkey prompt, maybe) is covering the page in tab 123"));
        assert!(is_extension_popup_err("Chrome extension bubble is covering the page"));
        assert!(!is_extension_popup_err("CAPTCHA challenge detected on page"));
        assert!(!is_extension_popup_err("JS dialog alert is open"));
        assert!(!is_extension_popup_err("Timeout 3000ms exceeded"));
        assert!(!is_extension_popup_err("Modal dialog covering the page"));
    }

    #[test]
    fn session_env_has_display_and_applies_vars() {
        let empty = SessionEnv::default();
        assert!(!empty.has_display());
        let env = SessionEnv {
            xdg_runtime_dir: Some("/run/user/1000".into()),
            dbus_addr: Some("unix:path=/run/user/1000/bus".into()),
            wayland_display: Some("wayland-0".into()),
            display: Some(":0".into()),
            xauthority: Some("/run/user/1000/.mutter-Xwaylandauth.TEST".into()),
            ydotool_socket: Some("/run/user/1000/.ydotool_socket".into()),
        };
        assert!(env.has_display());
        let mut cmd = Command::new("true");
        env.apply_to(&mut cmd);
        let pairs: Vec<(String, String)> = cmd
            .get_envs()
            .filter_map(|(k, v)| Some((k.to_str()?.to_string(), v?.to_str()?.to_string())))
            .collect();
        assert!(pairs.contains(&("DISPLAY".into(), ":0".into())));
        assert!(pairs.contains(&("XAUTHORITY".into(), "/run/user/1000/.mutter-Xwaylandauth.TEST".into())));
        assert!(pairs.contains(&("DBUS_SESSION_BUS_ADDRESS".into(), "unix:path=/run/user/1000/bus".into())));
        assert!(pairs.contains(&("XDG_RUNTIME_DIR".into(), "/run/user/1000".into())));
        assert!(pairs.contains(&("WAYLAND_DISPLAY".into(), "wayland-0".into())));
        assert!(pairs.contains(&("YDOTOOL_SOCKET".into(), "/run/user/1000/.ydotool_socket".into())));
    }
}
