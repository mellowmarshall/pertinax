use super::act::Driver;
use super::client::{ClientError, ToolOutput};
use serde_json::{Value, json};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const NAVIGATE_TIMEOUT_MS: u64 = 12_000;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(12);
const POLL_STEP: Duration = Duration::from_millis(400);

pub fn navigate_with_auto_launch(d: &mut dyn Driver, mut args: Value) -> Result<ToolOutput, ClientError> {
    if args.get("timeout").is_none() {
        args["timeout"] = json!(NAVIGATE_TIMEOUT_MS);
    }
    let out = d.call("navigate", args.clone(), NAVIGATE_TIMEOUT_MS + 2_000)?;
    if out.is_error && is_browser_offline_error(&out.text) && ensure_chrome_connected(d) {
        return d.call("navigate", args, NAVIGATE_TIMEOUT_MS + 2_000);
    }
    Ok(out)
}

pub fn is_browser_offline_error(msg: &str) -> bool {
    let low = msg.to_ascii_lowercase();
    low.contains("paired-offline")
        || low.contains("is offline")
        || low.contains("no browser is connected")
        || low.contains("no connected browser")
}

fn find_chrome_bin() -> Option<&'static str> {
    ["/usr/bin/google-chrome-stable", "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"]
        .into_iter()
        .find(|p| Path::new(p).is_file())
}

fn browser_connected(d: &mut dyn Driver) -> bool {
    d.call("status", json!({}), 2_000)
        .ok()
        .filter(|o| !o.is_error)
        .and_then(|o| o.structured?.get("connected")?.as_bool())
        .unwrap_or(false)
}

fn spawn_chrome() -> bool {
    let Some(bin) = find_chrome_bin() else {
        return false;
    };
    let mut cmd = Command::new(bin);
    crate::desktop::session_env::discover().apply_to(&mut cmd);
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(unix)]
    unsafe {
        use std::os::unix::process::CommandExt;
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    match cmd.spawn() {
        Ok(mut child) => {
            std::thread::spawn(move || {
                let _ = child.wait();
            });
            true
        }
        Err(_) => false,
    }
}

pub fn ensure_chrome_connected(d: &mut dyn Driver) -> bool {
    if cfg!(test) || !crate::desktop::session_env::discover().has_display() {
        return false;
    }
    if browser_connected(d) {
        return true;
    }
    if !spawn_chrome() {
        return false;
    }
    let deadline = Instant::now() + CONNECT_TIMEOUT;
    while Instant::now() < deadline {
        std::thread::sleep(POLL_STEP);
        if browser_connected(d) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_offline_browser_errors() {
        assert!(is_browser_offline_error("Preferred browser \"chrome-logan-ms-7c56\" is offline."));
        assert!(is_browser_offline_error("pairingState: paired-offline"));
        assert!(is_browser_offline_error("No connected browser"));
        assert!(!is_browser_offline_error("Tab 123 is gone"));
        assert!(!is_browser_offline_error("Ref e5 is hidden"));
    }
}
