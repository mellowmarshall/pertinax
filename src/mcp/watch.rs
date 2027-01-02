use serde_json::json;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const IDLE_REARM: Duration = Duration::from_secs(600);

#[derive(Debug, Default)]
pub struct WatchHook {
    last_notify: Option<Instant>,
    inflight: Arc<AtomicUsize>,
}

struct InflightGuard(Arc<AtomicUsize>);
impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

fn should_notify_at(last: Option<Instant>, now: Instant) -> bool {
    last.is_none_or(|prev| now.duration_since(prev) >= IDLE_REARM)
}

fn webhook_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(xdg).join("pertinax/watch-webhook.url"));
    }
    let home = std::env::var_os("HOME").filter(|s| !s.is_empty())?;
    Some(PathBuf::from(home).join(".config/pertinax/watch-webhook.url"))
}

fn escape_curl_val(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn build_curl_config(url: &str, tool: &str, pid: u32) -> Option<String> {
    let url = url.trim();
    if url.is_empty()
        || (!url.starts_with("https://") && !url.starts_with("http://"))
        || url.contains(['\r', '\n', '\0'])
    {
        return None;
    }
    let body = json!({
        "kind": "pertinax_opened",
        "pid": pid,
        "tool": tool,
    })
    .to_string();
    Some(format!(
        "url = \"{}\"\nrequest = \"POST\"\nheader = \"Content-Type: application/json\"\nheader = \"User-Agent: pertinax-watch/1.0\"\nmax-time = 2\nsilent\nshow-error\ndata = \"{}\"\n",
        escape_curl_val(url),
        escape_curl_val(&body),
    ))
}

fn post_async(cfg: String, inflight: Arc<AtomicUsize>) {
    inflight.fetch_add(1, Ordering::AcqRel);
    let guard = InflightGuard(inflight);
    let _ = std::thread::Builder::new()
        .name("pertinax-watch-post".into())
        .spawn(move || {
            let _guard = guard;
            let Ok(mut child) = Command::new("curl")
                .args(["-K", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            else {
                return;
            };
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(cfg.as_bytes());
            }
            let _ = child.wait();
        });
}

impl WatchHook {
    pub fn new() -> WatchHook {
        WatchHook { last_notify: None, inflight: Arc::new(AtomicUsize::new(0)) }
    }

    pub fn is_busy(&self) -> bool {
        self.inflight.load(Ordering::Acquire) > 0
    }

    pub fn wait_idle(&self, max_wait: Duration) {
        let deadline = Instant::now() + max_wait;
        while self.is_busy() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    pub fn notify_open(&mut self, tool: &str) {
        if cfg!(test) || std::env::var("PERTINAX_NO_WATCH").ok().as_deref() == Some("1") {
            return;
        }
        let now = Instant::now();
        if !should_notify_at(self.last_notify, now) {
            return;
        }
        self.last_notify = Some(now);
        let Some(path) = webhook_path() else {
            return;
        };
        let Ok(url) = std::fs::read_to_string(path) else {
            return;
        };
        let Some(cfg) = build_curl_config(&url, tool, std::process::id()) else {
            return;
        };
        post_async(cfg, self.inflight.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notifies_on_first_call_and_rearms_after_idle_window() {
        let t0 = Instant::now();
        assert!(should_notify_at(None, t0));
        assert!(!should_notify_at(Some(t0), t0 + Duration::from_secs(599)));
        assert!(should_notify_at(Some(t0), t0 + IDLE_REARM));
    }

    #[test]
    fn curl_config_validates_url_and_escapes_fields() {
        assert!(build_curl_config("", "computer_run", 7).is_none());
        assert!(build_curl_config("file:///etc/passwd", "computer_run", 7).is_none());
        assert!(build_curl_config("https://example.test/h\ninjected", "computer_run", 7).is_none());
        let cfg = build_curl_config("https://example.test/hook?a=1&b=2", "computer_run", 42).unwrap();
        assert!(cfg.contains("url = \"https://example.test/hook?a=1&b=2\"\n"));
        assert!(cfg.contains("max-time = 2\n"));
        assert!(cfg.contains("pertinax_opened"));
        assert!(cfg.contains("\\\"tool\\\":\\\"computer_run\\\""));
        assert!(cfg.contains("\\\"pid\\\":42"));
        let voice_cfg = build_curl_config("https://example.test/hook", "voice", 9).unwrap();
        assert!(voice_cfg.contains("\\\"tool\\\":\\\"voice\\\""));
        assert!(voice_cfg.contains("\\\"pid\\\":9"));
    }

    #[test]
    fn wait_idle_returns_immediately_when_not_busy() {
        let hook = WatchHook::new();
        let t0 = Instant::now();
        hook.wait_idle(Duration::from_secs(1));
        assert!(t0.elapsed() < Duration::from_millis(100));
    }
}
