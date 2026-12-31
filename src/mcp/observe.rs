use super::server::Server;
use crate::browse::act;
use crate::desktop::gnome::GnomeDesktop;
use crate::desktop::{login_popup, session_env};
use crate::ledger::redact::parse_origin;
use serde_json::{Value, json};
use std::collections::HashSet;

fn handle_observe_popup(
    client: &mut crate::browse::client::BrowseClient,
    tab: &str,
    desktop_opt: Option<&GnomeDesktop>,
    web_window_id: Option<u64>,
    known_url: Option<&str>,
    foreground: bool,
    original_err: String,
) -> Result<(), String> {
    if !foreground {
        return if act::popup_guard::dismiss_extension_popup(client, tab, None, None, false) {
            Ok(())
        } else {
            Err(original_err)
        };
    }
    let mut full_auto = false;
    match login_popup::handle_popup(
        client,
        tab,
        desktop_opt,
        web_window_id,
        known_url,
        None,
        true,
        false,
        &mut full_auto,
    ) {
        login_popup::PopupOutcome::Dismissed => Ok(()),
        login_popup::PopupOutcome::CredentialSelected => {
            Err("password manager credential was selected; re-observe to continue".into())
        }
        login_popup::PopupOutcome::Stopped => Err("stopped by user".into()),
        login_popup::PopupOutcome::Handoff(_, msg) => Err(msg),
        login_popup::PopupOutcome::NotHandled => Err(original_err),
    }
}

impl Server {
    pub(super) fn computer_observe(&mut self, args: &Value) -> Result<Value, String> {
        let tab_arg = args["tab"].as_str().map(str::trim).filter(|s| !s.is_empty());
        let url_arg = args["url"].as_str().map(str::trim).filter(|s| !s.is_empty());
        self.sync_and_check_stopped(tab_arg, false)?;
        let steer = self.check_panel_pause_or_steer(tab_arg)?;
        if tab_arg.is_some() || url_arg.is_some() {
            if tab_arg.is_none() && url_arg.is_some() {
                self.begin_new_session(true, None);
            }
            let mut out = self.web_observe(args, tab_arg, url_arg)?;
            super::guard::attach_steer(&mut out, steer);
            return Ok(out);
        }
        let desktop = self.desktop.clone().or_else(GnomeDesktop::from_env).ok_or("desktop backend unavailable")?;
        let windows = desktop.list_windows()?;
        let snapshot = if let Some(app) = args["app"].as_str().filter(|s| !s.trim().is_empty()) {
            let win = desktop.find_window(app)?.ok_or_else(|| format!("no window matching `{app}`"))?;
            let snap = desktop.snapshot_window(&win)?;
            Some(json!({
                "window": snap.window,
                "snapshot_id": snap.snapshot_id,
                "truncated": snap.truncated,
                "candidates": snap.candidates.iter().map(|c| json!({"id": c.id, "role": c.role, "name": c.name, "ancestor": c.ancestor, "state": c.state})).collect::<Vec<_>>()
            }))
        } else {
            None
        };
        let mut out = json!({"windows": windows, "snapshot": snapshot});
        super::guard::attach_steer(&mut out, steer);
        Ok(out)
    }

    fn web_observe(&mut self, args: &Value, tab_arg: Option<&str>, url_arg: Option<&str>) -> Result<Value, String> {
        self.ensure_client()?;
        let fg = crate::browse::overlay::prefs::effective_foreground(args["foreground"].as_bool());
        let desktop_opt = fg.then(|| self.desktop.clone().or_else(GnomeDesktop::from_env)).flatten();
        let track_desktop = (fg && tab_arg.is_none()).then(|| desktop_opt.clone()).flatten();
        let before_chrome: HashSet<u64> = track_desktop
            .as_ref()
            .and_then(|d| d.list_windows().ok())
            .map(|ws| {
                ws.into_iter()
                    .filter(crate::desktop::gnome::is_chrome_window)
                    .map(|w| w.window_id)
                    .collect()
            })
            .unwrap_or_default();
        let client = self.browse.as_mut().ok_or("browse unavailable")?;
        let include_snapshot = args["include_snapshot"].as_bool().unwrap_or(true);
        let new_tab = args["new_tab"].as_bool().unwrap_or(false);
        let reuse_read_tab = !new_tab && !fg && tab_arg.is_none() && url_arg.is_some();
        let tab = if let Some(t) = tab_arg {
            let t = t.to_string();
            if let Some(url) = url_arg {
                act::tabs::navigate_tab(client, &t, url)?;
            }
            if fg {
                self.focus_web_tab(&t, fg, desktop_opt.as_ref());
            }
            t
        } else {
            let url = url_arg.ok_or("tab or url required")?;
            let reused = if reuse_read_tab
                && let Some(prev) = self.last_read_tab.clone()
            {
                match act::tabs::navigate_tab(client, &prev, url) {
                    Ok(_) => Some(prev),
                    Err(e) if is_stale_tab_error(&e) => {
                        self.last_read_tab = None;
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
            if let Some(t) = reused {
                t
            } else {
                let allow = self.policy.clone().unwrap_or_default();
                let had_group = fg && act::tabs::has_group_tab(client, "pertinax");
                let watcher = (!had_group)
                    .then(|| track_desktop.as_ref().map(|d| d.watch_maximize_new_chrome(before_chrome.clone())))
                    .flatten();
                let opened = act::tabs::open_tab_opts(client, url, &allow, fg);
                let watched = watcher.and_then(|w| w.finish());
                let (t, _u) = opened?;
                if reuse_read_tab {
                    self.last_read_tab = Some(t.clone());
                }
                self.owned_tabs.insert(t.clone());
                if let Some(d) = track_desktop {
                    let win = watched.or_else(|| {
                        let title = act::tabs::tab_title(client, &t);
                        d.find_web_window(&before_chrome, self.last_web_window_id, title.as_deref(), !had_group)
                            .map(|found| d.maximize_window(found.window_id).unwrap_or(found))
                    });
                    if let Some(w) = win {
                        self.last_web_window_id = Some(w.window_id);
                        if crate::browse::overlay::panel::enabled() {
                            crate::browse::overlay::panel::set_target_window(w.window_id, Some([w.x, w.y, w.w, w.h]));
                        }
                    }
                }
                t
            }
        };
        self.sync_and_check_stopped(Some(&tab), false)?;
        let client = self.browse.as_mut().ok_or("browse unavailable")?;
        let url = match act::current_url_result(client, &tab) {
            Ok(u) => u,
            Err(e) if session_env::is_extension_popup_err(&e) => {
                handle_observe_popup(client, &tab, desktop_opt.as_ref(), self.last_web_window_id, None, fg, e)?;
                act::current_url_result(client, &tab)?
            }
            Err(e) => return Err(e),
        };
        if !parse_origin(&url).is_some_and(|o| o.is_web()) {
            return Err("refusing to snapshot non-web url".into());
        }
        if !include_snapshot {
            let page_text = act::probe::page_text(client, &tab);
            return Ok(json!({
                "tab": tab,
                "url": url,
                "page_text": page_text,
            }));
        }
        let compact = args["compact"].as_bool().unwrap_or(true);
        let within = args["within"].as_str().map(str::trim).filter(|s| !s.is_empty()).unwrap_or("body");
        let run_snap = |cli: &mut crate::browse::client::BrowseClient| -> Result<(crate::browse::snapshot::Snapshot, String), String> {
            if compact && within == "body" {
                act::snapshot(cli, &tab)
            } else {
                let out = cli
                    .call("snapshot", json!({"tab": tab, "within": within, "compact": compact, "maxItems": 200}), 10_000)
                    .map_err(|e| e.to_string())?;
                if let Some(e) = act::popup_guard::blocked_ui_err(&out) {
                    return Err(e);
                }
                if out.is_error {
                    return Err(out.text);
                }
                Ok((crate::browse::snapshot::Snapshot::parse(&out.text), out.text))
            }
        };
        let (snap, raw) = match run_snap(client) {
            Ok(ok) => ok,
            Err(e) if session_env::is_extension_popup_err(&e) => {
                handle_observe_popup(client, &tab, desktop_opt.as_ref(), self.last_web_window_id, Some(&url), fg, e)?;
                run_snap(client)?
            }
            Err(e) => return Err(e),
        };
        let include_text = args["include_text"].as_bool().unwrap_or(false) || raw.contains("visible text block");
        let page_text = include_text.then(|| act::probe::page_text(client, &tab)).flatten();
        let extra_clickables: Vec<String> = client
            .call("eval", json!({"tab": tab, "expression": EXTRA_CLICKABLES_JS}), 2_500)
            .ok()
            .and_then(|o| (!o.is_error).then_some(o.structured)?.and_then(|s| s.get("value")?.as_array().cloned()))
            .map(|arr| {
                let raw_low = raw.to_ascii_lowercase();
                arr.into_iter()
                    .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                    .filter(|s| s.len() >= 2 && !raw_low.contains(&s.to_ascii_lowercase()))
                    .take(25)
                    .collect()
            })
            .unwrap_or_default();
        let mut resp = json!({
            "tab": tab,
            "url": url,
            "snapshot": raw,
            "page_text": page_text,
            "interactive_count": snap.interactive_count(),
            "truncated": act::truncated(&raw),
            "has_collapsed": act::has_collapsed(&raw),
        });
        if !extra_clickables.is_empty() {
            resp["extra_clickables"] = json!(extra_clickables);
        }
        Ok(resp)
    }
}

const EXTRA_CLICKABLES_JS: &str = r#"(()=>{
  const out=[], seen=new Set();
  const els=[...document.querySelectorAll('a:not([href]),[onclick],[tabindex="0"],[style*="cursor"]')];
  for(const el of els){
    if(out.length>=40)break;
    const r=el.getBoundingClientRect();
    if(r.width<8||r.height<8||el.disabled||el.getAttribute('aria-disabled')==='true')continue;
    const cs=getComputedStyle(el);
    if(cs.visibility==='hidden'||cs.display==='none'||Number(cs.opacity||1)<=0.01)continue;
    if(el.matches('a:not([href]),[tabindex="0"]')&&cs.cursor!=='pointer')continue;
    const t=String(el.innerText||el.getAttribute('aria-label')||'').replace(/\s+/g,' ').trim();
    if(t.length<2||t.length>60)continue;
    const k=t.toLowerCase();
    if(seen.has(k))continue;
    seen.add(k); out.push(t);
  }
  return out;
})()"#;

fn is_stale_tab_error(msg: &str) -> bool {
    let low = msg.to_ascii_lowercase();
    low.contains("no tab")
        || low.contains("tab not found")
        || low.contains("closed")
        || low.contains("no longer")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_tab_error_distinguishes_gone_tab_from_offline_or_timeout() {
        assert!(is_stale_tab_error("No tab 123"));
        assert!(is_stale_tab_error("Tab not found"));
        assert!(is_stale_tab_error("Tab was closed"));
        assert!(is_stale_tab_error("Target no longer exists"));
        assert!(!is_stale_tab_error("Preferred browser is offline"));
        assert!(!is_stale_tab_error("Timed out after 12000ms"));
    }
}
