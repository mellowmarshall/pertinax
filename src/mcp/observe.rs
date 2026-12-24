use super::server::Server;
use crate::browse::act;
use crate::desktop::gnome::GnomeDesktop;
use crate::desktop::session_env;
use crate::ledger::redact::parse_origin;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::time::{Duration, Instant};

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
        let fg = args["foreground"].as_bool().unwrap_or_else(|| std::env::var("DOMSTEP_FOREGROUND").ok().as_deref() == Some("1"));
        let desktop_opt = fg.then(|| self.desktop.clone().or_else(GnomeDesktop::from_env)).flatten();
        let track_desktop = (fg && tab_arg.is_none()).then(|| desktop_opt.clone()).flatten();
        let before_chrome: HashSet<u64> = track_desktop
            .as_ref()
            .and_then(|d| d.list_windows().ok())
            .map(|ws| {
                ws.into_iter()
                    .filter(|w| w.app_name.to_ascii_lowercase().contains("chrome") || w.wm_class.to_ascii_lowercase().contains("chrome"))
                    .map(|w| w.window_id)
                    .collect()
            })
            .unwrap_or_default();
        let client = self.browse.as_mut().ok_or("browse unavailable")?;
        let tab = if let Some(t) = tab_arg {
            t.to_string()
        } else {
            let url = url_arg.ok_or("tab or url required")?;
            let allow = self.policy.clone().unwrap_or_default();
            let (t, _u) = act::open_tab_opts(client, url, &allow, fg)?;
            if let Some(d) = track_desktop {
                let deadline = Instant::now() + Duration::from_millis(2_000);
                while Instant::now() < deadline {
                    if let Ok(ws) = d.list_windows()
                        && let Some(w) = ws.into_iter().find(|w| {
                            !before_chrome.contains(&w.window_id)
                                && (w.app_name.to_ascii_lowercase().contains("chrome") || w.wm_class.to_ascii_lowercase().contains("chrome"))
                        })
                    {
                        self.last_web_window_id = Some(w.window_id);
                        d.maximize_window(w.window_id);
                        if crate::browse::overlay::panel::enabled() {
                            crate::browse::overlay::panel::set_target_window(w.window_id, Some([w.x, w.y, w.w, w.h]));
                        }
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(40));
                }
            }
            t
        };
        self.sync_and_check_stopped(Some(&tab), false)?;
        let client = self.browse.as_mut().ok_or("browse unavailable")?;
        let url = match act::current_url_result(client, &tab) {
            Ok(u) => u,
            Err(e)
                if session_env::is_extension_popup_err(&e)
                    && act::dismiss_extension_popup(client, &tab, desktop_opt.as_ref(), self.last_web_window_id, fg) =>
            {
                act::current_url_result(client, &tab)?
            }
            Err(e) => return Err(e),
        };
        if !parse_origin(&url).is_some_and(|o| o.is_web()) {
            return Err("refusing to snapshot non-web url".into());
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
                if out.is_error {
                    return Err(out.text);
                }
                Ok((crate::browse::snapshot::Snapshot::parse(&out.text), out.text))
            }
        };
        let (snap, raw) = match run_snap(client) {
            Ok(ok) => ok,
            Err(e) if session_env::is_extension_popup_err(&e) => {
                if act::dismiss_extension_popup(client, &tab, desktop_opt.as_ref(), self.last_web_window_id, fg) {
                    run_snap(client)?
                } else {
                    return Err(e);
                }
            }
            Err(e) => return Err(e),
        };
        let include_text = args["include_text"].as_bool().unwrap_or(false) || raw.contains("visible text block");
        let page_text = include_text
            .then(|| {
                client
                    .call("eval", json!({"tab": tab, "expression": "(document.body&&document.body.innerText||'').trim().slice(0,6000)"}), 3_000)
                    .ok()
                    .and_then(|o| (!o.is_error).then_some(o.structured)?.and_then(|s| s.get("value")?.as_str().map(String::from)))
            })
            .flatten();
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
