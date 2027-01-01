use crate::browse::act::{self, Driver};
use crate::browse::activate::ElementViewportPos;
use crate::browse::overlay::{Rect, spotlight};
use crate::desktop::gnome::GnomeDesktop;
use crate::run::engine::recover::{pick_web_window, screen_point_for};
use crate::stdio_rpc::strip_secrets;
use serde::Deserialize;
use serde_json::json;
use std::process::Stdio;
use std::time::{Duration, Instant};

const YDOTOOL_TIMEOUT: Duration = Duration::from_secs(3);

const FOCUS_DOM_JS: &str = r#"(_el, arg) => {
  const norm = (s) => String(s || '').replace(/\s+/g, ' ').trim().toLowerCase();
  const toks = (s) => norm(s).split(/[^a-z0-9]+/).filter(Boolean);
  const q = norm(arg && arg.query);
  const roleHint = norm(arg && arg.role_hint);
  const wq = norm(arg && arg.within);
  if (!q) return null;
  const qToks = toks(q);

  const isVis = (el) => {
    const r = el.getBoundingClientRect();
    if (!r || r.width < 6 || r.height < 6) return false;
    const cs = getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none' || Number(cs.opacity || 1) <= 0.01) return false;
    if (el.disabled || el.getAttribute('aria-disabled') === 'true' || el.closest('[inert],[aria-hidden="true"]')) return false;
    return true;
  };

  const labelOf = (el) => {
    const attrs = [
      el.getAttribute('aria-label'),
      el.getAttribute('title'),
      el.getAttribute('placeholder'),
      el.getAttribute('alt'),
      el.getAttribute('data-testid'),
      el.getAttribute('name'),
      (el.tagName === 'INPUT' && (el.type === 'submit' || el.type === 'button')) ? el.value : '',
    ].filter(Boolean);
    const txt = String(el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
    if (txt && txt.length <= 120) attrs.unshift(txt);
    return attrs.map((x) => String(x).replace(/\s+/g, ' ').trim()).filter(Boolean);
  };

  const ancSummary = (el) => {
    const box = el.closest('dialog,form,fieldset,section,nav,main,article,[role="dialog"],[role="region"],[role="form"]');
    if (!box) return '';
    const hd = box.querySelector('h1,h2,h3,h4,legend');
    const raw = (box.getAttribute('aria-label') || '') + ' ' + (hd ? hd.textContent : '') + ' ' + (box.innerText || '').slice(0, 240);
    return String(raw).replace(/\s+/g, ' ').trim().slice(0, 200);
  };

  const interactiveSel = 'a,button,input,textarea,select,summary,[role="button"],[role="link"],[role="tab"],[role="menuitem"],[role="option"],[role="checkbox"],[role="radio"],[role="switch"],[role="textbox"],[role="searchbox"],[role="combobox"],[onclick],[tabindex]:not([tabindex="-1"]),[contenteditable="true"]';
  const isInteractive = (el) => el.matches && el.matches(interactiveSel);
  const effectiveRole = (el) => {
    const r = (el.getAttribute('role') || '').trim().toLowerCase();
    if (r) return r;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'button') return 'button';
    if (tag === 'select') return 'combobox';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'input') {
      const t = (el.type || '').toLowerCase();
      if (t === 'checkbox') return 'checkbox';
      if (t === 'radio') return 'radio';
      if (t === 'button' || t === 'submit' || t === 'reset') return 'button';
      if (t === 'password') return 'password';
      return 'textbox';
    }
    return tag;
  };
  const roleMatches = (el, hint) => {
    if (!hint) return false;
    const r = effectiveRole(el);
    if (r === hint) return true;
    if (hint === 'textbox' || hint === 'searchbox') return r === 'textbox' || el.isContentEditable;
    return el.tagName.toLowerCase() === hint;
  };

  const candidates = [];
  const seen = new Set();
  const addPool = (nodes) => {
    for (const el of nodes) {
      if (seen.size >= 2500) break;
      if (seen.has(el)) continue;
      seen.add(el);
      candidates.push(el);
    }
  };
  addPool(document.querySelectorAll(interactiveSel));
  addPool(document.querySelectorAll('[aria-label],[title],[data-testid],label,div,span,li,p,svg'));

  const hits = [];
  for (const el of candidates) {
    if (!isVis(el)) continue;
    const labels = labelOf(el);
    if (!labels.length) continue;
    let bestScore = 0;
    let bestLabel = labels[0];
    for (const rawLbl of labels) {
      const nl = norm(rawLbl);
      if (!nl || nl.length > 140) continue;
      let sc = 0;
      if (nl === q) sc = 4.0;
      else if (qToks.length && qToks.every((t) => toks(nl).includes(t)) && nl.length <= Math.max(q.length * 2 + 12, 48)) sc = 3.2;
      else if (nl.startsWith(q) && nl.length <= Math.max(q.length * 2 + 12, 48)) sc = 2.6;
      else if (nl.includes(q) && nl.length <= Math.max(q.length * 2 + 20, 60)) sc = 2.0;
      if (sc > bestScore) {
        bestScore = sc;
        bestLabel = rawLbl;
      }
    }
    if (bestScore <= 0) continue;
    const targetEl = (!isInteractive(el) && el.closest(interactiveSel)) ? el.closest(interactiveSel) : el;
    if (!isVis(targetEl)) continue;
    const anc = ancSummary(targetEl);
    if (wq && !norm(anc).includes(wq)) continue;
    let score = bestScore;
    if (isInteractive(targetEl)) score += 0.6;
    if (roleMatches(targetEl, roleHint)) score += 0.5;
    const cs = getComputedStyle(targetEl);
    if (cs.cursor === 'pointer') score += 0.25;
    const r = targetEl.getBoundingClientRect();
    const areaPenalty = Math.min(0.4, (r.width * r.height) / (window.innerWidth * window.innerHeight || 1));
    score -= areaPenalty;
    hits.push({ el: targetEl, score, label: bestLabel.slice(0, 120), anc });
  }

  if (!hits.length) return null;
  const dedup = new Map();
  for (const h of hits) {
    const prev = dedup.get(h.el);
    if (!prev || h.score > prev.score) dedup.set(h.el, h);
  }
  const ranked = [...dedup.values()].sort((a, b) => b.score - a.score);
  const pick = ranked[0];
  const el = pick.el;
  el.scrollIntoView({ block: 'center', inline: 'center' });
  const nativeEnter = el.matches('a[href],button,input:not([type="checkbox"]):not([type="radio"]),select,summary');
  if (!el.hasAttribute('tabindex') && !nativeEnter && !el.matches('input,textarea,[contenteditable="true"]')) {
    el.setAttribute('tabindex', '-1');
  }
  try { el.focus({ preventScroll: true }); } catch (_e) {}
  window.__pertinaxVoiceFocusEl = el;
  const r = el.getBoundingClientRect();
  return {
    text: pick.label,
    tag: el.tagName.toLowerCase(),
    role: effectiveRole(el),
    ancestor: pick.anc,
    native_enter: nativeEnter,
    match_count: ranked.length,
    rect: { x: r.left, y: r.top, w: r.width, h: r.height },
    pos: {
      vx: r.left + r.width / 2,
      vy: r.top + r.height / 2,
      vw: window.innerWidth || 0,
      vh: window.innerHeight || 0,
      w: r.width,
      h: r.height,
      outer_w: window.outerWidth || 0
    }
  };
}"#;

const ACTIVATE_CLICK_JS: &str = r#"() => {
  const el = window.__pertinaxVoiceFocusEl || document.activeElement;
  window.__pertinaxVoiceFocusEl = null;
  if (!el || !el.isConnected || el === document.body || el === document.documentElement) return false;
  try { el.focus({ preventScroll: true }); } catch (_e) {}
  if (typeof el.click === 'function') {
    el.click();
    return true;
  }
  return false;
}"#;

const CLEAR_FOCUS_JS: &str = r#"() => {
  window.__pertinaxVoiceFocusEl = null;
  return true;
}"#;

#[derive(Debug, Clone, Deserialize)]
pub struct FocusRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FocusHit {
    pub text: String,
    #[serde(default)]
    pub tag: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub ancestor: String,
    #[serde(default)]
    pub native_enter: bool,
    pub match_count: usize,
    pub rect: FocusRect,
    pub pos: ElementViewportPos,
}

pub fn find_and_focus(
    driver: &mut dyn Driver,
    tab: &str,
    query: &str,
    role_hint: Option<&str>,
    within: Option<&str>,
) -> Option<FocusHit> {
    let out = driver
        .call(
            "eval",
            json!({
                "tab": tab,
                "expression": FOCUS_DOM_JS,
                "arg": {
                    "query": query,
                    "role_hint": role_hint.unwrap_or_default(),
                    "within": within.unwrap_or_default()
                },
                "timeout": 2_000
            }),
            3_500,
        )
        .ok()?;
    if out.is_error {
        return None;
    }
    let val = out.structured?.get("value")?.clone();
    if val.is_null() {
        return None;
    }
    let hit: FocusHit = serde_json::from_value(val).ok()?;
    spotlight::paint_spotlight(
        driver,
        tab,
        &Rect { x: hit.rect.x, y: hit.rect.y, w: hit.rect.w, h: hit.rect.h },
        "active",
        true,
    );
    Some(hit)
}

pub fn clear_focus_state(driver: &mut dyn Driver, tab: &str) {
    if tab.is_empty() {
        return;
    }
    let _ = driver.call("eval", json!({"tab": tab, "expression": CLEAR_FOCUS_JS, "timeout": 350}), 1_000);
    spotlight::clear_spotlight(driver, tab);
}

pub fn press_enter_on_focused(driver: &mut dyn Driver, tab: &str, native_enter: bool) -> bool {
    let ok = if native_enter {
        let before = act::current_url(driver, tab);
        let rb = act::press_key(driver, tab, "Enter", 3_000, before.as_deref());
        let _ = driver.call("eval", json!({"tab": tab, "expression": CLEAR_FOCUS_JS, "timeout": 350}), 1_000);
        rb.ok
    } else {
        driver
            .call("eval", json!({"tab": tab, "expression": ACTIVATE_CLICK_JS, "timeout": 2_000}), 3_000)
            .ok()
            .filter(|o| !o.is_error)
            .and_then(|o| o.structured?.get("value")?.as_bool())
            .unwrap_or(false)
    };
    spotlight::clear_spotlight(driver, tab);
    ok
}

pub fn mouse_click_dom_hit(
    desktop: &GnomeDesktop,
    web_window_id: Option<u64>,
    hit: &FocusHit,
    button: &str,
    count: u32,
) -> Result<(), String> {
    let wins = desktop.list_windows()?;
    let win = pick_web_window(&wins, web_window_id).ok_or("no active browser window for mouse click")?;
    let (sx, sy) = screen_point_for(&win, hit.pos).ok_or("target outside visible browser viewport")?;
    let bounds = (win.x, win.y, win.w, win.h);
    desktop
        .click_point_opts(Some(win.window_id), sx, sy, button, count, Some(bounds))
        .map(|_| ())
}

pub fn mouse_click_current_cursor(double: bool, right: bool) -> Result<(), String> {
    let code = if right { "0xC1" } else { "0xC0" };
    let mut cmd = std::process::Command::new("ydotool");
    cmd.arg("click")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    strip_secrets(&mut cmd);
    if double {
        cmd.args(["--repeat", "2", "--next-delay", "60"]);
    }
    cmd.arg(code);
    if std::env::var_os("YDOTOOL_SOCKET").is_none()
        && let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR")
    {
        cmd.env("YDOTOOL_SOCKET", std::path::PathBuf::from(dir).join(".ydotool_socket"));
    }
    let mut child = cmd.spawn().map_err(|e| format!("ydotool click failed: {e}"))?;
    let deadline = Instant::now() + YDOTOOL_TIMEOUT;
    loop {
        if let Some(status) = child.try_wait().map_err(|e| format!("ydotool wait failed: {e}"))? {
            return if status.success() {
                Ok(())
            } else {
                Err(format!("ydotool click exited with {status}"))
            };
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err("ydotool click timed out".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}
