use super::recover::{pick_web_window, screen_point_for};
use super::{Engine, Halt, StepErr, StepOk, halt};
use crate::browse::act::{self, Readback, Scope};
use crate::browse::activate::ElementViewportPos;
use crate::browse::overlay;
use crate::browse::snapshot::Snapshot;
use crate::dom::diff::{self, Outcome, SnapshotDiff};
use crate::grammar::step::{Expect, Step, Verb};
use crate::ledger::redact::{origin, strip_url};
use crate::run::escalate::Reason;
use crate::run::report::StepCtx;
use crate::safety::confirm;
use serde::Deserialize;
use serde_json::json;

const FIND_DOM_CLICKABLE_JS: &str = r#"(_el, arg) => {
  const norm = (s) => String(s || '').replace(/\s+/g, ' ').trim().toLowerCase();
  const q = norm(arg && arg.query);
  const wq = norm(arg && arg.within);
  if (!q) return null;
  const maxContains = Math.max(q.length * 2 + 12, 48);
  const semanticSel = 'a,button,[role="button"],[role="link"],[role="menuitem"],[role="tab"],[role="option"],[onclick],[tabindex]:not([tabindex="-1"]),summary,label';
  const isSemantic = (el) => el.matches && el.matches('a,button,[role="button"],[role="link"],[role="menuitem"],[role="tab"],[role="option"],summary');
  const visible = (el, r, cs) => r && r.width >= 8 && r.height >= 8 && cs.visibility !== 'hidden' && cs.display !== 'none' && Number(cs.opacity || 1) > 0.01;
  const enabled = (el) => !el.disabled && el.getAttribute('aria-disabled') !== 'true' && !el.closest('[inert],[aria-hidden="true"]');
  const ancText = (el) => {
    const box = el.closest('dialog,form,fieldset,section,nav,main,article,[role="dialog"],[role="region"],[role="form"]');
    if (!box) return '';
    const hd = box.querySelector('h1,h2,h3,h4,legend');
    return String((box.getAttribute('aria-label') || '') + ' ' + (hd ? hd.textContent : '') + ' ' + (box.innerText || '')).slice(0, 600);
  };
  const labelOf = (el) => String(el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') || '').replace(/\s+/g, ' ').trim();
  const seen = new Set();
  const pool = [...document.querySelectorAll(semanticSel)];
  for (const el of document.querySelectorAll('div,span,li,p')) {
    if (pool.length > 1500) break;
    const r = el.getBoundingClientRect();
    if (r.width < 8 || r.height < 8 || r.width > window.innerWidth * 0.95 || r.height > 360) continue;
    const cs = getComputedStyle(el);
    if (cs.cursor === 'pointer') pool.push(el);
  }
  const hits = [];
  for (const el of pool) {
    if (seen.has(el)) continue;
    seen.add(el);
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    if (!visible(el, r, cs) || !enabled(el)) continue;
    const label = labelOf(el);
    const nl = norm(label);
    if (!nl) continue;
    const tier = nl === q ? 2 : (nl.includes(q) && nl.length <= maxContains ? 1 : 0);
    if (!tier) continue;
    const anc = ancText(el);
    if (wq && !norm(anc).includes(wq)) continue;
    hits.push({ el, tier, label, anc, sem: isSemantic(el), cx: r.left + r.width / 2, cy: r.top + r.height / 2 });
  }
  if (!hits.length) return null;
  const bestTier = Math.max(...hits.map((h) => h.tier));
  let top = hits.filter((h) => h.tier === bestTier);
  top = top.filter((h) => !top.some((o) => o !== h && ((h.el.contains(o.el) && (!h.sem || o.sem)) || (o.el.contains(h.el) && o.sem && !h.sem))));
  if (top.length > 1) {
    const first = top[0];
    const colocated = top.every((h) => Math.hypot(h.cx - first.cx, h.cy - first.cy) <= 12);
    if (!colocated) return null;
    top.sort((a, b) => Number(b.sem) - Number(a.sem));
  }
  const pick = top[0];
  pick.el.scrollIntoView({ block: 'center', inline: 'center' });
  const r = pick.el.getBoundingClientRect();
  const cs = getComputedStyle(pick.el);
  if (!visible(pick.el, r, cs)) return null;
  const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
  if (cx < 0 || cy < 0 || cx >= window.innerWidth || cy >= window.innerHeight) return null;
  const at = document.elementFromPoint(cx, cy);
  if (!at || (at !== pick.el && !pick.el.contains(at) && !at.contains(pick.el))) return null;
  window.__domstepDomFallbackEl = pick.el;
  return {
    text: pick.label.slice(0, 120),
    tag: pick.el.tagName.toLowerCase(),
    role: (pick.el.getAttribute('role') || '').toLowerCase(),
    ancestor: String(pick.anc || '').replace(/\s+/g, ' ').trim().slice(0, 120),
    pos: { vx: cx, vy: cy, vw: window.innerWidth || 0, vh: window.innerHeight || 0, w: r.width, h: r.height, outer_w: window.outerWidth || 0 }
  };
}"#;

const CLICK_DOM_FALLBACK_JS: &str = "(()=>{const e=window.__domstepDomFallbackEl;if(!e||!e.isConnected)return false;e.click();return true;})()";
const CLEAR_DOM_FALLBACK_JS: &str = "(()=>{window.__domstepDomFallbackEl=null;return true;})()";

#[derive(Debug, Clone, Deserialize)]
struct DomFallbackHit {
    text: String,
    tag: String,
    #[serde(default)]
    role: String,
    #[serde(default)]
    ancestor: String,
    pos: ElementViewportPos,
}

impl DomFallbackHit {
    fn role_or_tag(&self) -> &str {
        if !self.role.is_empty() {
            &self.role
        } else {
            &self.tag
        }
    }
}

fn sleep_interruptible_ms(ms: u64) -> bool {
    if overlay::panel::is_stopped() {
        return true;
    }
    let mut left = ms;
    while left > 0 {
        let slice = left.min(50);
        std::thread::sleep(std::time::Duration::from_millis(slice));
        if overlay::panel::is_stopped() {
            return true;
        }
        left -= slice;
    }
    false
}

fn clear_fallback_el(driver: &mut dyn act::Driver, tab: &str) {
    let _ = driver.call("eval", json!({"tab": tab, "expression": CLEAR_DOM_FALLBACK_JS}), 1_500);
}

fn click_fallback_el(driver: &mut dyn act::Driver, tab: &str) -> bool {
    driver
        .call("eval", json!({"tab": tab, "expression": CLICK_DOM_FALLBACK_JS}), 3_000)
        .ok()
        .filter(|o| !o.is_error)
        .and_then(|o| o.structured?.get("value")?.as_bool())
        .unwrap_or(false)
}

fn find_dom_clickable(driver: &mut dyn act::Driver, tab: &str, query: &str, within: Option<&str>) -> Option<DomFallbackHit> {
    let out = driver
        .call(
            "eval",
            json!({
                "tab": tab,
                "expression": FIND_DOM_CLICKABLE_JS,
                "arg": {"query": query, "within": within.unwrap_or_default()},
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
    serde_json::from_value(val).ok()
}

impl Engine<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_dom_click_fallback(
        &mut self,
        step: &Step,
        query: &str,
        within: Option<&str>,
        before: &Snapshot,
        scoped: Option<&(Scope<'_>, Snapshot)>,
        truncated: bool,
        expect: &Expect,
        ctx: &mut StepCtx,
    ) -> Option<Result<StepOk, StepErr>> {
        let hit = find_dom_clickable(self.driver, &self.tab, query, within)?;
        let ask = confirm::Ask { query: Some(query), within, key: None, explicit_ref: false, secret: false };
        let tgt = confirm::Target { name: &hit.text, role: hit.role_or_tag(), ancestor: &hit.ancestor, state: "" };
        let skip_confirm = self.full_auto && confirm::detect_human_gate(&hit.text).is_none() && confirm::detect_human_gate(query).is_none();
        if !step.confirmed
            && !skip_confirm
            && let Some(c) = confirm::check(Verb::Click, ask, Some(tgt))
        {
            clear_fallback_el(self.driver, &self.tab);
            ctx.confirm_source = Some(c.source);
            let h = Halt {
                confirm_source: Some(c.source),
                ..Halt::new(Reason::ConfirmRequired, format!("{} matched `{}`", c.source, c.term))
            };
            return Some(Err(Box::new((Box::new(h), None, None))));
        }

        let before_url = self.url.clone();
        let before_held = diff::expect_holds(expect, before, before_url.as_deref()) == Some(true);
        let mut used_pointer = false;
        let mut rb = Readback::default();

        let pointer_target = if self.foreground {
            self.desktop.clone().and_then(|desktop| {
                let wins = desktop.list_windows().ok()?;
                let win = pick_web_window(&wins, self.web_window_id)?;
                let (sx, sy) = screen_point_for(&win, hit.pos)?;
                if overlay::panel::covers_point(sx, sy) {
                    return None;
                }
                Some((desktop, win, sx, sy))
            })
        } else {
            None
        };

        if self.overlay {
            if let Some(t) = self.trail.as_mut() {
                t.llm_text = Some(if pointer_target.is_some() {
                    format!("Clicking \"{}\" via mouse", hit.text)
                } else {
                    format!("Clicking \"{}\"", hit.text)
                });
            }
            self.paint_current_trail(None, None);
            overlay::set_acting(self.driver, &self.tab, true);
        }

        if let Some((desktop, win, sx, sy)) = pointer_target {
            self.web_window_id = Some(win.window_id);
            let bounds = (win.x, win.y, win.w, win.h);
            if desktop.click_point(Some(win.window_id), sx, sy, Some(bounds)).is_ok() {
                used_pointer = true;
                rb.ok = true;
                rb.activation = Some("dom_pointer_fallback");
            }
        }
        if !used_pointer {
            if click_fallback_el(self.driver, &self.tab) {
                rb.ok = true;
                rb.activation = Some("dom_text_fallback");
            } else {
                if self.overlay {
                    overlay::set_acting(self.driver, &self.tab, false);
                }
                clear_fallback_el(self.driver, &self.tab);
                return None;
            }
        }
        if self.overlay {
            overlay::set_acting(self.driver, &self.tab, false);
        }

        if !cfg!(test) && sleep_interruptible_ms(120) {
            clear_fallback_el(self.driver, &self.tab);
            return Some(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), Some(rb), None))));
        }

        let res = self.observe_after_dom_fallback(step, before, scoped, truncated, before_url.as_deref(), before_held, expect, &mut rb);
        let (mut after, mut d, mut outcome) = match res {
            Ok(v) => v,
            Err(h) => {
                clear_fallback_el(self.driver, &self.tab);
                return Some(Err(Box::new((h, Some(rb), None))));
            }
        };

        if outcome == Outcome::NoEffect && used_pointer && click_fallback_el(self.driver, &self.tab) {
            rb.activation = Some("dom_text_fallback");
            if !cfg!(test) && sleep_interruptible_ms(120) {
                clear_fallback_el(self.driver, &self.tab);
                return Some(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), Some(rb), Some(d)))));
            }
            match self.observe_after_dom_fallback(step, before, scoped, truncated, before_url.as_deref(), before_held, expect, &mut rb) {
                Ok((a2, d2, o2)) => {
                    after = a2;
                    d = d2;
                    outcome = o2;
                }
                Err(h) => {
                    clear_fallback_el(self.driver, &self.tab);
                    return Some(Err(Box::new((h, Some(rb), Some(d)))));
                }
            }
        }

        let _ = after;
        clear_fallback_el(self.driver, &self.tab);
        match outcome {
            Outcome::Changed | Outcome::Confirmed => Some(Ok((outcome, None, Some(rb), Some(d)))),
            Outcome::NoEffect => Some(Err(Box::new((halt(Reason::NoEffect, "no dom, url or readback change"), Some(rb), Some(d))))),
            Outcome::Contradicted => Some(Err(Box::new((halt(Reason::Contradicted, "page changed but expectation failed"), Some(rb), Some(d))))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_after_dom_fallback(
        &mut self,
        step: &Step,
        before: &Snapshot,
        scoped: Option<&(Scope<'_>, Snapshot)>,
        truncated: bool,
        before_url: Option<&str>,
        before_held: bool,
        expect: &Expect,
        rb: &mut Readback,
    ) -> Result<(Snapshot, SnapshotDiff, Outcome), Box<Halt>> {
        self.refresh_url();
        let now = self.url.clone();
        if expect.url.is_none()
            && before_url.and_then(origin) != now.as_deref().and_then(origin)
            && !self.click_nav_allowed(step.verb, before_url, now.as_deref())
        {
            let to = now.as_deref().map(strip_url).unwrap_or_default();
            return Err(halt(Reason::UnexpectedNav, &format!("navigated to {to}")));
        }
        let (mut after, mut d) = self.observe(before, scoped, truncated, (before_url, now.as_deref()))?;
        rb.url = now.clone();
        rb.url_changed = d.url_changed;
        let mut outcome = diff::classify_with_before(step.verb, expect, before_held, &d, rb, &after, now.as_deref());
        if outcome == Outcome::NoEffect {
            self.settle_async_effect(step, before, scoped, truncated, before_url, before_held, rb, &mut after, &mut d, &mut outcome)?;
        }
        Ok((after, d, outcome))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::client::{ClientError, ToolOutput};
    use crate::dom::candidates::Candidate;
    use crate::grammar::step::Plan;
    use crate::handoff::packet::NoHint;
    use crate::pick::policy::Policy;
    use crate::pick::wire::{PickResponse, Picker};
    use serde_json::Value;

    struct EmptyPicker;
    impl Picker for EmptyPicker {
        fn pick(&mut self, _: &str, _: &[Candidate]) -> Result<PickResponse, String> {
            Ok(PickResponse { scores: vec![0.01], logits: vec![-4.0], abstention: Some(0.9), model: "mock".into(), latency_ms: Some(1.0) })
        }
        fn name(&self) -> String { "mock".into() }
    }

    struct AriaOmittedTab {
        clicked: bool,
        label: &'static str,
    }
    impl act::Driver for AriaOmittedTab {
        fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => Ok(ToolOutput {
                    text: if self.clicked { "- heading \"Find a Restaurant\" [level=1]\n".into() } else { "- heading \"Start your order\" [level=1]\n".into() },
                    structured: None,
                    is_error: false,
                }),
                "eval" if expr.contains("FIND_DOM_CLICKABLE") || expr.contains("elementFromPoint") => Ok(ToolOutput {
                    text: String::new(),
                    structured: Some(json!({"value": {
                        "text": self.label,
                        "tag": "a",
                        "role": "",
                        "ancestor": "Start your order",
                        "pos": {"vx": 1000.0, "vy": 550.0, "vw": 1600.0, "vh": 900.0, "w": 200.0, "h": 28.0, "outer_w": 1600.0}
                    }})),
                    is_error: false,
                }),
                "eval" if expr.contains("e.click()") => {
                    self.clicked = true;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false })
                }
                "eval" if expr.contains("location.href") => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": "https://order.littlecaesars.com/en-us/order/pickup/"})), is_error: false }),
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false }),
            }
        }
    }

    #[test]
    fn aria_omitted_anchor_clicks_via_dom_fallback() {
        let mut drv = AriaOmittedTab { clicked: false, label: "Change Restaurant" };
        let mut pk = EmptyPicker;
        let p: Plan = serde_json::from_value(json!({
            "tab": "1", "auto_accept": true, "allow_origins": ["*"],
            "steps": [{"verb": "click", "target": {"text": "Change Restaurant"}}]
        })).unwrap();
        let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
        assert_eq!((r.completed, r.halted_at), (1, None), "{r:?}");
        assert_eq!(r.steps[0].outcome, Some(Outcome::Changed));
        assert_eq!(r.steps[0].readback.as_ref().and_then(|rb| rb.activation), Some("dom_text_fallback"));
    }

    #[test]
    fn confirm_gated_dom_fallback_still_halts_when_unconfirmed() {
        let mut drv = AriaOmittedTab { clicked: false, label: "Place Order" };
        let mut pk = EmptyPicker;
        let p: Plan = serde_json::from_value(json!({
            "tab": "1", "auto_accept": true, "allow_origins": ["*"],
            "steps": [{"verb": "click", "target": {"text": "Place Order"}}]
        })).unwrap();
        let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
        assert_eq!(r.halted_at, Some(0));
        assert!(!drv.clicked);
        assert_eq!(r.steps[0].escalation.as_ref().map(|e| e.reason), Some(Reason::ConfirmRequired));
    }
}
