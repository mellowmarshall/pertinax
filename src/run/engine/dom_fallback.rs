use super::recover::{pick_web_window, screen_point_for};
use super::{Engine, Halt, StepErr, StepOk, halt};
use crate::browse::act::{self, Readback, Scope};
use crate::browse::activate::ElementViewportPos;
use crate::browse::overlay;
use crate::browse::snapshot::Snapshot;
use crate::dom::diff::{self, Outcome, SnapshotDiff};
use crate::grammar::step::{Expect, Step, Verb};
use crate::ledger::redact::{origin, strip_url};
use crate::browse::activate;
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
  window.__pertinaxDomFallbackEl = pick.el;
  return {
    text: pick.label.slice(0, 120),
    tag: pick.el.tagName.toLowerCase(),
    role: (pick.el.getAttribute('role') || '').toLowerCase(),
    ancestor: String(pick.anc || '').replace(/\s+/g, ' ').trim().slice(0, 120),
    pos: { vx: cx, vy: cy, vw: window.innerWidth || 0, vh: window.innerHeight || 0, w: r.width, h: r.height, outer_w: window.outerWidth || 0 }
  };
}"#;

const CLICK_DOM_FALLBACK_JS: &str = "(()=>{const e=window.__pertinaxDomFallbackEl;if(!e||!e.isConnected)return false;e.click();return true;})()";
const CLEAR_DOM_FALLBACK_JS: &str = "(()=>{window.__pertinaxDomFallbackEl=null;return true;})()";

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

const HIDDEN_DETAIL: &str = "Target is hidden inside a collapsed menu — expand it or navigate directly";
const HIDDEN_WAIT_MS: u64 = 350;

fn should_wait_hidden(msg: &str) -> bool {
    !msg.to_ascii_lowercase().contains("(waited ")
}

impl Engine<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn probe_click_or_fallback(
        &mut self,
        step: &Step,
        mode: crate::pick::gate::Mode,
        ref_id: Option<&str>,
        role: &str,
        before: &Snapshot,
        scoped: Option<&(Scope<'_>, Snapshot)>,
        truncated: bool,
        expect: &Expect,
        ctx: &mut StepCtx,
    ) -> Result<Option<crate::browse::activate::ClickProbe>, Result<StepOk, StepErr>> {
        if step.verb == Verb::Click && let Some(r) = ref_id {
            let mut check = crate::browse::activate::probe_checked(self.driver, &self.tab, r);
            if let crate::browse::activate::ProbeCheck::Hidden(ref msg) = check
                && should_wait_hidden(msg)
            {
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(HIDDEN_WAIT_MS);
                for _ in 0..2 {
                    if overlay::panel::is_stopped() {
                        return Err(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), None, None))));
                    }
                    let left = deadline.saturating_duration_since(std::time::Instant::now()).as_millis() as u64;
                    if left < 20 {
                        break;
                    }
                    let mutated = activate::wait_dom_mutation(self.driver, &self.tab, left);
                    if overlay::panel::is_stopped() {
                        return Err(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), None, None))));
                    }
                    check = crate::browse::activate::probe_checked(self.driver, &self.tab, r);
                    match &check {
                        crate::browse::activate::ProbeCheck::Hidden(next) if mutated && should_wait_hidden(next) => continue,
                        _ => break,
                    }
                }
            }
            return match check {
                crate::browse::activate::ProbeCheck::Ready(p) => Ok(Some(p)),
                crate::browse::activate::ProbeCheck::Hidden(msg) => {
                    if let Some(res) = self.try_query_click_fallback(step, mode, before, scoped, truncated, expect, ctx) {
                        return Err(res);
                    }
                    let h = Halt { page_text: Some(msg), ..Halt::new(Reason::ToolError, HIDDEN_DETAIL.to_string()) };
                    Err(Err(Box::new((Box::new(h), None, None))))
                }
                crate::browse::activate::ProbeCheck::None => Ok(None),
            };
        }
        Ok(crate::run::deliver::probe_for(self.driver, &self.tab, step.verb, ref_id, role))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn readback_err_or_fallback(
        &mut self,
        step: &Step,
        mode: crate::pick::gate::Mode,
        reason: Reason,
        rb: Readback,
        before: &Snapshot,
        scoped: Option<&(Scope<'_>, Snapshot)>,
        truncated: bool,
        expect: &Expect,
        ctx: &mut StepCtx,
    ) -> Result<StepOk, StepErr> {
        if reason == Reason::ToolError
            && let Some(res) = self.try_query_click_fallback(step, mode, before, scoped, truncated, expect, ctx)
        {
            return res;
        }
        self.last_filled_search = false;
        let page = rb.error.clone().or(rb.dialog.clone()).or(rb.challenge.clone());
        let detail = if reason == Reason::ToolError && page.as_deref().is_some_and(crate::browse::activate::is_hidden_error) {
            HIDDEN_DETAIL.to_string()
        } else {
            format!("browse readback: {}", reason.as_str())
        };
        Err(Box::new((Box::new(Halt { page_text: page, ..Halt::new(reason, detail) }), Some(rb), None)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_query_click_fallback(
        &mut self,
        step: &Step,
        mode: crate::pick::gate::Mode,
        before: &Snapshot,
        scoped: Option<&(Scope<'_>, Snapshot)>,
        truncated: bool,
        expect: &Expect,
        ctx: &mut StepCtx,
    ) -> Option<Result<StepOk, StepErr>> {
        if step.verb != Verb::Click || mode != crate::pick::gate::Mode::AutoAccept {
            return None;
        }
        let crate::grammar::step::TargetSpec::Query { text, within, .. } = step.target.as_ref()? else {
            return None;
        };
        self.try_dom_click_fallback(step, text, within.as_deref(), before, scoped, truncated, expect, ctx)
    }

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

        if overlay::panel::is_stopped() {
            if self.overlay {
                overlay::set_acting(self.driver, &self.tab, false);
            }
            clear_fallback_el(self.driver, &self.tab);
            return Some(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), None, None))));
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
            if overlay::panel::is_stopped() {
                if self.overlay {
                    overlay::set_acting(self.driver, &self.tab, false);
                }
                clear_fallback_el(self.driver, &self.tab);
                return Some(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), None, None))));
            }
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

        if !cfg!(test) {
            if overlay::panel::is_stopped() {
                clear_fallback_el(self.driver, &self.tab);
                return Some(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), Some(rb), None))));
            }
            activate::wait_dom_mutation(self.driver, &self.tab, 250);
            if overlay::panel::is_stopped() {
                clear_fallback_el(self.driver, &self.tab);
                return Some(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), Some(rb), None))));
            }
        }

        let res = self.observe_after_dom_fallback(step, before, scoped, truncated, before_url.as_deref(), before_held, expect, &mut rb);
        let (mut after, mut d, mut outcome) = match res {
            Ok(v) => v,
            Err(h) => {
                clear_fallback_el(self.driver, &self.tab);
                return Some(Err(Box::new((h, Some(rb), None))));
            }
        };

        if outcome == Outcome::NoEffect && used_pointer {
            if overlay::panel::is_stopped() {
                clear_fallback_el(self.driver, &self.tab);
                return Some(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), Some(rb), Some(d)))));
            }
            if click_fallback_el(self.driver, &self.tab) {
                rb.activation = Some("dom_text_fallback");
                if !cfg!(test) {
                    if overlay::panel::is_stopped() {
                        clear_fallback_el(self.driver, &self.tab);
                        return Some(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), Some(rb), Some(d)))));
                    }
                    activate::wait_dom_mutation(self.driver, &self.tab, 250);
                    if overlay::panel::is_stopped() {
                        clear_fallback_el(self.driver, &self.tab);
                        return Some(Err(Box::new((halt(Reason::UserStopped, "stopped by user"), Some(rb), Some(d)))));
                    }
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
mod tests;
