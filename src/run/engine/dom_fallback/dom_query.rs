use crate::browse::act;
use crate::browse::activate::ElementViewportPos;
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

const CLICK_DOM_FALLBACK_JS: &str =
    "(()=>{const e=window.__pertinaxDomFallbackEl;if(!e||!e.isConnected)return false;e.click();return true;})()";
const CLEAR_DOM_FALLBACK_JS: &str =
    "(()=>{window.__pertinaxDomFallbackEl=null;return true;})()";

#[derive(Debug, Clone, Deserialize)]
pub(super) struct DomFallbackHit {
    pub(super) text: String,
    tag: String,
    #[serde(default)]
    role: String,
    #[serde(default)]
    pub(super) ancestor: String,
    pub(super) pos: ElementViewportPos,
}

impl DomFallbackHit {
    pub(super) fn role_or_tag(&self) -> &str {
        if !self.role.is_empty() {
            &self.role
        } else {
            &self.tag
        }
    }
}

pub(super) fn clear_fallback_el(driver: &mut dyn act::Driver, tab: &str) {
    let _ = driver.call(
        "eval",
        json!({"tab": tab, "expression": CLEAR_DOM_FALLBACK_JS}),
        1_500,
    );
}

pub(super) fn click_fallback_el(driver: &mut dyn act::Driver, tab: &str) -> bool {
    driver
        .call(
            "eval",
            json!({"tab": tab, "expression": CLICK_DOM_FALLBACK_JS}),
            3_000,
        )
        .ok()
        .filter(|o| !o.is_error)
        .and_then(|o| o.structured?.get("value")?.as_bool())
        .unwrap_or(false)
}

pub(super) fn find_dom_clickable(
    driver: &mut dyn act::Driver,
    tab: &str,
    query: &str,
    within: Option<&str>,
) -> Option<DomFallbackHit> {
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
