use super::focus_dom::{FocusHit, clear_focus_state};
use crate::browse::act::Driver;
use crate::browse::overlay::{Rect, panel, spotlight};
use crate::grammar::step::Verb;
use crate::mcp::signal::term_requested;
use crate::safety::confirm;
use std::time::{Duration, Instant};

pub fn dom_hit_confirm_reason(verb: Verb, query: &str, within: Option<&str>, hit: &FocusHit) -> Option<(String, bool)> {
    if let Some(term) = confirm::detect_human_gate(query)
        .or_else(|| within.and_then(confirm::detect_human_gate))
        .or_else(|| confirm::detect_human_gate(&hit.text))
        .or_else(|| confirm::detect_human_gate(&hit.ancestor))
    {
        return Some((term, true));
    }
    let role = if hit.role.is_empty() { hit.tag.as_str() } else { hit.role.as_str() };
    let ask = confirm::Ask { query: Some(query), within, key: None, secret: false, explicit_ref: false };
    let target = confirm::Target { role, name: &hit.text, ancestor: &hit.ancestor, state: "" };
    let res = confirm::check(verb, ask, Some(target))?;
    let human_gate = confirm::detect_human_gate(&res.term).is_some();
    Some((res.term, human_gate))
}

pub fn approve_dom_hit(
    driver: Option<&mut dyn Driver>,
    use_panel: bool,
    verb: Verb,
    tab: &str,
    query: &str,
    within: Option<&str>,
    hit: &FocusHit,
) -> Result<(), String> {
    let Some((term, human_gate)) = dom_hit_confirm_reason(verb, query, within, hit) else {
        return Ok(());
    };
    if human_gate {
        if let Some(d) = driver {
            clear_focus_state(d, tab);
        }
        return Err(format!("Human verification required ({term}) for \"{}\"", hit.text));
    }
    if crate::browse::overlay::prefs::load().full_auto {
        return Ok(());
    }
    if !use_panel || !panel::enabled() {
        if let Some(d) = driver {
            clear_focus_state(d, tab);
        }
        return Err(format!("Confirmation required ({term}) for \"{}\"", hit.text));
    }
    if let Some(d) = driver {
        spotlight::paint_spotlight(
            d,
            tab,
            &Rect { x: hit.rect.x, y: hit.rect.y, w: hit.rect.w, h: hit.rect.h },
            "confirm",
            false,
        );
        let label = format!("{} \"{}\"", verb.as_str(), hit.text);
        let detail = format!("Confirm action ({term})?");
        if !panel::prompt_confirm(&label, &detail) {
            clear_focus_state(d, tab);
            return Err(format!("Confirmation required ({term}) for \"{}\"", hit.text));
        }
        let deadline = Instant::now() + Duration::from_secs(120);
        let mut decided = false;
        while Instant::now() < deadline {
            if term_requested() {
                break;
            }
            if let Some(p) = panel::peek() {
                if p.full_auto == Some(true) {
                    let _ = panel::clear_pause(Some("Switched to Full Auto"));
                    return Ok(());
                }
                if p.stopped || p.steer.is_some() {
                    decided = true;
                    break;
                }
                if let Some(allow) = p.confirm_decision {
                    let _ = panel::poll_consume_confirm();
                    if allow {
                        return Ok(());
                    }
                    decided = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        if !decided {
            let _ = panel::clear_pause(Some("Confirmation timed out"));
        }
        clear_focus_state(d, tab);
    }
    Err(format!("Declined ({term}) for \"{}\"", hit.text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::activate::ElementViewportPos;
    use crate::voice::focus_dom::FocusRect;

    fn hit(text: &str, role: &str, ancestor: &str) -> FocusHit {
        FocusHit {
            text: text.into(),
            tag: role.into(),
            role: role.into(),
            ancestor: ancestor.into(),
            native_enter: true,
            match_count: 1,
            rect: FocusRect { x: 10.0, y: 10.0, w: 80.0, h: 30.0 },
            pos: ElementViewportPos { vx: 50.0, vy: 25.0, vw: 1280.0, vh: 800.0, w: 80.0, h: 30.0, outer_w: 1280.0 },
        }
    }

    #[test]
    fn dom_hit_confirm_gate_catches_destructive_and_human_gate_controls() {
        assert!(dom_hit_confirm_reason(Verb::Click, "Events", None, &hit("Events", "link", "Nav")).is_none());
        let (term, human) = dom_hit_confirm_reason(Verb::Click, "Delete", None, &hit("Delete account", "button", "Settings")).unwrap();
        assert!(!term.is_empty());
        assert!(!human);
        let (_, human_captcha) = dom_hit_confirm_reason(Verb::Click, "Verify", None, &hit("I'm not a robot", "checkbox", "")).unwrap();
        assert!(human_captcha);
    }
}
