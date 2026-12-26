use super::{Engine, Halt, halt};
use crate::browse::act::{Readback, Scope};
use crate::browse::activate::{self, Activation, ElementViewportPos};
use crate::browse::overlay;
use crate::browse::snapshot::Snapshot;
use crate::desktop::gnome::DesktopWindow;
use crate::dom::diff::{self, Outcome, SnapshotDiff};
use crate::grammar::step::{Step, Verb};
use crate::ledger::redact::{origin, strip_url};
use crate::run::deliver::{self, Delivery};
use crate::run::escalate::Reason;

pub fn screen_point_for(win: &DesktopWindow, pos: ElementViewportPos) -> Option<(i64, i64)> {
    if pos.vw <= 1.0 || pos.vh <= 1.0 || pos.w <= 1.0 || pos.h <= 1.0 {
        return None;
    }
    let zoom = if pos.outer_w > 1.0 {
        (pos.outer_w / pos.vw).clamp(0.25, 5.0)
    } else {
        1.0
    };
    let vp_w = pos.vw * zoom;
    let vp_h = pos.vh * zoom;
    let chrome_x = ((win.w as f64 - vp_w).max(0.0)) / 2.0;
    let chrome_y = (win.h as f64 - vp_h).max(0.0);
    let sx = (win.x as f64 + chrome_x + pos.vx * zoom).round() as i64;
    let sy = (win.y as f64 + chrome_y + pos.vy * zoom).round() as i64;
    if sx <= win.x + 1 || sx >= win.x + win.w - 1 || sy <= win.y + 1 || sy >= win.y + win.h - 1 {
        return None;
    }
    Some((sx, sy))
}

pub fn pick_web_window(wins: &[DesktopWindow], web_window_id: Option<u64>) -> Option<DesktopWindow> {
    if let Some(wid) = web_window_id
        && let Some(w) = wins.iter().find(|w| w.window_id == wid)
    {
        return Some(w.clone());
    }
    wins.iter()
        .find(|w| {
            w.focused
                && (w.app_name.to_ascii_lowercase().contains("chrome")
                    || w.wm_class.to_ascii_lowercase().contains("chrome"))
        })
        .cloned()
}

impl Engine<'_> {
    pub(super) fn glide_mouse_to_ref(&mut self, ref_id: Option<&str>) {
        if !self.natural_input || !self.foreground || cfg!(test) || overlay::panel::is_stopped() {
            return;
        }
        let (Some(r), Some(desktop)) = (ref_id, self.desktop.clone()) else { return };
        let Some(win) = desktop.list_windows().ok().and_then(|ws| pick_web_window(&ws, self.web_window_id)) else { return };
        let Some(pos) = activate::viewport_pos(self.driver, &self.tab, r) else { return };
        let Some((sx, sy)) = screen_point_for(&win, pos) else { return };
        if overlay::panel::covers_point(sx, sy) {
            return;
        }
        let _ = desktop.move_cursor_smooth(sx, sy, Some((win.x, win.y, win.w, win.h)));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn recover_no_effect(
        &mut self,
        step: &Step,
        job: &Delivery<'_>,
        before: &Snapshot,
        scoped: Option<&(Scope<'_>, Snapshot)>,
        truncated: bool,
        before_url: Option<&str>,
        before_held: bool,
        rb: &mut Readback,
        after: &mut Snapshot,
        d: &mut SnapshotDiff,
        outcome: &mut Outcome,
    ) -> Result<(), Box<Halt>> {
        if *outcome != Outcome::NoEffect || !d.is_empty() || rb.url_changed {
            return Ok(());
        }
        if overlay::panel::is_stopped() {
            return Err(halt(Reason::UserStopped, "stopped by user"));
        }
        let expect = step.expect();
        if self.overlay {
            overlay::set_acting(self.driver, &self.tab, true);
        }
        let redel = deliver::redeliver(self.driver, &self.tab, job, rb);
        if self.overlay {
            overlay::set_acting(self.driver, &self.tab, false);
        }
        if let Some(act) = redel {
            match act {
                Activation::NotActionable => {}
                Activation::Error(e) => {
                    rb.activation = Some("dom_fallback");
                    return Err(Box::new(Halt {
                        page_text: Some(e),
                        ..Halt::new(Reason::ToolError, "dom fallback failed; not retried".to_string())
                    }));
                }
                Activation::Dialog(t) => {
                    rb.activation = Some("dom_fallback");
                    rb.dialog = Some(t.clone());
                    return Err(Box::new(Halt {
                        page_text: Some(t),
                        ..Halt::new(Reason::JsDialog, "dom fallback opened a dialog".to_string())
                    }));
                }
                Activation::Done => {
                    rb.activation = Some("dom_fallback");
                    self.refresh_url();
                    let now = self.url.clone();
                    if expect.url.is_none()
                        && before_url.and_then(origin) != now.as_deref().and_then(origin)
                        && !self.click_nav_allowed(step.verb, before_url, now.as_deref())
                    {
                        let to = now.as_deref().map(strip_url).unwrap_or_default();
                        return Err(halt(Reason::UnexpectedNav, &format!("navigated to {to}")));
                    }
                    let (next_after, next_d) = self.observe(before, scoped, truncated, (before_url, now.as_deref()))?;
                    rb.url_changed = next_d.url_changed;
                    *outcome = diff::classify_with_before(step.verb, &expect, before_held, &next_d, rb, &next_after, now.as_deref());
                    *after = next_after;
                    *d = next_d;
                    if *outcome == Outcome::NoEffect {
                        self.settle_async_effect(step, before, scoped, truncated, before_url, before_held, rb, after, d, outcome)?;
                    }
                }
            }
        }
        if *outcome == Outcome::NoEffect
            && step.verb == Verb::Click
            && activate::is_label_choice_role(job.role)
            && rb.activation != Some("label_dom")
            && let Some(r) = job.ref_id
            && !overlay::panel::is_stopped()
            && matches!(activate::dom_click_label(self.driver, &self.tab, r), Activation::Done)
        {
            rb.activation = Some("label_dom");
            self.refresh_url();
            let now = self.url.clone();
            if expect.url.is_none()
                && before_url.and_then(origin) != now.as_deref().and_then(origin)
                && !self.click_nav_allowed(step.verb, before_url, now.as_deref())
            {
                let to = now.as_deref().map(strip_url).unwrap_or_default();
                return Err(halt(Reason::UnexpectedNav, &format!("navigated to {to}")));
            }
            let (next_after, next_d) = self.observe(before, scoped, truncated, (before_url, now.as_deref()))?;
            rb.url_changed = next_d.url_changed;
            *outcome = diff::classify_with_before(step.verb, &expect, before_held, &next_d, rb, &next_after, now.as_deref());
            *after = next_after;
            *d = next_d;
            if *outcome == Outcome::NoEffect {
                self.settle_async_effect(step, before, scoped, truncated, before_url, before_held, rb, after, d, outcome)?;
            }
        }
        if *outcome != Outcome::NoEffect {
            return Ok(());
        }
        if step.verb == Verb::Click
            && self.foreground
            && !overlay::panel::is_stopped()
            && let Some(ref_id) = job.ref_id
            && let Some(desktop) = self.desktop.clone()
        {
            let wins = desktop.list_windows().ok();
            if let Some(win) = wins.as_deref().and_then(|ws| pick_web_window(ws, self.web_window_id)) {
                self.web_window_id = Some(win.window_id);
                let bounds = (win.x, win.y, win.w, win.h);
                let cached = job.probe.and_then(|p| p.viewport_pos());
                self.os_mouse_click_recover(
                    step,
                    ref_id,
                    &win,
                    cached,
                    before,
                    scoped,
                    truncated,
                    before_url,
                    before_held,
                    rb,
                    after,
                    d,
                    outcome,
                    |sx, sy| desktop.click_point(Some(win.window_id), sx, sy, Some(bounds)).map(|_| ()),
                )?;
            }
        }
        if *outcome == Outcome::NoEffect
            && step.verb == Verb::Click
            && rb.activation == Some("dom_direct")
            && !overlay::panel::is_stopped()
            && let Some(r) = job.ref_id
        {
            let act_rb = crate::browse::act::dispatch(
                self.driver,
                &self.tab,
                crate::browse::act::Act { verb: Verb::Click, ref_id: Some(r), value: None, timeout_ms: job.timeout_ms, force: false },
                before_url,
            );
            if act_rb.ok {
                rb.activation = Some("trusted_fallback");
                self.refresh_url();
                let now = self.url.clone();
                if expect.url.is_none()
                    && before_url.and_then(origin) != now.as_deref().and_then(origin)
                    && !self.click_nav_allowed(step.verb, before_url, now.as_deref())
                {
                    let to = now.as_deref().map(strip_url).unwrap_or_default();
                    return Err(halt(Reason::UnexpectedNav, &format!("navigated to {to}")));
                }
                let (next_after, next_d) = self.observe(before, scoped, truncated, (before_url, now.as_deref()))?;
                rb.url_changed = next_d.url_changed;
                *outcome = diff::classify_with_before(step.verb, &expect, before_held, &next_d, rb, &next_after, now.as_deref());
                *after = next_after;
                *d = next_d;
                if *outcome == Outcome::NoEffect {
                    self.settle_async_effect(step, before, scoped, truncated, before_url, before_held, rb, after, d, outcome)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn os_mouse_click_recover<F>(
        &mut self,
        step: &Step,
        ref_id: &str,
        win: &DesktopWindow,
        cached_pos: Option<ElementViewportPos>,
        before: &Snapshot,
        scoped: Option<&(Scope<'_>, Snapshot)>,
        truncated: bool,
        before_url: Option<&str>,
        before_held: bool,
        rb: &mut Readback,
        after: &mut Snapshot,
        d: &mut SnapshotDiff,
        outcome: &mut Outcome,
        click_fn: F,
    ) -> Result<(), Box<Halt>>
    where
        F: FnOnce(i64, i64) -> Result<(), String>,
    {
        let Some(pos) = cached_pos.or_else(|| activate::viewport_pos(self.driver, &self.tab, ref_id)) else {
            return Ok(());
        };
        let Some((sx, sy)) = screen_point_for(win, pos) else {
            return Ok(());
        };
        if overlay::panel::covers_point(sx, sy) {
            return Ok(());
        }
        if self.overlay {
            if let Some(t) = self.trail.as_mut() {
                t.llm_text = Some("DOM click had no effect — trying mouse click".into());
            }
            self.paint_current_trail(Some(ref_id), None);
        }
        if self.overlay {
            overlay::set_acting(self.driver, &self.tab, true);
        }
        let res = click_fn(sx, sy);
        if self.overlay {
            overlay::set_acting(self.driver, &self.tab, false);
        }
        if res.is_err() {
            return Ok(());
        }
        rb.activation = Some("os_mouse_fallback");
        if !cfg!(test) {
            if overlay::panel::is_stopped() {
                return Err(halt(Reason::UserStopped, "stopped by user"));
            }
            activate::wait_dom_mutation(self.driver, &self.tab, 250);
            if overlay::panel::is_stopped() {
                return Err(halt(Reason::UserStopped, "stopped by user"));
            }
        }
        self.refresh_url();
        let expect = step.expect();
        let now = self.url.clone();
        if expect.url.is_none()
            && before_url.and_then(origin) != now.as_deref().and_then(origin)
            && !self.click_nav_allowed(step.verb, before_url, now.as_deref())
        {
            let to = now.as_deref().map(strip_url).unwrap_or_default();
            return Err(halt(Reason::UnexpectedNav, &format!("navigated to {to}")));
        }
        let (next_after, next_d) = self.observe(before, scoped, truncated, (before_url, now.as_deref()))?;
        rb.url_changed = next_d.url_changed;
        *outcome = diff::classify_with_before(step.verb, &expect, before_held, &next_d, rb, &next_after, now.as_deref());
        *after = next_after;
        *d = next_d;
        if *outcome == Outcome::NoEffect {
            self.settle_async_effect(step, before, scoped, truncated, before_url, before_held, rb, after, d, outcome)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::client::{ClientError, ToolOutput};
    use crate::handoff::packet::NoHint;
    use crate::pick::policy::Policy;
    use crate::pick::wire::{PickResponse, Picker};
    use crate::dom::candidates::Candidate;
    use serde_json::{Value, json};

    fn win(id: u64, x: i64, y: i64, w: i64, h: i64, app: &str, focused: bool) -> DesktopWindow {
        DesktopWindow {
            pid: 1,
            window_id: id,
            app_name: app.into(),
            wm_class: app.into(),
            title: app.into(),
            x,
            y,
            w,
            h,
            focused,
            minimized: false,
        }
    }

    #[test]
    fn screen_point_for_converts_viewport_to_gnome_logical_and_rejects_outside() {
        let max_w = win(1, 0, 0, 2560, 1392, "google-chrome", true);
        let p1 = ElementViewportPos { vx: 500.0, vy: 300.0, vw: 2560.0, vh: 1305.0, w: 120.0, h: 40.0, outer_w: 2560.0 };
        assert_eq!(screen_point_for(&max_w, p1), Some((500, 387)));

        let zoomed = ElementViewportPos { vx: 669.0, vy: 364.0, vw: 2327.0, vh: 1105.0, w: 218.0, h: 63.0, outer_w: 2560.0 };
        let (zx, zy) = screen_point_for(&max_w, zoomed).unwrap();
        assert!((735..=737).contains(&zx) && (576..=578).contains(&zy), "got ({zx}, {zy})");

        let off_w = win(2, 100, 60, 1280, 900, "google-chrome", true);
        let p2 = ElementViewportPos { vx: 200.0, vy: 100.0, vw: 1260.0, vh: 810.0, w: 100.0, h: 36.0, outer_w: 1260.0 };
        assert_eq!(screen_point_for(&off_w, p2), Some((310, 250)));

        let out_p = ElementViewportPos { vx: 2600.0, vy: 300.0, vw: 2560.0, vh: 1305.0, w: 100.0, h: 36.0, outer_w: 2560.0 };
        assert_eq!(screen_point_for(&max_w, out_p), None);
    }

    #[test]
    fn pick_web_window_prefers_tracked_id_then_focused_chrome() {
        let ws = vec![
            win(10, 0, 0, 1000, 800, "marscode", true),
            win(11, 0, 0, 2560, 1392, "google-chrome", false),
            win(12, 0, 0, 2560, 1392, "Google-chrome", true),
        ];
        assert_eq!(pick_web_window(&ws, Some(11)).unwrap().window_id, 11);
        assert_eq!(pick_web_window(&ws, Some(99)).unwrap().window_id, 12);
        assert_eq!(pick_web_window(&ws, None).unwrap().window_id, 12);
    }

    #[test]
    fn os_mouse_click_recover_succeeds_before_no_effect_without_showing_fail() {
        struct MockRecoverTab {
            confirmed: bool,
        }
        impl crate::browse::act::Driver for MockRecoverTab {
            fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
                let expr = args["expression"].as_str().unwrap_or_default();
                match tool {
                    "eval" if expr.contains("innerWidth") => Ok(ToolOutput {
                        text: String::new(),
                        structured: Some(json!({"value": {"vx": 500.0, "vy": 300.0, "vw": 2560.0, "vh": 1305.0, "w": 120.0, "h": 40.0, "outer_w": 2560.0}})),
                        is_error: false,
                    }),
                    "eval" => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": "https://shop.test/checkout"})), is_error: false }),
                    "snapshot" => {
                        let s = if self.confirmed { "- status \"Confirmed\"\n" } else { "- status \"Idle\"\n" };
                        Ok(ToolOutput { text: s.into(), structured: None, is_error: false })
                    }
                    other => Err(ClientError::Protocol(format!("unexpected {other}"))),
                }
            }
        }
        struct NoopPicker;
        impl Picker for NoopPicker {
            fn pick(&mut self, _: &str, _: &[Candidate]) -> Result<PickResponse, String> { Err("unused".into()) }
            fn name(&self) -> String { "noop".into() }
        }

        let mut tab = MockRecoverTab { confirmed: false };
        let mut pk = NoopPicker;
        let mut eng = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin());
        eng.tab = "1".into();
        let before = Snapshot::parse("- status \"Idle\"\n");
        let mut after = before.clone();
        let mut d = SnapshotDiff::default();
        let mut rb = Readback { ok: true, url: Some("https://shop.test/checkout".into()), ..Readback::default() };
        let mut outcome = Outcome::NoEffect;
        let step: Step = serde_json::from_value(json!({"verb": "click", "target": "e5", "expect": {"text": "Confirmed"}})).unwrap();
        let w = win(7, 0, 0, 2560, 1392, "google-chrome", true);
        let mut clicked = None;

        assert!(
            eng.os_mouse_click_recover(
                &step, "e5", &w, None, &before, None, false, Some("https://shop.test/checkout"), false,
                &mut rb, &mut after, &mut d, &mut outcome,
                |sx, sy| {
                    clicked = Some((sx, sy));
                    Ok(())
                },
            )
            .is_ok()
        );
        assert_eq!(clicked, Some((500, 387)));
        assert_eq!(rb.activation, Some("os_mouse_fallback"));
        // Verify DOM flip path updates outcome to Confirmed
        let mut tab2 = MockRecoverTab { confirmed: true };
        let mut pk2 = NoopPicker;
        let mut eng2 = Engine::new(&mut tab2, &mut pk2, &NoHint, None, Policy::builtin());
        eng2.tab = "1".into();
        let mut rb2 = Readback { ok: true, url: Some("https://shop.test/checkout".into()), ..Readback::default() };
        let mut outcome2 = Outcome::NoEffect;
        assert!(
            eng2.os_mouse_click_recover(
                &step, "e5", &w, Some(ElementViewportPos { vx: 500.0, vy: 300.0, vw: 2560.0, vh: 1305.0, w: 120.0, h: 40.0, outer_w: 2560.0 }), &before, None, false, Some("https://shop.test/checkout"), false,
                &mut rb2, &mut after, &mut d, &mut outcome2,
                |sx, sy| {
                    assert_eq!((sx, sy), (500, 387));
                    Ok(())
                },
            )
            .is_ok()
        );
        assert_eq!(outcome2, Outcome::Confirmed);
        assert_eq!(rb2.activation, Some("os_mouse_fallback"));
    }
}
