use super::{Engine, Halt, StepErr, StepOk, halt};
use crate::browse::act::{Readback, Scope};
use crate::browse::activate;
use crate::browse::overlay;
use crate::browse::snapshot::Snapshot;
use crate::dom::diff::{self, Outcome, SnapshotDiff};
use crate::grammar::step::{Expect, Step, Verb};
use crate::ledger::redact::{origin, strip_url};
use crate::run::escalate::Reason;
use crate::run::report::StepCtx;
use crate::safety::confirm;
use dom_query::{clear_fallback_el, click_fallback_el, find_dom_clickable};

use super::recover::{pick_web_window, screen_point_for};

mod dom_query;
mod hidden_probe;

impl Engine<'_> {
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
        let crate::grammar::step::TargetSpec::Query { text, within, .. } = step.target.as_ref()?
        else {
            return None;
        };
        self.try_dom_click_fallback(
            step,
            text,
            within.as_deref(),
            before,
            scoped,
            truncated,
            expect,
            ctx,
        )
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
        let ask = confirm::Ask {
            query: Some(query),
            within,
            key: None,
            explicit_ref: false,
            secret: false,
        };
        let tgt = confirm::Target {
            name: &hit.text,
            role: hit.role_or_tag(),
            ancestor: &hit.ancestor,
            state: "",
        };
        let skip_confirm = self.full_auto
            && confirm::detect_human_gate(&hit.text).is_none()
            && confirm::detect_human_gate(query).is_none();
        if !step.confirmed
            && !skip_confirm
            && let Some(c) = confirm::check(Verb::Click, ask, Some(tgt))
        {
            clear_fallback_el(self.driver, &self.tab);
            ctx.confirm_source = Some(c.source);
            let h = Halt {
                confirm_source: Some(c.source),
                ..Halt::new(
                    Reason::ConfirmRequired,
                    format!("{} matched `{}`", c.source, c.term),
                )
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
            return Some(Err(Box::new((
                halt(Reason::UserStopped, "stopped by user"),
                None,
                None,
            ))));
        }

        if let Some((desktop, win, sx, sy)) = pointer_target {
            self.web_window_id = Some(win.window_id);
            let bounds = (win.x, win.y, win.w, win.h);
            if desktop
                .click_point(Some(win.window_id), sx, sy, Some(bounds))
                .is_ok()
            {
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
                return Some(Err(Box::new((
                    halt(Reason::UserStopped, "stopped by user"),
                    None,
                    None,
                ))));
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
                return Some(Err(Box::new((
                    halt(Reason::UserStopped, "stopped by user"),
                    Some(rb),
                    None,
                ))));
            }
            activate::wait_dom_mutation(self.driver, &self.tab, 250);
            if overlay::panel::is_stopped() {
                clear_fallback_el(self.driver, &self.tab);
                return Some(Err(Box::new((
                    halt(Reason::UserStopped, "stopped by user"),
                    Some(rb),
                    None,
                ))));
            }
        }

        let res = self.observe_after_dom_fallback(
            step,
            before,
            scoped,
            truncated,
            before_url.as_deref(),
            before_held,
            expect,
            &mut rb,
        );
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
                return Some(Err(Box::new((
                    halt(Reason::UserStopped, "stopped by user"),
                    Some(rb),
                    Some(d),
                ))));
            }
            if click_fallback_el(self.driver, &self.tab) {
                rb.activation = Some("dom_text_fallback");
                if !cfg!(test) {
                    if overlay::panel::is_stopped() {
                        clear_fallback_el(self.driver, &self.tab);
                        return Some(Err(Box::new((
                            halt(Reason::UserStopped, "stopped by user"),
                            Some(rb),
                            Some(d),
                        ))));
                    }
                    activate::wait_dom_mutation(self.driver, &self.tab, 250);
                    if overlay::panel::is_stopped() {
                        clear_fallback_el(self.driver, &self.tab);
                        return Some(Err(Box::new((
                            halt(Reason::UserStopped, "stopped by user"),
                            Some(rb),
                            Some(d),
                        ))));
                    }
                }
                match self.observe_after_dom_fallback(
                    step,
                    before,
                    scoped,
                    truncated,
                    before_url.as_deref(),
                    before_held,
                    expect,
                    &mut rb,
                ) {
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
            Outcome::Changed | Outcome::Confirmed => {
                Some(Ok((outcome, None, Some(rb), Some(d))))
            }
            Outcome::NoEffect => Some(Err(Box::new((
                halt(Reason::NoEffect, "no dom, url or readback change"),
                Some(rb),
                Some(d),
            )))),
            Outcome::Contradicted => Some(Err(Box::new((
                halt(Reason::Contradicted, "page changed but expectation failed"),
                Some(rb),
                Some(d),
            )))),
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
        let (mut after, mut d) =
            self.observe(before, scoped, truncated, (before_url, now.as_deref()))?;
        rb.url = now.clone();
        rb.url_changed = d.url_changed;
        let mut outcome =
            diff::classify_with_before(step.verb, expect, before_held, &d, rb, &after, now.as_deref());
        if outcome == Outcome::NoEffect {
            self.settle_async_effect(
                step,
                before,
                scoped,
                truncated,
                before_url,
                before_held,
                rb,
                &mut after,
                &mut d,
                &mut outcome,
            )?;
        }
        Ok((after, d, outcome))
    }
}

#[cfg(test)]
mod tests;
