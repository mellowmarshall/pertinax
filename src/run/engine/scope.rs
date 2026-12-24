use super::{Engine, Halt, halt};
use crate::browse::act::{self, Readback, Scope};
use crate::browse::snapshot::Snapshot;
use crate::desktop::session_env;
use crate::dom::diff::{self, Outcome, SnapshotDiff};
use crate::grammar::step::{Step, TargetSpec, Verb};
use crate::ledger::redact::{origin, strip_url};
use crate::run::deliver::{self, Delivery};
use crate::run::escalate::Reason;

impl Engine<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn settle_async_effect(
        &mut self,
        step: &Step,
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
        if *outcome != Outcome::NoEffect || !d.is_empty() || rb.url_changed || !rb.ok || !matches!(step.verb, Verb::Click | Verb::Press) {
            return Ok(());
        }
        let delays: &[u64] = if cfg!(test) { &[0] } else { &[350, 550, 700] };
        let expect = step.expect();
        for &ms in delays {
            if crate::browse::overlay::panel::is_stopped() {
                return Err(halt(Reason::UserStopped, "stopped by user"));
            }
            let mut left = ms;
            while left > 0 {
                let slice = left.min(50);
                std::thread::sleep(std::time::Duration::from_millis(slice));
                if crate::browse::overlay::panel::is_stopped() {
                    return Err(halt(Reason::UserStopped, "stopped by user"));
                }
                left -= slice;
            }
            if let Some(now) = act::current_url(self.driver, &self.tab) {
                let url_changed = before_url.is_some_and(|b| b != now.as_str());
                if url_changed && expect.url.is_none() && before_url.and_then(origin) != origin(&now) && !self.click_nav_allowed(step.verb, before_url, Some(&now)) {
                    return Err(halt(Reason::UnexpectedNav, &format!("navigated to {}", strip_url(&now))));
                }
                self.url = Some(now.clone());
                rb.url = Some(now);
                rb.url_changed |= url_changed;
            }
            let cur_url = self.url.clone();
            let (next_after, next_d) = self.observe(before, scoped, truncated, (before_url, cur_url.as_deref()))?;
            let next_out = diff::classify_with_before(step.verb, &expect, before_held, &next_d, rb, &next_after, cur_url.as_deref());
            *after = next_after;
            *d = next_d;
            *outcome = next_out;
            if *outcome != Outcome::NoEffect {
                return Ok(());
            }
        }
        Ok(())
    }

    pub(super) fn try_dismiss_extension_popup(&mut self) -> bool {
        act::dismiss_extension_popup(
            self.driver,
            &self.tab,
            self.desktop.as_ref(),
            self.web_window_id,
            self.foreground,
        )
    }

    pub(super) fn deliver_with_popup_retry(&mut self, job: &Delivery<'_>, before_url: Option<&str>) -> Readback {
        let rb = deliver::send(self.driver, &self.tab, job, before_url);
        if !rb.ok
            && rb.error.as_deref().is_some_and(session_env::is_extension_popup_err)
            && self.try_dismiss_extension_popup()
        {
            return deliver::send(self.driver, &self.tab, job, before_url);
        }
        rb
    }

    pub(super) fn snapshot(&mut self) -> Result<Snapshot, Box<Halt>> {
        let res = match act::snapshot(self.driver, &self.tab) {
            Ok(ok) => Ok(ok),
            Err(e) if session_env::is_extension_popup_err(&e) && self.try_dismiss_extension_popup() => {
                act::snapshot(self.driver, &self.tab)
            }
            Err(e) if super::is_transient_snapshot_err(&e) => {
                if self.retry_settle_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(self.retry_settle_ms));
                }
                act::snapshot(self.driver, &self.tab)
            }
            Err(e) => Err(e),
        };
        let (s, raw) = res.map_err(|e| Box::new(Halt { page_text: Some(e), ..Halt::new(Reason::ToolError, "snapshot failed".to_string()) }))?;
        self.truncated = act::truncated(&raw);
        self.has_collapsed = act::has_collapsed(&raw);
        self.last_snap = Some(s.clone());
        Ok(s)
    }

    pub(super) fn scope_for<'s>(&self, step: &'s Step, full: &Snapshot) -> Option<Scope<'s>> {
        let has_within = |w: &str| full.elements.iter().any(|e| e.ancestor.to_lowercase().contains(&w.to_lowercase()));
        match step.target.as_ref()? {
            TargetSpec::Ref(r) if full.by_ref(r).is_none() => Some(Scope::Ref(r)),
            TargetSpec::Query { within: Some(w), .. } if self.truncated && !has_within(w) => Some(Scope::Find(w)),
            TargetSpec::Query { text, .. } if !full.contains_text(text) => Some(Scope::Find(text)),
            TargetSpec::Query { text, .. } if self.has_collapsed && !full.has_exact_name(text) => Some(Scope::Find(text)),
            _ => None,
        }
    }

    pub(super) fn scoped<'s>(&mut self, step: &'s Step, full: &Snapshot) -> Option<(Scope<'s>, Snapshot)> {
        let scope = self.scope_for(step, full)?;
        let merge_needed = matches!((&scope, step.target.as_ref()), (Scope::Find(t), Some(TargetSpec::Query { text, .. })) if t == text && full.contains_text(text) && self.has_collapsed);
        let found = act::scoped_snapshot(self.driver, &self.tab, &scope).filter(|s| !s.elements.is_empty())?;
        if merge_needed {
            let mut merged = full.clone();
            merged.merge_elements(found);
            Some((scope, merged))
        } else {
            Some((scope, found))
        }
    }

    pub(super) fn observe(&mut self, before: &Snapshot, scoped: Option<&(Scope<'_>, Snapshot)>, truncated: bool, urls: (Option<&str>, Option<&str>)) -> Result<(Snapshot, SnapshotDiff), Box<Halt>> {
        let mut after = self.snapshot()?;
        let mut d = diff::diff(before, &after, urls.0, urls.1);
        if d.is_empty()
            && truncated
            && let Some((scope, sb)) = scoped
            && let Some(sa) = act::scoped_snapshot(self.driver, &self.tab, scope)
        {
            let sd = diff::diff(sb, &sa, urls.0, urls.1);
            if !sd.is_empty() {
                d = sd;
                after.lines.extend(sa.lines);
            }
        }
        Ok((after, d))
    }

    pub(super) fn assert(&mut self, step: &Step, value: Option<&str>) -> Result<Outcome, Box<Halt>> {
        let expect = step.expect();
        match step.verb {
            Verb::Wait => {
                if expect.is_empty()
                    && let Some(raw) = value.map(str::trim)
                    && !raw.is_empty()
                    && raw.bytes().all(|b| b.is_ascii_digit())
                    && let Ok(ms) = raw.parse::<u64>()
                {
                    std::thread::sleep(std::time::Duration::from_millis(ms.min(5_000)));
                    return Ok(Outcome::Confirmed);
                }
                let text = expect.text.as_deref().or(value);
                let rb = act::wait_for(self.driver, &self.tab, text, expect.url.as_deref(), step.timeout());
                if rb.timed_out || !rb.ok {
                    let r = if rb.timed_out { Reason::Timeout } else { Reason::ToolError };
                    return Err(Box::new(Halt { page_text: rb.error, ..Halt::new(r, "wait failed".to_string()) }));
                }
                if let Some(u) = rb.url {
                    self.url = Some(u);
                }
                Ok(Outcome::Confirmed)
            }
            Verb::AssertUrl => {
                let want = expect.url.as_deref().or(value).unwrap_or_default().to_string();
                let now = self.url.clone().ok_or_else(|| halt(Reason::ToolError, "could not read url"))?;
                if diff::url_matches(&now, &want) {
                    Ok(Outcome::Confirmed)
                } else {
                    Err(Box::new(Halt::new(Reason::Contradicted, format!("url is {}", strip_url(&now)))))
                }
            }
            _ => {
                let snap = self.snapshot()?;
                let holds = match value {
                    Some(v) if expect.is_empty() => snap.contains_text(v),
                    _ => diff::expect_holds(&expect, &snap, self.url.as_deref()).unwrap_or(false),
                };
                if holds { Ok(Outcome::Confirmed) } else { Err(halt(Reason::Contradicted, "dom assertion failed")) }
            }
        }
    }
}
