use super::super::{Engine, Halt, StepErr, StepOk, halt};
use crate::browse::act::{Readback, Scope};
use crate::browse::activate;
use crate::browse::overlay;
use crate::browse::snapshot::Snapshot;
use crate::grammar::step::{Expect, Step, Verb};
use crate::run::escalate::Reason;
use crate::run::report::StepCtx;

const HIDDEN_DETAIL: &str =
    "Target is hidden inside a collapsed menu — expand it or navigate directly";
const HIDDEN_WAIT_MS: u64 = 350;

pub(super) fn should_wait_hidden(msg: &str) -> bool {
    !msg.to_ascii_lowercase().contains("(waited ")
}

impl Engine<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::run::engine) fn probe_click_or_fallback(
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
    ) -> Result<Option<activate::ClickProbe>, Box<Result<StepOk, StepErr>>> {
        if step.verb == Verb::Click
            && let Some(r) = ref_id
        {
            let mut check = activate::probe_checked(self.driver, &self.tab, r);
            if let activate::ProbeCheck::Hidden(ref msg) = check
                && should_wait_hidden(msg)
            {
                let deadline =
                    std::time::Instant::now() + std::time::Duration::from_millis(HIDDEN_WAIT_MS);
                for _ in 0..2 {
                    if overlay::panel::is_stopped() {
                        return Err(Box::new(Err(Box::new((
                            halt(Reason::UserStopped, "stopped by user"),
                            None,
                            None,
                        )))));
                    }
                    let left = deadline
                        .saturating_duration_since(std::time::Instant::now())
                        .as_millis() as u64;
                    if left < 20 {
                        break;
                    }
                    let mutated = activate::wait_dom_mutation(self.driver, &self.tab, left);
                    if overlay::panel::is_stopped() {
                        return Err(Box::new(Err(Box::new((
                            halt(Reason::UserStopped, "stopped by user"),
                            None,
                            None,
                        )))));
                    }
                    check = activate::probe_checked(self.driver, &self.tab, r);
                    match &check {
                        activate::ProbeCheck::Hidden(next)
                            if mutated && should_wait_hidden(next) =>
                        {
                            continue;
                        }
                        _ => break,
                    }
                }
            }
            return match check {
                activate::ProbeCheck::Ready(p) => Ok(Some(p)),
                activate::ProbeCheck::Hidden(msg) => {
                    if let Some(res) = self.try_query_click_fallback(
                        step, mode, before, scoped, truncated, expect, ctx,
                    ) {
                        return Err(Box::new(res));
                    }
                    let h = Halt {
                        page_text: Some(msg),
                        ..Halt::new(Reason::ToolError, HIDDEN_DETAIL.to_string())
                    };
                    Err(Box::new(Err(Box::new((Box::new(h), None, None)))))
                }
                activate::ProbeCheck::None => Ok(None),
            };
        }
        Ok(crate::run::deliver::probe_for(
            self.driver,
            &self.tab,
            step.verb,
            ref_id,
            role,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::run::engine) fn readback_err_or_fallback(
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
            && let Some(res) =
                self.try_query_click_fallback(step, mode, before, scoped, truncated, expect, ctx)
        {
            return res;
        }
        self.last_filled_search = false;
        let page = rb
            .error
            .clone()
            .or(rb.dialog.clone())
            .or(rb.challenge.clone());
        let (reason, detail, confirm_source) = match rb.popup_handoff.clone() {
            Some((hr, hd)) => (hr, hd, (hr == Reason::ConfirmRequired).then_some("extension_popup")),
            None => {
                let d = if reason == Reason::ToolError
                    && page.as_deref().is_some_and(activate::is_hidden_error)
                {
                    HIDDEN_DETAIL.to_string()
                } else {
                    format!("browse readback: {}", reason.as_str())
                };
                (reason, d, None)
            }
        };
        Err(Box::new((
            Box::new(Halt {
                page_text: page,
                confirm_source,
                ..Halt::new(reason, detail)
            }),
            Some(rb),
            None,
        )))
    }
}
