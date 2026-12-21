use super::{Engine, StepErr, StepOk, halt};
use crate::browse::act;
use crate::dom::diff::{self, Outcome};
use crate::grammar::step::{Step, TargetSpec};
use crate::ledger::redact::{origin, strip_url};
use crate::pick::gate::Mode;
use crate::run::escalate::Reason;
use crate::run::report::StepCtx;
use crate::visual::{self, VisualRequest, VisualStatus};

impl Engine<'_> {
    pub(super) fn visual_fallback(&mut self, step: &Step, result: Result<StepOk, StepErr>, ctx: &mut StepCtx) -> Result<StepOk, StepErr> {
        let Err(mut e) = result else { return result };
        if e.0.reason != Reason::OpaqueSurface || self.visual.is_none() || ctx.mode != Some(Mode::AutoAccept) {
            return Err(e);
        }
        let expect = step.expect();
        let target = step.target.as_ref();
        let surfaces: Vec<String> = e.0.opaque.iter().map(|o| o.label.clone()).collect();
        let req = VisualRequest {
            reason: e.0.reason,
            verb: step.verb,
            query: target.and_then(TargetSpec::query_text),
            within: target.and_then(TargetSpec::within),
            expect: expect.text.as_deref(),
            surfaces: &surfaces,
            budget_ms: step.timeout(),
        };
        if visual::confirm_blocked(&req) {
            e.0.reason = Reason::ConfirmRequired;
            e.0.detail = Some("visual request touches confirm-gated text".into());
            return Err(e);
        }
        let pre_origin = ctx.pre_url.as_deref().and_then(origin);
        let live = act::current_url(self.driver, &self.tab);
        if live.as_deref().and_then(origin).is_none() || live.as_deref().and_then(origin) != pre_origin {
            e.0.detail = Some("visual tier skipped: tab unavailable or moved".into());
            return Err(e);
        }
        let Some(tier) = self.visual.as_deref_mut() else { return Err(e) };
        if self.overlay {
            crate::browse::overlay::clear(self.driver, &self.tab);
        }
        let out = tier.attempt(&req);
        ctx.visual = Some(out.clone());
        match (out.status, out.confirm_required) {
            (_, true) => {
                e.0.reason = Reason::ConfirmRequired;
                e.0.detail = Some("visual tier confirmation gate".into());
                return Err(e);
            }
            (VisualStatus::Confirmed, false) => {}
            (s, false) => {
                e.0.detail = Some(format!("{}; visual tier {}", e.0.detail.clone().unwrap_or_default(), s.as_str()));
                return Err(e);
            }
        }
        self.refresh_url();
        let after_url = self.url.clone();
        if expect.url.is_none() && after_url.as_deref().and_then(origin) != pre_origin {
            let to = after_url.as_deref().map(strip_url).unwrap_or_default();
            return Err(Box::new((halt(Reason::UnexpectedNav, &format!("navigated to {to}")), None, None)));
        }
        let snap = self.snapshot().map_err(|h| Box::new((h, None, None)))?;
        match diff::expect_holds(&expect, &snap, after_url.as_deref()) {
            None => Ok((Outcome::Changed, None, None, None)),
            Some(true) => Ok((Outcome::Confirmed, None, None, None)),
            Some(false) => Err(Box::new((halt(Reason::Contradicted, "visual tier reported success but expectation failed"), None, None))),
        }
    }
}
