use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    ConfirmRequired,
    NeedsValue,
    LowMargin,
    LowScore,
    NoCandidate,
    OpaqueSurface,
    NoEffect,
    Contradicted,
    JsDialog,
    Challenge,
    UnexpectedNav,
    NewTab,
    Timeout,
    ToolError,
    ShadowHold,
    UserStopped,
    UserSteer,
    UserTakeover,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Route {
    Brain,
    Visual,
    Human,
}

impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Reason::ConfirmRequired => "confirm_required",
            Reason::NeedsValue => "needs_value",
            Reason::LowMargin => "low_margin",
            Reason::LowScore => "low_score",
            Reason::NoCandidate => "no_candidate",
            Reason::OpaqueSurface => "opaque_surface",
            Reason::NoEffect => "no_effect",
            Reason::Contradicted => "contradicted",
            Reason::JsDialog => "js_dialog",
            Reason::Challenge => "challenge",
            Reason::UnexpectedNav => "unexpected_nav",
            Reason::NewTab => "new_tab",
            Reason::Timeout => "timeout",
            Reason::ToolError => "tool_error",
            Reason::ShadowHold => "shadow_hold",
            Reason::UserStopped => "user_stopped",
            Reason::UserSteer => "user_steer",
            Reason::UserTakeover => "user_takeover",
        }
    }

    pub fn route(self) -> Route {
        match self {
            Reason::OpaqueSurface => Route::Visual,
            Reason::Challenge | Reason::ConfirmRequired | Reason::UserStopped => Route::Human,
            _ => Route::Brain,
        }
    }

    #[cfg(test)]
    pub fn all() -> &'static [Reason] {
        &[
            Reason::ConfirmRequired,
            Reason::NeedsValue,
            Reason::LowMargin,
            Reason::LowScore,
            Reason::NoCandidate,
            Reason::OpaqueSurface,
            Reason::NoEffect,
            Reason::Contradicted,
            Reason::JsDialog,
            Reason::Challenge,
            Reason::UnexpectedNav,
            Reason::NewTab,
            Reason::Timeout,
            Reason::ToolError,
            Reason::ShadowHold,
            Reason::UserStopped,
            Reason::UserSteer,
            Reason::UserTakeover,
        ]
    }
}

pub fn from_readback(rb: &crate::browse::act::Readback) -> Option<Reason> {
    if rb.user_stopped {
        Some(Reason::UserStopped)
    } else if let Some((r, _)) = &rb.popup_handoff {
        Some(*r)
    } else if rb.challenge.is_some() {
        Some(Reason::Challenge)
    } else if rb.dialog.is_some() {
        Some(Reason::JsDialog)
    } else if rb.timed_out {
        Some(Reason::Timeout)
    } else if !rb.ok {
        Some(Reason::ToolError)
    } else if rb.new_tabs > 0 {
        Some(Reason::NewTab)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::act::Readback;

    #[test]
    fn confirm_never_routes_to_visual() {
        assert_eq!(Reason::ConfirmRequired.route(), Route::Human);
        assert_eq!(Reason::OpaqueSurface.route(), Route::Visual);
        let visual: Vec<_> = Reason::all().iter().filter(|r| r.route() == Route::Visual).collect();
        assert_eq!(visual, vec![&Reason::OpaqueSurface]);
    }

    #[test]
    fn readback_priority_challenge_then_dialog() {
        let rb = Readback { ok: true, challenge: Some("c".into()), dialog: Some("d".into()), ..Readback::default() };
        assert_eq!(from_readback(&rb), Some(Reason::Challenge));
        let rb = Readback { ok: true, dialog: Some("confirm".into()), ..Readback::default() };
        assert_eq!(from_readback(&rb), Some(Reason::JsDialog));
        let rb = Readback { ok: true, new_tabs: 1, ..Readback::default() };
        assert_eq!(from_readback(&rb), Some(Reason::NewTab));
        assert_eq!(from_readback(&Readback { ok: true, ..Readback::default() }), None);
        assert_eq!(from_readback(&Readback::default()), Some(Reason::ToolError));
    }

    #[test]
    fn reason_strings_match_serde() {
        for r in Reason::all() {
            assert_eq!(serde_json::to_value(r).unwrap(), r.as_str());
        }
    }
}
