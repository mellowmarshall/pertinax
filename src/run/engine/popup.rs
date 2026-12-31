use super::Engine;
use crate::browse::act::Readback;
use crate::desktop::{login_popup, session_env};
use crate::run::deliver::{self, Delivery};
use crate::run::escalate::Reason;

impl Engine<'_> {
    pub(super) fn try_handle_extension_popup(&mut self) -> login_popup::PopupOutcome {
        let hint = self
            .plan_goal
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let page_url = self.url.as_deref().or_else(|| {
            self.last_known_url
                .as_ref()
                .filter(|(t, _)| t == &self.tab)
                .map(|(_, u)| u.as_str())
        });
        login_popup::handle_popup(
            self.driver,
            &self.tab,
            self.desktop.as_ref(),
            self.web_window_id,
            page_url,
            hint,
            self.foreground,
            self.overlay,
            &mut self.full_auto,
        )
    }

    pub(super) fn deliver_with_popup_retry(
        &mut self,
        job: &Delivery<'_>,
        before_url: Option<&str>,
    ) -> Readback {
        if let Some(mut rb) = self.try_label_click(job, false) {
            self.resolve_new_tab(job, before_url, &mut rb);
            return rb;
        }
        let mut rb = deliver::send(self.driver, &self.tab, job, before_url);
        if !rb.ok
            && rb
                .error
                .as_deref()
                .is_some_and(session_env::is_extension_popup_err)
        {
            match self.try_handle_extension_popup() {
                login_popup::PopupOutcome::Dismissed => {
                    let mut rb2 = deliver::send(self.driver, &self.tab, job, before_url);
                    if rb2.ok
                        || rb2.user_stopped
                        || rb2.dialog.is_some()
                        || rb2.challenge.is_some()
                        || rb2.popup_handoff.is_some()
                    {
                        self.resolve_new_tab(job, before_url, &mut rb2);
                        return rb2;
                    }
                    let mut final_rb = self.try_label_click(job, true).unwrap_or(rb2);
                    self.resolve_new_tab(job, before_url, &mut final_rb);
                    return final_rb;
                }
                login_popup::PopupOutcome::CredentialSelected => {
                    let msg = "Password manager credential was selected; re-observe the page before repeating the action".to_string();
                    rb.ok = false;
                    rb.popup_handoff = Some((Reason::Contradicted, msg.clone()));
                    rb.error = Some(msg);
                    return rb;
                }
                login_popup::PopupOutcome::Stopped => {
                    rb.user_stopped = true;
                    rb.error = Some("stopped by user".into());
                    return rb;
                }
                login_popup::PopupOutcome::Handoff(reason, msg) => {
                    rb.ok = false;
                    rb.popup_handoff = Some((reason, msg.clone()));
                    rb.error = Some(msg);
                    return rb;
                }
                login_popup::PopupOutcome::NotHandled => {}
            }
        }
        if !rb.ok
            && !rb.user_stopped
            && rb.dialog.is_none()
            && rb.challenge.is_none()
            && rb.popup_handoff.is_none()
            && let Some(mut lrb) = self.try_label_click(job, true)
        {
            self.resolve_new_tab(job, before_url, &mut lrb);
            return lrb;
        }
        self.resolve_new_tab(job, before_url, &mut rb);
        rb
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::act::Driver;
    use crate::browse::client::{ClientError, ToolOutput};
    use crate::dom::candidates::Candidate;
    use crate::handoff::packet::NoHint;
    use crate::pick::policy::Policy;
    use crate::pick::wire::{PickResponse, Picker};
    use crate::run::escalate;
    use serde_json::{Value, json};

    struct NoPick;
    impl Picker for NoPick {
        fn name(&self) -> String {
            "none".into()
        }
        fn pick(&mut self, _query: &str, _cands: &[Candidate]) -> Result<PickResponse, String> {
            Err("unused".into())
        }
    }

    struct UrlStateDriver {
        url_err: &'static str,
        click_err: &'static str,
        snap_err: &'static str,
    }
    impl Driver for UrlStateDriver {
        fn call(&mut self, tool: &str, _args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
            let text = match tool {
                "eval" => self.url_err,
                "press" | "click" => self.click_err,
                "snapshot" => self.snap_err,
                _ => {
                    return Ok(ToolOutput {
                        text: String::new(),
                        structured: Some(json!({"value": true})),
                        is_error: false,
                    });
                }
            };
            Ok(ToolOutput { text: text.into(), structured: None, is_error: true })
        }
    }

    #[test]
    fn refresh_url_keeps_last_url_on_popup_and_clears_on_other_errors() {
        let popup_err = "Another extension's popup (a password manager) is covering the page";
        let mut drv = UrlStateDriver { url_err: popup_err, click_err: popup_err, snap_err: popup_err };
        let mut pk = NoPick;
        let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
        eng.tab = "1".into();
        eng.url = Some("https://accounts.google.com/signin".into());
        eng.last_known_url = Some(("1".into(), "https://accounts.google.com/signin".into()));
        eng.refresh_url();
        assert_eq!(eng.url, None);
        assert_eq!(
            eng.last_known_url.as_ref().map(|(t, u)| (t.as_str(), u.as_str())),
            Some(("1", "https://accounts.google.com/signin"))
        );

        let mut drv2 = UrlStateDriver { url_err: "no tab with id 1", click_err: "", snap_err: "" };
        eng.driver = &mut drv2;
        eng.refresh_url();
        assert_eq!(eng.url, None);
        assert_eq!(eng.last_known_url, None);
    }

    #[test]
    fn popup_handoff_preserves_confirm_reason_detail_and_source() {
        let popup_err = "Another extension's popup (a password manager) is covering the page";
        let mut drv = UrlStateDriver { url_err: popup_err, click_err: popup_err, snap_err: popup_err };
        let mut pk = NoPick;
        let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
        eng.tab = "1".into();
        eng.foreground = false;
        let job = Delivery {
            verb: crate::grammar::step::Verb::Click,
            ref_id: Some("e1"),
            value: None,
            role: "button",
            probe: None,
            timeout_ms: 1_000,
            expect_url: None,
            natural: false,
        };
        let rb = eng.deliver_with_popup_retry(&job, Some("https://accounts.google.com"));
        assert_eq!(escalate::from_readback(&rb), Some(Reason::ConfirmRequired));
        assert!(rb.challenge.is_none());
        assert!(rb.popup_handoff.is_some());

        let h = eng.snapshot().unwrap_err();
        assert_eq!(h.reason, Reason::ConfirmRequired);
        assert_eq!(h.confirm_source, Some("extension_popup"));
    }

    #[test]
    fn batch_final_observe_preserves_popup_handoff() {
        struct BatchPopupDriver {
            snaps: usize,
        }
        impl Driver for BatchPopupDriver {
            fn call(&mut self, tool: &str, _args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
                match tool {
                    "snapshot" => {
                        self.snaps += 1;
                        if self.snaps == 1 {
                            Ok(ToolOutput {
                                text: "- textbox \"First name\" [ref=e1]\n- textbox \"Last name\" [ref=e2]\n".into(),
                                structured: None,
                                is_error: false,
                            })
                        } else {
                            Ok(ToolOutput {
                                text: "Another extension's popup (a password manager) is covering the page".into(),
                                structured: None,
                                is_error: true,
                            })
                        }
                    }
                    "eval" => {
                        if self.snaps >= 2 {
                            Ok(ToolOutput {
                                text: "Another extension's popup (a password manager) is covering the page".into(),
                                structured: None,
                                is_error: true,
                            })
                        } else {
                            Ok(ToolOutput {
                                text: String::new(),
                                structured: Some(json!({"value": "https://example.com/signup"})),
                                is_error: false,
                            })
                        }
                    }
                    "press" => Ok(ToolOutput {
                        text: "Another extension's popup (a password manager) is covering the page".into(),
                        structured: None,
                        is_error: true,
                    }),
                    _ => Ok(ToolOutput {
                        text: String::new(),
                        structured: Some(json!({"ok": true, "url": "https://example.com/signup", "filled": ["e1"]})),
                        is_error: false,
                    }),
                }
            }
        }
        struct PickByName;
        impl Picker for PickByName {
            fn name(&self) -> String {
                "name".into()
            }
            fn pick_batch(&mut self, queries: &[crate::pick::wire::BatchQuery], cands: &[Candidate]) -> Result<Vec<PickResponse>, String> {
                Ok(queries
                    .iter()
                    .map(|q| {
                        let (scores, logits): (Vec<f64>, Vec<f64>) = cands
                            .iter()
                            .map(|c| {
                                if c.name.eq_ignore_ascii_case(&q.query) {
                                    (0.99, 10.0)
                                } else {
                                    (0.01, -10.0)
                                }
                            })
                            .unzip();
                        PickResponse { scores, logits, model: "name".into(), ..PickResponse::default() }
                    })
                    .collect())
            }
            fn pick(&mut self, _q: &str, _c: &[Candidate]) -> Result<PickResponse, String> {
                Err("unused".into())
            }
        }
        let mut drv = BatchPopupDriver { snaps: 0 };
        let mut pk = PickByName;
        let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
        eng.tab = "1".into();
        eng.auto_accept = true;
        eng.full_auto = true;
        eng.foreground = false;
        let steps: Vec<crate::grammar::step::Step> = serde_json::from_value(json!([
            {"verb": "fill", "target": {"text": "First name"}, "value": "A"},
            {"verb": "fill", "target": {"text": "Last name"}, "value": "B"}
        ]))
        .unwrap();
        let reps = eng.run_web_batch(0, 0, &steps);
        assert_eq!(reps.len(), 2);
        assert_eq!(reps[0].outcome, Some(crate::dom::diff::Outcome::Changed));
        assert_eq!(reps[1].outcome, None);
        assert_eq!(reps[1].escalation.as_ref().map(|e| e.reason), Some(Reason::ConfirmRequired));
    }

    #[test]
    fn auto_accept_recovers_mode_after_snapshot_dismisses_popup() {
        struct DismissiblePopupDriver {
            dismissed: bool,
            clicked: bool,
        }
        impl Driver for DismissiblePopupDriver {
            fn call(&mut self, tool: &str, _args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
                match tool {
                    "eval" if !self.dismissed => Ok(ToolOutput {
                        text: "blocked".into(),
                        structured: Some(json!({"tab": {"protected_ui": {"blocked": true}}})),
                        is_error: true,
                    }),
                    "eval" => Ok(ToolOutput {
                        text: String::new(),
                        structured: Some(json!({"value": "https://example.com/page"})),
                        is_error: false,
                    }),
                    "press" => {
                        self.dismissed = true;
                        Ok(ToolOutput { text: String::new(), structured: Some(json!({"ok": true})), is_error: false })
                    }
                    "snapshot" if !self.dismissed => Ok(ToolOutput {
                        text: "blocked".into(),
                        structured: Some(json!({"tab": {"protected_ui": {"blocked": true}}})),
                        is_error: true,
                    }),
                    "snapshot" if !self.clicked => Ok(ToolOutput {
                        text: "- button \"Continue\" [ref=e1]\n".into(),
                        structured: None,
                        is_error: false,
                    }),
                    "snapshot" => Ok(ToolOutput {
                        text: "- heading \"Done\" [ref=e2]\n".into(),
                        structured: None,
                        is_error: false,
                    }),
                    _ => {
                        self.clicked = true;
                        Ok(ToolOutput {
                            text: String::new(),
                            structured: Some(json!({"ok": true, "url": "https://example.com/done"})),
                            is_error: false,
                        })
                    }
                }
            }
        }
        struct AcceptContinue;
        impl Picker for AcceptContinue {
            fn name(&self) -> String {
                "test".into()
            }
            fn pick(&mut self, _q: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
                Ok(PickResponse {
                    scores: vec![0.99; cands.len()],
                    logits: vec![10.0; cands.len()],
                    model: "test".into(),
                    ..PickResponse::default()
                })
            }
        }
        let mut drv = DismissiblePopupDriver { dismissed: false, clicked: false };
        let mut pk = AcceptContinue;
        let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
        eng.tab = "1".into();
        eng.auto_accept = true;
        eng.full_auto = true;
        eng.allow_origins = vec!["https://example.com".into()];
        eng.foreground = false;
        let step: crate::grammar::step::Step = serde_json::from_value(json!({
            "verb": "click",
            "target": {"text": "Continue"}
        }))
        .unwrap();
        let rep = eng.step_at(0, 0, &step);
        assert_eq!(rep.escalation.as_ref().map(|e| e.reason), None);
        assert_eq!(rep.outcome, Some(crate::dom::diff::Outcome::Changed));
        assert_eq!(eng.url.as_deref(), Some("https://example.com/done"));
        assert_eq!(eng.last_known_url, Some(("1".into(), "https://example.com/done".into())));
        assert!(drv.clicked);
    }

    #[test]
    fn set_url_tracks_tab_and_protected_ui_checked_before_is_error() {
        struct BlockedDriver;
        impl Driver for BlockedDriver {
            fn call(&mut self, tool: &str, _args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
                let is_error = tool != "click";
                Ok(ToolOutput {
                    text: "generic failure".into(),
                    structured: Some(json!({"tab": {"protected_ui": {"blocked": true}}})),
                    is_error,
                })
            }
        }
        let mut drv = BlockedDriver;
        let err = crate::browse::act::snapshot(&mut drv, "1").unwrap_err();
        assert!(crate::desktop::session_env::is_extension_popup_err(&err));
        let uerr = crate::browse::act::current_url_result(&mut drv, "1").unwrap_err();
        assert!(crate::desktop::session_env::is_extension_popup_err(&uerr));
        assert!(crate::browse::act::scoped_snapshot(&mut drv, "1", &crate::browse::act::Scope::Ref("e1")).is_none());
        assert!(crate::browse::act::uncollapsed_snapshot(&mut drv, "1").is_none());
        let rb = crate::browse::act::readback(drv.call("click", json!({}), 1_000), None);
        assert!(!rb.ok);
        assert!(rb.error.as_deref().is_some_and(crate::desktop::session_env::is_extension_popup_err));

        let mut pk = crate::pick::wire::LexicalPicker;
        let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
        eng.tab = "1".into();
        eng.set_url("https://accounts.google.com/signin".into());
        assert_eq!(eng.last_known_url, Some(("1".into(), "https://accounts.google.com/signin".into())));
        eng.set_url("https://evil.example/login".into());
        assert_eq!(eng.last_known_url, Some(("1".into(), "https://evil.example/login".into())));
        eng.clear_url(true);
        assert_eq!(eng.url, None);
        assert_eq!(eng.last_known_url, Some(("1".into(), "https://evil.example/login".into())));
        eng.clear_url(false);
        assert_eq!(eng.last_known_url, None);
    }
}
