use super::Engine;
use crate::browse::act::Readback;
use crate::desktop::{login_popup, session_env};
use crate::run::deliver::{self, Delivery};
use crate::run::escalate::Reason;

impl Engine<'_> {
    pub(super) fn try_handle_extension_popup(&mut self) -> login_popup::PopupOutcome {
        // Use explicit plan_goal only; never let LLM-generated brain_summary trigger auto-select.
        let hint = self
            .plan_goal
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        login_popup::handle_popup(
            self.driver,
            &self.tab,
            self.desktop.as_ref(),
            self.web_window_id,
            self.url.as_deref(),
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
                    // Autofill may have filled, submitted, or navigated; force caller to re-observe.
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
        eng.refresh_url();
        assert_eq!(eng.url.as_deref(), Some("https://accounts.google.com/signin"));

        let mut drv2 = UrlStateDriver { url_err: "no tab with id 1", click_err: "", snap_err: "" };
        eng.driver = &mut drv2;
        eng.refresh_url();
        assert_eq!(eng.url, None);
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
}
