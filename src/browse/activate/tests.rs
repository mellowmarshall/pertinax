use super::*;
use crate::browse::client::{ClientError, ToolOutput};

struct Fake {
    replies: Vec<Value>,
    calls: Vec<Value>,
}

impl Driver for Fake {
    fn call(&mut self, _tool: &str, args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
        self.calls.push(args);
        let v = self.replies.remove(0);
        if let Some(t) = v.get("err").and_then(Value::as_str) {
            return Ok(ToolOutput { text: t.to_string(), structured: None, is_error: true });
        }
        Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false })
    }
}

fn fake(replies: Vec<Value>) -> Fake {
    Fake { replies, calls: Vec::new() }
}

#[test]
fn forced_trusted_click_only_when_actionable() {
    let mut d = fake(vec![json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": false})]);
    let p = probe(&mut d, "1", "e7").unwrap();
    assert!(p.actionable() && may_fallback("button", Some(&p)));
    for bad in [ClickProbe { uncovered: false, ..p }, ClickProbe { enabled: false, ..p }, ClickProbe { stable: false, ..p }, ClickProbe { visible: false, ..p }] {
        assert!(!bad.actionable() && !may_fallback("button", Some(&bad)));
    }
    assert!(!may_fallback("textbox", Some(&p)) && !may_fallback("button", None));
}

#[test]
fn actionability_js_covers_inert_disabled_opacity_collapse_and_frame_realm() {
    for js in [PROBE, ACTIVATE] {
        for needle in [":disabled", "[inert]", "aria-disabled=\"true\"", "'collapse'", "parseFloat(cs.opacity)>0", "D.elementFromPoint", "e.ownerDocument", "D.defaultView"] {
            assert!(js.contains(needle), "{needle} missing");
        }
    }
    assert!(ACTIVATE.find("not_actionable'};try{e.click()").is_some(), "re-check precedes click");
    assert!(ACTIVATE.contains("W.__pertinaxActing=false") && ACTIVATE.contains("W.location.href"));
}

#[test]
fn hit_counter_reads_the_element_realm() {
    let mut d = fake(vec![json!(0), json!(2)]);
    assert_eq!(delivered(&mut d, "1", "f1e3"), Some(false));
    assert_eq!(delivered(&mut d, "1", "f1e3"), Some(true));
    assert_eq!(d.calls[0]["ref"], "f1e3");
    assert!(d.calls[0]["expression"].as_str().unwrap().contains("ownerDocument.defaultView"));
}

#[test]
fn activation_outcomes_are_distinct_and_dialog_text_is_scrubbed() {
    let mut d = fake(vec![
        json!("done"),
        json!("not_actionable"),
        json!({"err": "A confirm dialog is open: \"Leave https://h/p?sid=9 now?\"."}),
        json!({"err": "No element"}),
        json!(true),
        json!({"res": "done", "url": "https://example.test/after"}),
    ]);
    assert_eq!(dom_activate(&mut d, "1", "e7"), Activation::Done);
    assert_eq!(dom_activate(&mut d, "1", "e7"), Activation::NotActionable);
    match dom_activate(&mut d, "1", "e7") {
        Activation::Dialog(t) => assert!(t.contains("confirm dialog") && !t.contains("sid=9"), "{t}"),
        other => panic!("{other:?}"),
    }
    assert!(matches!(dom_activate(&mut d, "1", "e7"), Activation::Error(_)));
    assert!(matches!(dom_activate(&mut d, "1", "e7"), Activation::Error(_)));
    assert_eq!(dom_activate_with_url(&mut d, "1", "e7"), (Activation::Done, Some("https://example.test/after".into())));
}

#[test]
fn fill_value_travels_as_arg_never_in_source() {
    let mut d = fake(vec![
        json!("ok"),
        json!("set"),
        json!(false),
        json!("fail"),
        json!({"err": "detached"}),
        json!(true),
        json!({"err": "detached"}),
        json!(false),
        json!("ok"),
    ]);
    assert_eq!(verify_fill(&mut d, "1", "e5", "textbox", "s3cr3t\"x"), FillCheck::Held);
    assert_eq!(d.calls[0]["ref"], "e5", "target ref is checked before activeElement");
    assert_eq!(verify_fill(&mut d, "1", "e5", "textbox", "x"), FillCheck::Set);
    assert_eq!(verify_fill(&mut d, "1", "e5", "searchbox", "x"), FillCheck::Failed);
    assert_eq!(verify_fill(&mut d, "1", "e5", "textbox", "x"), FillCheck::Held);
    assert!(d.calls[5].get("ref").is_none(), "activeElement fallback runs only when ref eval fails");
    assert_eq!(verify_fill(&mut d, "1", "e5", "textbox", "x"), FillCheck::Failed);
    assert_eq!(verify_fill(&mut d, "1", "e5", "textbox", "4111111111111111"), FillCheck::Held);
    assert_eq!(verify_fill(&mut d, "1", "e5", "combobox", "x"), FillCheck::Held);
    let mut ds = fake(vec![json!(true)]);
    assert_eq!(verify_fill(&mut ds, "1", "e2", "searchbox", "Pertinax"), FillCheck::Held);
    assert!(ds.calls[0].get("ref").is_none(), "searchbox checks activeElement before ref eval");
    assert_eq!(d.calls[0]["arg"], "s3cr3t\"x");
    assert_eq!(d.calls[0]["timeout"], json!(350));
    assert!(d.calls.iter().all(|c| !c["expression"].as_str().unwrap().contains("s3cr3t")));
    for needle in ["HTMLInputElement.prototype", "HTMLTextAreaElement.prototype", "return 'ok'"] {
        assert!(FILL_CHECK.contains(needle), "{needle}");
    }
    assert!(!FILL_CHECK.contains("getPrototypeOf") && !FILL_CHECK.contains("differs"), "stale values are repaired, not trusted");
}

#[test]
fn probes_sample_frames_and_fill_js_rechecks_actionability_and_text_types() {
    assert!(PROBE.contains("V.requestAnimationFrame(chk)") && PROBE.contains("fin(true),40") && PROBE.contains("fin(false),30") && !PROBE.contains("},60)})"));
    assert!(PROBE.contains("needs_trusted:nt") && PROBE.contains("onpointerdown") && PROBE.contains("data-radix-collection-item") && PROBE.contains("vx:q.left+q.width/2"));
    let pos_probe = ClickProbe { vx: Some(12.0), vy: Some(34.0), vw: Some(1280.0), vh: Some(720.0), w: Some(80.0), h: Some(30.0), outer_w: 1280.0, ..ClickProbe::default() };
    assert_eq!(pos_probe.viewport_pos().unwrap().vx, 12.0);
    assert!(ClickProbe::default().viewport_pos().is_none());
    for needle in ["!e.readOnly", "W.HTMLInputElement", "W.HTMLTextAreaElement", "requestAnimationFrame(()=>fin(true))", "fin(false),30)", "scrollIntoView", "uncovered,stable", "D.elementFromPoint"] {
        assert!(FILL_PROBE.contains(needle), "{needle}");
    }
    assert!(!FILL_PROBE.contains("uncovered:true"));
    for js in [FILL_PROBE, FILL_DIRECT] {
        assert!(js.contains("file|checkbox|radio|submit|button|reset|image|hidden|range|color"));
    }
    for needle in ["W.HTMLInputElement.prototype", "W.HTMLTextAreaElement.prototype", "{bubbles:true,composed:true}", "new Event('change'", "e.readOnly", "n(e.value)===n(v)"] {
        assert!(FILL_DIRECT.contains(needle), "{needle}");
    }
    let guard = FILL_DIRECT.find("!(visible&&enabled&&uncovered)").unwrap();
    assert!(guard < FILL_DIRECT.find("d.set.call(e,v)").unwrap(), "actionability re-checked before the value is set");
    assert!(FILL_CHECK.contains("{bubbles:true,composed:true}"));
    let mut d = fake(vec![json!({"connected": true, "visible": true, "enabled": false, "uncovered": true, "stable": true, "frames": false}), json!("set"), json!("skip")]);
    assert!(!probe_fill(&mut d, "1", "e5").unwrap().actionable());
    assert!(dom_fill(&mut d, "1", "e5", "pw\"1"));
    assert!(!dom_fill(&mut d, "1", "e5", "pw\"1"));
    assert!(d.calls[1..].iter().all(|c| c["arg"] == "pw\"1" && !c["expression"].as_str().unwrap().contains("pw\"1")));
    assert!(fillable("spinbutton") && !fillable("combobox"));
}

#[test]
fn label_choice_js_checks_guards_and_activation() {
    assert!(is_label_choice_role("radio") && is_label_choice_role("checkbox") && is_label_choice_role("switch"));
    assert!(!is_label_choice_role("button") && !is_label_choice_role("link") && !is_label_choice_role("textbox"));
    for js in [LABEL_VIEWPORT_POS, ACTIVATE_LABEL] {
        for needle in ["e.labels", "label[for=\"", "e.closest('label')", "lbl===e", "behavior:'instant'", "D.elementFromPoint", ":disabled", "[inert]", "aria-disabled"] {
            assert!(js.contains(needle), "{needle} missing");
        }
    }
    assert!(LABEL_VIEWPORT_POS.contains("W0!==W0.top"));
    assert!(ACTIVATE_LABEL.contains("lbl.click()"));
    let mut d = fake(vec![
        json!({"vx": 120.0, "vy": 240.0, "vw": 1280.0, "vh": 800.0, "w": 240.0, "h": 28.0, "outer_w": 1280.0}),
        json!(null),
        json!("done"),
        json!("not_actionable"),
    ]);
    assert_eq!(label_viewport_pos(&mut d, "1", "e4").unwrap().vx, 120.0);
    assert!(label_viewport_pos(&mut d, "1", "e4").is_none());
    assert_eq!(dom_click_label(&mut d, "1", "e4"), Activation::Done);
    assert_eq!(dom_click_label(&mut d, "1", "e4"), Activation::NotActionable);
}

#[test]
fn key_probe_and_dom_submit_handle_ref_active_dialog_and_skip() {
    for js in [DOM_SUBMIT_REF, DOM_SUBMIT_ACTIVE] {
        for needle in ["requestSubmit", "defaultPrevented", "f.target==='_self'", "HTMLButtonElement", "HTMLAnchorElement", ":disabled", "[inert]"] {
            assert!(js.contains(needle), "{needle} missing");
        }
    }
    let mut d = fake(vec![
        json!(true),
        json!(0),
        json!(2),
        json!({"res": "done", "nav": true, "url": "https://en.wikipedia.org/wiki/Main_Page"}),
        json!({"res": "done", "nav": false, "url": "https://en.wikipedia.org/wiki/Main_Page"}),
        json!({"res": "skip"}),
        json!({"err": "A confirm dialog is open: https://h/p?sid=9"}),
        json!(true),
    ]);
    assert!(arm_key_hit(&mut d, "1"));
    assert_eq!(key_delivered(&mut d, "1"), Some(false));
    assert_eq!(key_delivered(&mut d, "1"), Some(true));
    assert_eq!(
        dom_submit_with_url(&mut d, "1", Some("e2")),
        SubmitOutcome::Done { nav: true, url: Some("https://en.wikipedia.org/wiki/Main_Page".into()) }
    );
    assert_eq!(d.calls[3]["ref"], "e2");
    assert_eq!(
        dom_submit_with_url(&mut d, "1", None),
        SubmitOutcome::Done { nav: false, url: Some("https://en.wikipedia.org/wiki/Main_Page".into()) }
    );
    assert!(d.calls[4].get("ref").is_none());
    assert_eq!(dom_submit_with_url(&mut d, "1", None), SubmitOutcome::Skip);
    match dom_submit_with_url(&mut d, "1", None) {
        SubmitOutcome::Dialog(t) => assert!(t.contains("confirm dialog") && !t.contains("sid=9"), "{t}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(await_nav(&mut d, "1", "https://en.wikipedia.org/wiki/Main_Page"), Some(true));
}
