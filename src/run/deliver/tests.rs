use super::*;
use crate::browse::client::{ClientError, ToolOutput};
use serde_json::{Value, json};

const BEFORE: &str = "https://doc.rust-lang.org/std/";

#[derive(Default)]
struct Page {
    urls: Vec<Option<&'static str>>,
    settle: Option<Value>,
    fill_reply: &'static str,
    calls: Vec<(String, Value)>,
}

impl Driver for Page {
    fn call(&mut self, tool: &str, args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
        self.calls.push((tool.to_string(), args.clone()));
        let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
        let gone = || Ok(ToolOutput { text: "Execution context was destroyed".into(), structured: None, is_error: true });
        let expr = args["expression"].as_str().unwrap_or_default();
        match tool {
            "wait_for" => Ok(ToolOutput { text: String::new(), structured: Some(json!({})), is_error: false }),
            "fill" => Ok(ToolOutput { text: String::new(), structured: Some(json!({"filled": [{"target": "x"}], "url": BEFORE})), is_error: false }),
            "eval" if expr.contains("e.click()") => ok(json!("done")),
            "eval" if expr.contains("MutationObserver") => self.settle.clone().map_or_else(gone, ok),
            "eval" if expr.contains("'skip'") => ok(json!(self.fill_reply)),
            "eval" if expr == "location.href" => match self.urls.remove(0) {
                Some(u) => ok(json!(u)),
                None => gone(),
            },
            other => Err(ClientError::Protocol(format!("unexpected {other} {expr}"))),
        }
    }
}

fn starved(frames: bool) -> Option<ClickProbe> {
    Some(ClickProbe { connected: true, visible: true, enabled: true, uncovered: true, stable: true, frames, ..ClickProbe::default() })
}

fn click<'a>(role: &'a str, expect_url: Option<&'a str>) -> Delivery<'a> {
    Delivery { verb: Verb::Click, ref_id: Some("e4"), value: None, role, probe: starved(false), timeout_ms: 5_000, expect_url, natural: false }
}

fn tools(p: &Page) -> Vec<&str> {
    p.calls.iter().map(|(t, a)| if t == "wait_for" { a.get("urlRegex").map_or("wait_load", |_| "wait_url") } else { t.as_str() }).collect()
}

#[test]
fn button_click_reads_url_once_and_never_waits() {
    let mut p = Page { urls: vec![Some(BEFORE)], ..Page::default() };
    let rb = send(&mut p, "1", &click("button", None), Some(BEFORE));
    assert_eq!((rb.activation, rb.url_changed), (Some("dom_direct"), false));
    assert_eq!(tools(&p), vec!["eval", "eval"]);
}

#[test]
fn dom_mode_uses_direct_click_unless_needs_trusted_is_set() {
    let mut p_fast = Page { urls: vec![Some(BEFORE)], ..Page::default() };
    let fast_job = Delivery { verb: Verb::Click, ref_id: Some("e4"), value: None, role: "button", probe: starved(true), timeout_ms: 5_000, expect_url: None, natural: false };
    let rb = send(&mut p_fast, "1", &fast_job, Some(BEFORE));
    assert_eq!(rb.activation, Some("dom_direct"));
    assert_eq!(tools(&p_fast), vec!["eval", "eval"]);

    let trusted_probe = Some(ClickProbe { needs_trusted: true, ..starved(true).unwrap() });
    let trusted_job = Delivery { verb: Verb::Click, ref_id: Some("e4"), value: None, role: "button", probe: trusted_probe, timeout_ms: 5_000, expect_url: None, natural: false };
    assert!(!trusted_job.direct());
}

#[test]
fn link_mid_navigation_waits_for_load_then_reads_new_url() {
    let to = "https://doc.rust-lang.org/std/collections/index.html";
    let mut p = Page { urls: vec![None, Some(to)], ..Page::default() };
    let rb = send(&mut p, "1", &click("link", Some("collections")), Some(BEFORE));
    assert_eq!((rb.url.as_deref(), rb.url_changed), (Some(to), true));
    assert_eq!(tools(&p), vec!["eval", "eval", "wait_load", "eval"], "load is awaited once");
}

#[test]
fn slow_cross_origin_link_waits_for_expected_url() {
    let mut p = Page { urls: vec![Some("https://example.com/"), Some("https://www.iana.org/help/example-domains")], ..Page::default() };
    let rb = send(&mut p, "1", &click("link", Some("iana.org")), Some("https://example.com/"));
    assert!(rb.url_changed, "{rb:?}");
    let wait = p.calls.iter().find(|(t, a)| t == "wait_for" && a.get("urlRegex").is_some()).unwrap();
    assert_eq!((wait.1["urlRegex"].as_str(), wait.1["timeout"].as_u64()), (Some("iana\\.org"), Some(EXPECT_URL_WAIT_MS)));
    assert_eq!(tools(&p), vec!["eval", "eval", "wait_url", "eval", "wait_load"]);
}

#[test]
fn same_page_hash_link_matches_without_waiting() {
    let wiki = "https://en.wikipedia.org/wiki/Rust_(programming_language)";
    let mut p = Page { urls: vec![Some("https://en.wikipedia.org/wiki/Rust_(programming_language)#History")], ..Page::default() };
    let rb = send(&mut p, "1", &click("link", Some("#History")), Some(wiki));
    assert!(rb.url_changed);
    assert_eq!(tools(&p), vec!["eval", "eval"], "hash-only change needs no wait");
}

#[test]
fn link_without_expectation_settles_briefly_only_while_url_is_unchanged() {
    let mut p = Page { urls: vec![Some(BEFORE)], settle: Some(json!(false)), ..Page::default() };
    let rb = send(&mut p, "1", &click("link", None), Some(BEFORE));
    assert!(!rb.url_changed);
    assert_eq!(tools(&p), vec!["eval", "eval", "eval"]);
    assert_eq!(p.calls[2].1["arg"], BEFORE, "before url travels as arg");
    let mut p = Page { urls: vec![Some(BEFORE), None, Some("https://h/next")], settle: None, ..Page::default() };
    let rb = send(&mut p, "1", &click("link", None), Some(BEFORE));
    assert_eq!((rb.url.as_deref(), rb.url_changed), (Some("https://h/next"), true));
}

fn fill<'a>(role: &'a str, frames: bool) -> Delivery<'a> {
    Delivery { verb: Verb::Fill, ref_id: Some("e5"), value: Some("ada@x.test\"s3cr3t"), role, probe: starved(frames), timeout_ms: 5_000, expect_url: None, natural: false }
}

#[test]
fn starved_text_field_is_filled_directly_with_value_as_arg() {
    let mut p = Page { fill_reply: "set", ..Page::default() };
    let rb = send(&mut p, "1", &fill("textbox", false), Some(BEFORE));
    assert_eq!((rb.ok, rb.filled, rb.activation), (true, true, Some("dom_fill_direct")));
    assert_eq!(tools(&p), vec!["eval"]);
    assert_eq!(p.calls[0].1["arg"], "ada@x.test\"s3cr3t");
    assert!(!p.calls[0].1["expression"].as_str().unwrap().contains("s3cr3t"));
    assert!(!serde_json::to_string(&rb).unwrap().contains("s3cr3t"));
    let mut rb2 = rb.clone();
    check_fill(&mut p, "1", &fill("textbox", false), &mut rb2);
    assert_eq!((rb2, p.calls.len()), (rb, 1), "direct fill is not re-verified");
}

#[test]
fn painting_tabs_and_refused_direct_fills_use_trusted_fill() {
    for (role, frames, reply, want) in [("textbox", true, "set", vec!["fill"]), ("textbox", false, "skip", vec!["eval", "fill"]), ("textbox", false, "fail", vec!["eval", "fill"]), ("combobox", false, "set", vec!["fill"]), ("searchbox", false, "set", vec!["fill"])] {
        let mut p = Page { fill_reply: reply, ..Page::default() };
        let rb = send(&mut p, "1", &fill(role, frames), Some(BEFORE));
        assert_eq!((rb.activation, tools(&p)), (None, want), "{role} {frames} {reply}");
    }
}

#[test]
fn natural_fill_clicks_and_types_key_by_key_without_browse_fill() {
    struct NatPage {
        existing: &'static str,
        calls: Vec<(String, Value)>,
    }
    impl Driver for NatPage {
        fn call(&mut self, tool: &str, args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
            self.calls.push((tool.to_string(), args.clone()));
            let out = match tool {
                "click" => json!({"clicked": "textbox", "url": BEFORE}),
                "eval" => json!({"value": {"focused": true, "val": self.existing}}),
                "press" => json!({"url": BEFORE}),
                "type" => json!({"url": BEFORE}),
                other => return Err(ClientError::Protocol(format!("unexpected {other}"))),
            };
            Ok(ToolOutput { text: String::new(), structured: Some(out), is_error: false })
        }
    }
    let job = Delivery { verb: Verb::Fill, ref_id: Some("e5"), value: Some("Ada"), role: "textbox", probe: starved(false), timeout_ms: 5_000, expect_url: None, natural: true };
    let mut empty = NatPage { existing: "", calls: Vec::new() };
    let rb = send(&mut empty, "1", &job, Some(BEFORE));
    assert!(rb.ok && rb.filled && rb.activation.is_none());
    let names: Vec<&str> = empty.calls.iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(names, vec!["click", "eval", "type"]);
    assert!(empty.calls[2].1.get("delay").is_none(), "no extra delay stacked on humanInput: {:?}", empty.calls[2].1);
    assert!(empty.calls[1].1["expression"].as_str().unwrap().contains("ownerDocument.activeElement"));

    let mut pre = NatPage { existing: "old", calls: Vec::new() };
    let rb2 = send(&mut pre, "1", &job, Some(BEFORE));
    assert!(rb2.ok && rb2.filled && rb2.activation.is_none());
    let names2: Vec<&str> = pre.calls.iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(names2, vec!["click", "eval", "press", "press", "type"]);
    assert_eq!(pre.calls[2].1["key"], json!("Control+A"));
    assert_eq!(pre.calls[3].1["key"], json!("Backspace"));
}

#[test]
fn natural_fill_chunks_long_text_and_aborts_on_mid_typing_stop() {
    struct StopAfterChunk {
        typed: Vec<String>,
        guard: Option<crate::browse::overlay::latch::TestLatchGuard>,
    }
    impl Driver for StopAfterChunk {
        fn call(&mut self, tool: &str, args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
            let out = match tool {
                "click" => json!({"clicked": "textbox", "url": BEFORE}),
                "eval" => json!({"value": {"focused": true, "val": ""}}),
                "type" => {
                    self.typed.push(args["text"].as_str().unwrap_or_default().to_string());
                    self.guard = Some(crate::browse::overlay::latch::TestLatchGuard::stopped());
                    json!({"url": BEFORE})
                }
                other => return Err(ClientError::Protocol(format!("unexpected {other}"))),
            };
            Ok(ToolOutput { text: String::new(), structured: Some(out), is_error: false })
        }
    }
    let job = Delivery { verb: Verb::Fill, ref_id: Some("e5"), value: Some("hello world 12345"), role: "textbox", probe: starved(false), timeout_ms: 5_000, expect_url: None, natural: true };
    let mut page = StopAfterChunk { typed: Vec::new(), guard: None };
    let rb = send(&mut page, "1", &job, Some(BEFORE));
    assert!(rb.user_stopped && !rb.ok);
    assert_eq!(page.typed, vec!["hello "]);
}

#[test]
fn natural_fill_guards_against_stolen_focus_without_typing() {
    struct StolenPage {
        dom_reply: &'static str,
        calls: Vec<(String, Value)>,
    }
    impl Driver for StolenPage {
        fn call(&mut self, tool: &str, args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
            self.calls.push((tool.to_string(), args.clone()));
            let expr = args["expression"].as_str().unwrap_or_default();
            let out = match tool {
                "click" => json!({"clicked": "textbox", "url": BEFORE}),
                "eval" if expr.contains("ownerDocument.activeElement") => json!({"value": {"focused": false, "val": ""}}),
                "eval" if expr.contains("'skip'") => json!({"value": self.dom_reply}),
                other => return Err(ClientError::Protocol(format!("unexpected {other} {expr}"))),
            };
            Ok(ToolOutput { text: String::new(), structured: Some(out), is_error: false })
        }
    }
    let job = Delivery { verb: Verb::Fill, ref_id: Some("e137"), value: Some("Ada"), role: "textbox", probe: starved(false), timeout_ms: 5_000, expect_url: None, natural: true };

    let mut ok_page = StolenPage { dom_reply: "set", calls: Vec::new() };
    let rb = send(&mut ok_page, "1", &job, Some(BEFORE));
    assert!(rb.ok && rb.filled && rb.activation == Some("dom_fill_focus_guard"));
    assert_eq!(tools(&Page::default()), Vec::<&str>::new());
    let names: Vec<&str> = ok_page.calls.iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(names, vec!["click", "eval", "eval"]);
    assert_eq!(ok_page.calls[2].1["ref"], "e137");
    assert_eq!(ok_page.calls[2].1["arg"], "Ada");

    let mut fail_page = StolenPage { dom_reply: "fail", calls: Vec::new() };
    let rb_fail = send(&mut fail_page, "1", &job, Some(BEFORE));
    assert!(!rb_fail.ok && !rb_fail.filled);
    assert_eq!(rb_fail.error.as_deref(), Some("focus stolen from target input"));
    let names_fail: Vec<&str> = fail_page.calls.iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(names_fail, vec!["click", "eval", "eval"]);
}

#[test]
fn dom_enter_submits_form_when_key_dropped_and_keeps_trusted_when_delivered() {
    struct KeyPage {
        hits: u64,
        submit: Value,
        nav_result: Option<bool>,
        after_url: &'static str,
        calls: Vec<(String, Value)>,
    }
    impl Driver for KeyPage {
        fn call(&mut self, tool: &str, args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
            self.calls.push((tool.to_string(), args.clone()));
            let expr = args["expression"].as_str().unwrap_or_default();
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            match tool {
                "press" => Ok(ToolOutput { text: String::new(), structured: Some(json!({"pressed": ["Enter"], "url": BEFORE})), is_error: false }),
                "wait_for" => Ok(ToolOutput { text: String::new(), structured: Some(json!({})), is_error: false }),
                "eval" if expr.contains("__pertinaxKeyHitsArmed") || expr.contains("addEventListener('keydown'") => ok(json!(true)),
                "eval" if expr.contains("__pertinaxKeyHits") => ok(json!(self.hits)),
                "eval" if expr.contains("requestSubmit") => ok(self.submit.clone()),
                "eval" if expr.contains("pagehide") => match self.nav_result {
                    Some(b) => ok(json!(b)),
                    None => Ok(ToolOutput { text: "Execution context was destroyed".into(), structured: None, is_error: true }),
                },
                "eval" if expr == "location.href" => ok(json!(self.after_url)),
                other => Err(ClientError::Protocol(format!("unexpected {other} {expr}"))),
            }
        }
    }

    let job = Delivery { verb: Verb::Press, ref_id: Some("e2"), value: Some("Enter"), role: "searchbox", probe: None, timeout_ms: 5_000, expect_url: None, natural: false };

    let mut dropped = KeyPage {
        hits: 0,
        submit: json!({"res": "done", "nav": true, "url": BEFORE}),
        nav_result: None,
        after_url: "https://doc.rust-lang.org/std/?search=vec",
        calls: Vec::new(),
    };
    let rb = send(&mut dropped, "1", &job, Some(BEFORE));
    assert!(rb.ok && rb.url_changed && rb.activation == Some("dom_submit_fallback"), "{rb:?}");
    assert_eq!(rb.url.as_deref(), Some("https://doc.rust-lang.org/std/?search=vec"));
    let names: Vec<&str> = dropped.calls.iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(names, vec!["eval", "press", "eval", "eval", "eval", "eval", "wait_for"]);

    let mut delivered_ok = KeyPage { hits: 1, submit: json!({"res": "skip"}), nav_result: Some(false), after_url: BEFORE, calls: Vec::new() };
    let rb2 = send(&mut delivered_ok, "1", &job, Some(BEFORE));
    assert!(rb2.ok && rb2.activation.is_none() && !rb2.url_changed);
    assert_eq!(delivered_ok.calls.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(), vec!["eval", "press", "eval"]);

    let mut no_form = KeyPage { hits: 0, submit: json!({"res": "skip"}), nav_result: Some(false), after_url: BEFORE, calls: Vec::new() };
    let rb3 = send(&mut no_form, "1", &job, Some(BEFORE));
    assert!(!rb3.ok && rb3.error.as_deref() == Some("key event was not delivered to background tab"));

    let nat_job = Delivery { natural: true, ..job };
    let mut nat = KeyPage { hits: 0, submit: json!({"res": "skip"}), nav_result: Some(false), after_url: BEFORE, calls: Vec::new() };
    let rb4 = send(&mut nat, "1", &nat_job, Some(BEFORE));
    assert!(rb4.ok && rb4.activation.is_none());
    assert_eq!(nat.calls.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(), vec!["press"]);
}
