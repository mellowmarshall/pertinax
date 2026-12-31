use super::*;

fn ok(s: Value) -> Result<ToolOutput, ClientError> {
    Ok(ToolOutput { text: String::new(), structured: Some(s), is_error: false })
}

#[test]
fn readback_from_real_fill_shape_hides_nothing_but_flags_fill() {
    let rb = readback(ok(json!({"filled": [{"target": "textbox \"Card holder\" (e3)", "value": "Ada"}], "url": "http://h/x?token=t0k"})), Some("http://h/x?token=t0k"));
    assert!(rb.ok && rb.filled && !rb.url_changed);
    let out = serde_json::to_string(&rb).unwrap();
    assert!(!out.contains("Ada") && !out.contains("t0k"), "{out}");
    let rb = readback(Ok(ToolOutput { text: "Navigation to https://h/p?sid=zz9 failed".into(), structured: None, is_error: true }), None);
    let out = serde_json::to_string(&rb).unwrap();
    assert!(out.contains(r#""error":{"untrusted":"Navigation to https://h/p failed"}"#), "{out}");
    let rb = readback(ok(json!({"url": "http://h/x", "dialog": {"type": "confirm"}})), None);
    assert!(serde_json::to_string(&rb).unwrap().contains(r#""dialog":{"untrusted":"confirm"}"#));
}

#[test]
fn readback_detects_dialog_newtab_challenge_and_nav() {
    let rb = readback(ok(json!({"url": "http://h/y", "dialog": {"type": "confirm", "message": "x"}, "newTabs": [1], "challenge": "captcha"})), Some("http://h/x"));
    assert_eq!(rb.dialog.as_deref(), Some("confirm"));
    assert_eq!(rb.new_tabs, 1);
    assert_eq!(rb.opened_tabs, vec![OpenedTab { tab: "1".into(), url: None }]);
    assert_eq!(rb.challenge.as_deref(), Some("captcha"));
    assert!(rb.url_changed);
}

#[test]
fn readback_parses_string_and_object_new_tabs_and_lists_children() {
    let rb_str = readback(ok(json!({"url": "http://h/x", "newTabs": ["42"]})), None);
    assert_eq!(rb_str.new_tabs, 1);
    assert_eq!(rb_str.opened_tabs, vec![OpenedTab { tab: "42".into(), url: None }]);

    let rb_obj = readback(ok(json!({"url": "http://h/x", "newTabs": [{"tab": 99, "url": "https://enroll.example.gov/hix/?sid=secret"}]})), None);
    assert_eq!(rb_obj.new_tabs, 1);
    assert_eq!(rb_obj.opened_tabs[0].tab, "99");
    let serialized = serde_json::to_string(&rb_obj).unwrap();
    assert!(!serialized.contains("secret"), "{serialized}");

    let rb_num = readback(ok(json!({"url": "http://h/x", "newTabs": 2})), None);
    assert_eq!(rb_num.new_tabs, 2);
    assert!(rb_num.opened_tabs.is_empty());

    struct TabsDriver;
    impl Driver for TabsDriver {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            assert_eq!(tool, "tabs");
            assert_eq!(args["action"], json!("list"));
            assert_eq!(args["group"], json!("pertinax"));
            Ok(ToolOutput {
                text: String::new(),
                structured: Some(json!({"tabs": [
                    {"tab": 10, "url": "https://portal.example.gov/explore"},
                    {"tab": 11, "opener": 10, "url": "https://enroll.example.gov/prescreener/"},
                    {"tab": 12, "opener": 99, "url": "https://other.test/"},
                    {"tab": "13", "opener": "10", "url": "https://enroll.example.gov/hix/"}
                ]})),
                is_error: false,
            })
        }
    }
    let mut d = TabsDriver;
    assert_eq!(
        tabs::list_child_tabs(&mut d, "10"),
        vec![
            OpenedTab { tab: "11".into(), url: Some("https://enroll.example.gov/prescreener/".into()) },
            OpenedTab { tab: "13".into(), url: Some("https://enroll.example.gov/hix/".into()) },
        ]
    );
}

#[test]
fn readback_classifies_tool_errors() {
    let rb = readback(Ok(ToolOutput { text: "Timeout 3000ms exceeded".into(), structured: None, is_error: true }), None);
    assert!(rb.timed_out && !rb.ok);
    let rb = readback(Err(ClientError::Timeout), None);
    assert!(rb.timed_out);
}

struct CaptureDriver(Option<Value>);
impl Driver for CaptureDriver {
    fn call(&mut self, _tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
        self.0 = Some(args);
        Ok(ToolOutput { text: String::new(), structured: Some(json!({"tab": "7", "url": "https://httpbin.org/"})), is_error: false })
    }
}

#[test]
fn open_tab_filters_desktop_and_star_origins() {
    let mut d = CaptureDriver(None);
    tabs::open_tab_opts(&mut d, "https://httpbin.org/", &["https://httpbin.org".into(), "app://org.gnome.calculator".into()], false).unwrap();
    assert_eq!(d.0.unwrap()["allowedOrigins"], json!(["https://httpbin.org"]));
    let mut d2 = CaptureDriver(None);
    tabs::open_tab_opts(&mut d2, "https://httpbin.org/", &["*".into(), "app://gnome-calculator".into()], true).unwrap();
    let captured = d2.0.unwrap();
    assert!(captured.get("allowedOrigins").is_none());
    assert_eq!(captured["waitUntil"], json!("domcontentloaded"));
    assert_eq!(captured["timeout"], json!(12_000));
    assert_eq!(captured["keepVisible"], json!(true));
    assert_eq!(captured["newWindow"], json!(true));

    struct ExistingGroupDriver(Option<Value>);
    impl Driver for ExistingGroupDriver {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            if tool == "tabs" {
                return Ok(ToolOutput {
                    text: String::new(),
                    structured: Some(json!({"tabs": [{"tab": 42, "group": "pertinax"}]})),
                    is_error: false,
                });
            }
            self.0 = Some(args);
            Ok(ToolOutput { text: String::new(), structured: Some(json!({"tab": "43", "url": "https://httpbin.org/"})), is_error: false })
        }
    }
    let mut d3 = ExistingGroupDriver(None);
    tabs::open_tab_opts(&mut d3, "https://httpbin.org/", &["*".into()], true).unwrap();
    let reused = d3.0.unwrap();
    assert_eq!(reused["keepVisible"], json!(true));
    assert!(reused.get("newWindow").is_none());
}

#[test]
fn navigate_tab_reuses_existing_tab_without_new_window() {
    let mut d = CaptureDriver(None);
    let final_url = tabs::navigate_tab(&mut d, "7", "https://docs.python.org/3/").unwrap();
    assert_eq!(final_url, "https://httpbin.org/");
    let captured = d.0.unwrap();
    assert_eq!(captured["tab"], json!("7"));
    assert_eq!(captured["url"], json!("https://docs.python.org/3/"));
    assert_eq!(captured["waitUntil"], json!("domcontentloaded"));
    assert_eq!(captured["timeout"], json!(12_000));
    assert!(captured.get("newWindow").is_none());
}

#[test]
fn normalize_key_maps_common_aliases() {
    assert_eq!(normalize_key("ENTER"), "Enter");
    assert_eq!(normalize_key("ESC"), "Escape");
    assert_eq!(normalize_key("TAB"), "Tab");
    assert_eq!(normalize_key("ArrowDown"), "ArrowDown");
    assert_eq!(normalize_key("space"), " ");
    assert_eq!(normalize_key("a"), "a");
}
