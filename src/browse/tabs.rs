use super::act::Driver;
use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TabLocation {
    pub tab: String,
    pub title: String,
    pub window_pos: usize,
    pub window_count: usize,
}

fn id_str(v: &Value) -> Option<String> {
    match v {
        Value::Number(n) => Some(n.to_string()),
        Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        _ => None,
    }
}

fn window_key(item: &Value) -> Option<String> {
    item.get("window")
        .filter(|v| !v.is_null())
        .and_then(id_str)
        .map(|w| format!("w:{w}"))
        .or_else(|| {
            item.get("group")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(|g| format!("g:{g}"))
        })
}

pub fn tab_location(d: &mut dyn Driver, tab: &str) -> Option<TabLocation> {
    let out = d.call("tabs", json!({"action": "list"}), 3_000).ok()?;
    if out.is_error {
        return None;
    }
    let arr = out.structured.as_ref()?.get("tabs")?.as_array()?;
    let target = arr.iter().find(|item| id_str(&item["tab"]).as_deref() == Some(tab))?;
    let title = target["title"].as_str().unwrap_or_default().trim().to_string();
    let key = window_key(target);
    let siblings: Vec<&Value> = match key.as_deref() {
        Some(k) => arr.iter().filter(|item| window_key(item).as_deref() == Some(k)).collect(),
        None => vec![target],
    };
    let pos = siblings
        .iter()
        .position(|item| id_str(&item["tab"]).as_deref() == Some(tab))
        .map(|i| i + 1)
        .unwrap_or(1);
    Some(TabLocation {
        tab: tab.to_string(),
        title,
        window_pos: pos,
        window_count: siblings.len().max(1),
    })
}

#[cfg(test)]
pub fn close_group(d: &mut dyn Driver, group: &str) {
    let _ = d.call("tabs", json!({"action": "close", "group": group}), 5_000);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::client::{ClientError, ToolOutput};

    struct MockTabsDriver {
        response: Value,
        calls: Vec<(String, Value)>,
    }

    impl Driver for MockTabsDriver {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            self.calls.push((tool.to_string(), args));
            Ok(ToolOutput {
                text: String::new(),
                structured: Some(self.response.clone()),
                is_error: false,
            })
        }
    }

    #[test]
    fn computes_window_relative_positions_and_isolates_windows() {
        let mut d = MockTabsDriver {
            response: json!({"tabs": [
                {"tab": 100, "window": 1, "group": "pertinax", "title": "Google Flights"},
                {"tab": 200, "window": 2, "group": "other", "title": "Unrelated"},
                {"tab": 101, "window": 1, "group": "pertinax", "title": "Cape Air"},
                {"tab": 102, "window": 1, "group": "pertinax", "title": "Booking.com"}
            ]}),
            calls: Vec::new(),
        };
        let l1 = tab_location(&mut d, "100").unwrap();
        assert_eq!(l1, TabLocation { tab: "100".into(), title: "Google Flights".into(), window_pos: 1, window_count: 3 });
        let l2 = tab_location(&mut d, "101").unwrap();
        assert_eq!(l2, TabLocation { tab: "101".into(), title: "Cape Air".into(), window_pos: 2, window_count: 3 });
        let l3 = tab_location(&mut d, "102").unwrap();
        assert_eq!(l3, TabLocation { tab: "102".into(), title: "Booking.com".into(), window_pos: 3, window_count: 3 });
        let lo = tab_location(&mut d, "200").unwrap();
        assert_eq!(lo.window_pos, 1);
        assert_eq!(lo.window_count, 1);
        assert!(tab_location(&mut d, "999").is_none());
    }

    #[test]
    fn falls_back_to_group_and_closes_group() {
        let mut d = MockTabsDriver {
            response: json!({"tabs": [
                {"tab": "a", "group": "pertinax", "title": "First"},
                {"tab": "b", "group": "pertinax", "title": "Second"}
            ]}),
            calls: Vec::new(),
        };
        let loc = tab_location(&mut d, "b").unwrap();
        assert_eq!(loc.window_pos, 2);
        assert_eq!(loc.window_count, 2);
        close_group(&mut d, "pertinax");
        assert_eq!(d.calls.last().unwrap().0, "tabs");
        assert_eq!(d.calls.last().unwrap().1, json!({"action": "close", "group": "pertinax"}));
    }
}
