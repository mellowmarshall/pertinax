use super::context::ActiveTarget;
use crate::browse::act;
use crate::browse::client::BrowseClient;
use crate::desktop::gnome::{DesktopSnapshot, DesktopWindow, GnomeDesktop};
use serde_json::{Value, json};

const MAX_FALLBACK_CANDS: usize = 15;

pub(super) struct FallbackSurfaceCtx {
    pub(super) surface: String,
    pub(super) url: Option<String>,
    pub(super) tab: Option<String>,
    pub(super) app: Option<String>,
    pub(super) page_text: Option<String>,
    pub(super) candidates: Vec<Value>,
}

fn mark_rejected(cands: &mut [Value], reason: &str) {
    if reason != "user_rejected_choices" {
        return;
    }
    for v in cands {
        if let Some(obj) = v.as_object_mut() {
            obj.insert("rejected".into(), json!(true));
        }
    }
}

fn is_web_interactive(role: &str) -> bool {
    matches!(
        role,
        "link" | "button" | "textbox" | "searchbox" | "combobox" | "spinbutton" | "tab" | "menuitem" | "checkbox" | "radio" | "switch"
    )
}

fn is_desktop_interactive(role: &str) -> bool {
    matches!(
        role,
        "button"
            | "textbox"
            | "searchbox"
            | "spinbutton"
            | "combobox"
            | "checkbox"
            | "radio"
            | "switch"
            | "tab"
            | "menu"
            | "menuitem"
            | "menuitemcheckbox"
            | "menuitemradio"
            | "option"
            | "treeitem"
            | "listbox"
            | "listitem"
            | "cell"
            | "gridcell"
            | "row"
            | "slider"
            | "link"
            | "terminal"
    )
}

fn is_desktop_chrome_role(role: &str) -> bool {
    matches!(role, "menu" | "menuitem" | "menuitemcheckbox" | "menuitemradio")
}

fn desktop_cand_json(cand: &crate::dom::candidates::Candidate, coord: &Option<(i64, i64)>) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("id".into(), json!(cand.id));
    obj.insert("role".into(), json!(cand.role));
    obj.insert("name".into(), json!(cand.name.trim()));
    if !cand.ancestor.trim().is_empty() {
        obj.insert("ancestor".into(), json!(cand.ancestor.trim()));
    }
    if !cand.state.trim().is_empty() {
        obj.insert("state".into(), json!(cand.state.trim()));
    }
    if let Some(val) = cand.value.as_deref().filter(|s| !s.is_empty()) {
        obj.insert("value".into(), json!(val));
    }
    if let Some((x, y)) = coord {
        obj.insert("x".into(), json!(x));
        obj.insert("y".into(), json!(y));
    }
    Value::Object(obj)
}

pub(super) fn enrich_desktop_candidates(snap: &DesktopSnapshot, mut cands: Vec<Value>, reason: &str) -> Vec<Value> {
    mark_rejected(&mut cands, reason);
    for v in &mut cands {
        let Some(id) = v.get("id").and_then(Value::as_str).map(String::from) else { continue };
        if let Some((cand, coord)) = snap.candidates.iter().zip(snap.coords.iter()).find(|(c, _)| c.id == id)
            && let Some(obj) = v.as_object_mut()
        {
            if let Some((x, y)) = coord {
                obj.entry("x".to_string()).or_insert_with(|| json!(x));
                obj.entry("y".to_string()).or_insert_with(|| json!(y));
            }
            if let Some(val) = cand.value.as_deref().filter(|s| !s.is_empty()) {
                obj.entry("value".to_string()).or_insert_with(|| json!(val));
            }
        }
    }
    if cands.len() >= 8 && reason != "user_rejected_choices" {
        return cands;
    }
    let mut seen: Vec<String> = cands
        .iter()
        .filter_map(|v| v.get("id").and_then(Value::as_str).map(String::from))
        .collect();
    for include_chrome in [false, true] {
        for (cand, coord) in snap.candidates.iter().zip(snap.coords.iter()) {
            if cands.len() >= MAX_FALLBACK_CANDS {
                break;
            }
            let nm = cand.name.trim();
            if nm.is_empty() || seen.iter().any(|id| id == &cand.id) || !is_desktop_interactive(&cand.role) {
                continue;
            }
            if is_desktop_chrome_role(&cand.role) != include_chrome {
                continue;
            }
            seen.push(cand.id.clone());
            cands.push(desktop_cand_json(cand, coord));
        }
    }
    cands
}

fn enrich_web_candidates(b: &mut BrowseClient, tab: &str, mut cands: Vec<Value>, reason: &str) -> Vec<Value> {
    mark_rejected(&mut cands, reason);
    if (cands.len() < 8 || reason == "user_rejected_choices")
        && let Ok((snap, _)) = act::snapshot(b, tab)
    {
        let mut seen: Vec<String> = cands
            .iter()
            .filter_map(|v| v.get("id").and_then(Value::as_str).map(String::from))
            .collect();
        for el in snap.elements {
            if cands.len() >= MAX_FALLBACK_CANDS {
                break;
            }
            let nm = el.name.trim();
            if nm.is_empty() || seen.iter().any(|id| id == &el.ref_id) || !is_web_interactive(&el.role) {
                continue;
            }
            seen.push(el.ref_id.clone());
            cands.push(json!({
                "id": el.ref_id,
                "role": el.role,
                "name": nm,
                "ancestor": el.ancestor.trim()
            }));
        }
    }
    cands
}

fn collect_desktop(win: &DesktopWindow, desktop: Option<&GnomeDesktop>, existing: Vec<Value>, reason: &str) -> FallbackSurfaceCtx {
    let candidates = match desktop.and_then(|d| d.snapshot_window(win).ok()) {
        Some(snap) => enrich_desktop_candidates(&snap, existing, reason),
        None => {
            let mut c = existing;
            mark_rejected(&mut c, reason);
            c
        }
    };
    FallbackSurfaceCtx {
        surface: "desktop".into(),
        url: None,
        tab: None,
        app: Some(win.app_name.clone()),
        page_text: None,
        candidates,
    }
}

pub(super) fn collect(
    active: &ActiveTarget,
    browse: Option<&mut BrowseClient>,
    desktop: Option<&GnomeDesktop>,
    last_tab: Option<&str>,
    last_desktop: Option<&DesktopWindow>,
    existing: Vec<Value>,
    reason: &str,
) -> FallbackSurfaceCtx {
    match active {
        ActiveTarget::Desktop(win) => collect_desktop(win, desktop, existing, reason),
        ActiveTarget::Web { tab, .. } => {
            if let Some(b) = browse {
                let candidates = enrich_web_candidates(b, tab, existing, reason);
                return FallbackSurfaceCtx {
                    surface: "web".into(),
                    url: act::current_url(b, tab),
                    tab: Some(tab.clone()),
                    app: None,
                    page_text: act::probe::page_text(b, tab),
                    candidates,
                };
            }
            let mut candidates = existing;
            mark_rejected(&mut candidates, reason);
            FallbackSurfaceCtx {
                surface: "web".into(),
                url: None,
                tab: Some(tab.clone()),
                app: None,
                page_text: None,
                candidates,
            }
        }
        ActiveTarget::None => {
            if let (Some(tab), Some(b)) = (last_tab, browse) {
                let candidates = enrich_web_candidates(b, tab, existing, reason);
                return FallbackSurfaceCtx {
                    surface: "web".into(),
                    url: act::current_url(b, tab),
                    tab: Some(tab.to_string()),
                    app: None,
                    page_text: act::probe::page_text(b, tab),
                    candidates,
                };
            }
            if let Some(win) = last_desktop {
                return collect_desktop(win, desktop, existing, reason);
            }
            let mut candidates = existing;
            mark_rejected(&mut candidates, reason);
            FallbackSurfaceCtx {
                surface: "desktop".into(),
                url: None,
                tab: None,
                app: None,
                page_text: None,
                candidates,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desktop::atspi_parse::parse_tree_markdown_with_coords;

    fn sample_win() -> DesktopWindow {
        DesktopWindow {
            pid: 1,
            window_id: 2,
            app_name: "GIMP".into(),
            wm_class: "gimp".into(),
            title: "Brightness-Contrast".into(),
            x: 0,
            y: 0,
            w: 600,
            h: 400,
            focused: true,
            minimized: false,
        }
    }

    #[test]
    fn enriches_desktop_candidates_with_inferred_labels_coords_and_values() {
        let tree = "\
[0] application \"GIMP\" path=[]
  [1] frame \"Brightness-Contrast\" @(300,200) path=[0]
    [2] label \"Contrast:\" @(120,210) path=[0,0]
    [3] spin button \"0\" @(240,210) path=[0,1]
    [4] push button \"OK\" actions=['click'] @(280,280) path=[0,2]
";
        let (candidates, coords): (Vec<_>, Vec<_>) = parse_tree_markdown_with_coords(tree).into_iter().unzip();
        let snap = DesktopSnapshot { window: sample_win(), snapshot_id: "g-2".into(), candidates, coords, truncated: false, raw_element_count: 0, null_children: 0 };
        let out = enrich_desktop_candidates(&snap, vec![json!({"id": "4", "role": "button", "name": "OK"})], "user_rejected_choices");
        assert_eq!(out.len(), 2);
        assert_eq!(out[0]["rejected"], json!(true));
        assert_eq!(out[0]["x"], json!(280));
        assert_eq!(out[0]["y"], json!(280));
        assert_eq!(out[1]["id"], json!("3"));
        assert_eq!(out[1]["role"], json!("spinbutton"));
        assert_eq!(out[1]["name"], json!("Contrast"));
        assert_eq!(out[1]["value"], json!("0"));
        assert_eq!(out[1]["x"], json!(240));
        assert_eq!(out[1]["y"], json!(210));
    }

    #[test]
    fn prioritizes_dialog_controls_ahead_of_menubar_chrome_and_keeps_menus_and_cells() {
        let mut tree = String::from("[0] application \"Calc\" path=[]\n  [1] frame \"Calc\" path=[0]\n");
        for i in 0..16 {
            tree.push_str(&format!("    [{}] menu \"M{i}\" path=[0,{i}]\n", 10 + i));
        }
        tree.push_str("    [40] table cell \"A1\" path=[0,20]\n");
        tree.push_str("    [41] spin button \"0\" path=[0,21]\n");
        let (candidates, coords): (Vec<_>, Vec<_>) = parse_tree_markdown_with_coords(&tree).into_iter().unzip();
        let snap = DesktopSnapshot { window: sample_win(), snapshot_id: "g-2".into(), candidates, coords, truncated: false, raw_element_count: 0, null_children: 0 };
        let out = enrich_desktop_candidates(&snap, Vec::new(), "no_candidate");
        assert_eq!(out.len(), MAX_FALLBACK_CANDS);
        assert_eq!(out[0]["id"], json!("40"));
        assert_eq!(out[0]["role"], json!("cell"));
        assert_eq!(out[1]["id"], json!("41"));
        assert_eq!(out[2]["role"], json!("menu"));
    }
}
