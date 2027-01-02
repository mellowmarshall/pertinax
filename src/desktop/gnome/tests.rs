use super::super::atspi_parse::{parse_tree_markdown, parse_tree_markdown_with_coords};
use super::*;

#[test]
fn parses_gnome_windows_and_matches_normalized_names() {
    let raw = json!({"windows": [
        {"id": 11, "pid": 42, "app": "Calculator", "wm_class": "org.gnome.Calculator", "title": "Calculator", "x": 100, "y": 80, "w": 360, "h": 540, "focused": true, "minimized": false}
    ]});
    let wins = parse_windows(&raw);
    assert_eq!(wins.len(), 1);
    assert_eq!(wins[0].window_id, 11);
    assert_eq!(match_window(&wins, "gnome-calculator").unwrap().window_id, 11);
    assert_eq!(match_window(&wins, "org.gnome.Calculator").unwrap().window_id, 11);
}

#[test]
fn parses_atspi_tree_markdown_with_roles_values_bounds_and_ancestors() {
    let tree = "\
[0] application \"Calculator\" path=[]
  [1] frame \"Calculator\" @(280,350) path=[0]
  [2] text \"\" value=\"7+5\" @(280,150) path=[0,0]
  [3] panel \"\" path=[0,1]
    [4] push button \"7\" actions=['click'] @(180,260) path=[0,1,0]
    [5] label \"7\" actions=['clipboard.copy'] @(180,260) path=[0,1,0,0]
    [6] check box \"Scientific\" actions=['toggle'] @(220,260) path=[0,1,1]
    [7] panel \"\" path=[0,1,2]
";
    let cands = parse_tree_markdown(tree);
    assert_eq!(cands.len(), 3);
    assert_eq!(cands[0].role, "textbox");
    assert_eq!(cands[0].value.as_deref(), Some("7+5"));
    assert_eq!(cands[0].ancestor, "Calculator");
    assert_eq!(cands[1].id, "4");
    assert_eq!(cands[1].role, "button");
    assert_eq!(cands[1].name, "7");
    assert_eq!(cands[1].ancestor, "Calculator");
    assert_eq!(cands[1].state, "");
    assert_eq!(cands[2].role, "checkbox");
}

#[test]
fn attaches_sibling_and_row_labels_normalizes_roles_and_extracts_coords() {
    let tree = "\
[0] application \"GIMP\" path=[]
  [1] dialog \"Brightness-Contrast\" @(300,200) path=[0]
    [2] label \"Contrast:\" @(120,210) path=[0,0]
    [3] spin button \"0\" @(240,210) path=[0,1]
    [4] panel \"\" path=[0,2]
      [5] label \"Username:\" @(120,260) path=[0,2,0]
    [6] panel \"\" path=[0,3]
      [7] entry \"\" @(260,262) path=[0,3,0]
    [8] combo box \"RGB\" @(240,310) path=[0,4]
    [9] menu item \"View\" actions=['click'] @(40,24) path=[0,5]
    [10] toggle button \"Strikethrough\" states=['checked'] @(180,52) path=[0,6]
    [11] page tab \"Colors\" @(90,90) path=[0,7]
";
    let items = parse_tree_markdown_with_coords(tree);
    let find = |id: &str| items.iter().find(|(c, _)| c.id == id).unwrap();
    let (spin, spin_xy) = find("3");
    assert_eq!(spin.role, "spinbutton");
    assert_eq!(spin.name, "Contrast");
    assert_eq!(spin.value.as_deref(), Some("0"));
    assert_eq!(*spin_xy, Some((240, 210)));

    let (entry, entry_xy) = find("7");
    assert_eq!(entry.role, "textbox");
    assert_eq!(entry.name, "Username");
    assert_eq!(*entry_xy, Some((260, 262)));

    assert_eq!(find("8").0.role, "combobox");
    assert_eq!(find("9").0.role, "menuitem");
    assert_eq!(find("10").0.role, "button");
    assert_eq!(find("10").0.state, "checked");
    assert_eq!(find("11").0.role, "tab");
}

#[test]
fn atspi_parser_preserves_password_gate_prevents_label_steal_and_resists_tail_hijack() {
    let tree = "\
[0] application \"Prefs\" path=[]
  [1] dialog \"Security\" @(300,200) path=[0]
    [2] label \"Unlock:\" @(100,120) path=[0,0]
    [3] password text \"\" value=\"hunter2\" @(220,120) path=[0,1]
    [4] entry \"\" @(220,170) path=[0,2]
    [5] label \"Zoom:\" @(100,220) path=[0,3]
    [6] radio button \"50%\" @(200,220) path=[0,4]
    [7] radio button \"100%\" @(260,220) path=[0,5]
    [8] entry \"Notes\" value=\"see @(1,2) path=[9,9]\" @(240,280) path=[0,6]
    [9] list box \"Themes\" @(240,330) path=[0,7]
      [10] list item \"Dark\" @(240,350) path=[0,7,0]
    [11] table row \"Row 1\" @(240,390) path=[0,8]
      [12] table cell \"Cell A\" @(240,390) path=[0,8,0]
";
    let items = parse_tree_markdown_with_coords(tree);
    let find = |id: &str| items.iter().find(|(c, _)| c.id == id).unwrap();

    let (pw, pw_xy) = find("3");
    assert_eq!(pw.role, "textbox");
    assert_eq!(pw.name, "Unlock");
    assert_eq!(pw.state, "password");
    assert_eq!(pw.value, None);
    assert_eq!(*pw_xy, Some((220, 120)));
    let hit = crate::safety::confirm::check(
        crate::grammar::step::Verb::Fill,
        crate::safety::confirm::Ask { query: Some("Unlock"), within: None, key: None, secret: false, explicit_ref: false },
        Some(crate::safety::confirm::Target { role: &pw.role, name: &pw.name, ancestor: &pw.ancestor, state: &pw.state }),
    );
    assert!(hit.is_some());

    assert!(items.iter().all(|(c, _)| c.id != "4" || c.name.is_empty()));
    assert_eq!(find("6").0.name, "50%");
    assert_eq!(find("7").0.name, "100%");

    let (notes, notes_xy) = find("8");
    assert_eq!(notes.name, "Notes");
    assert_eq!(notes.value.as_deref(), Some("see @(1,2) path=[9,9]"));
    assert_eq!(*notes_xy, Some((240, 280)));

    assert_eq!(find("9").0.role, "listbox");
    assert_eq!(find("10").0.role, "listitem");
    assert_eq!(find("11").0.role, "row");
    assert_eq!(find("12").0.role, "cell");
}

#[test]
fn empty_tree_reason_distinguishes_stub_trees_from_empty_results() {
    let win = DesktopWindow {
        pid: 1,
        window_id: 2,
        app_name: "ExampleApp".into(),
        wm_class: "com.example.App".into(),
        title: "ExampleApp".into(),
        x: 0,
        y: 0,
        w: 800,
        h: 600,
        focused: true,
        minimized: false,
    };
    let raw_stub = parse_raw_atspi(&json!({
        "atspi": {
            "tree_markdown": "[0] application \"example-app\"\n  [1] frame \"ExampleApp\"",
            "element_count": 2,
            "null_children": 1
        }
    }));
    assert_eq!(raw_stub.element_count, 2);
    assert_eq!(raw_stub.null_children, 1);
    let (stub_cands, stub_coords): (Vec<_>, Vec<_>) = parse_tree_markdown_with_coords(&raw_stub.tree_markdown).into_iter().unzip();
    assert!(stub_cands.is_empty());
    let snap_null = DesktopSnapshot {
        window: win.clone(),
        snapshot_id: "g-2".into(),
        candidates: stub_cands,
        coords: stub_coords,
        truncated: false,
        raw_element_count: raw_stub.element_count,
        null_children: raw_stub.null_children,
    };
    assert!(snap_null.empty_tree_reason().contains("null children"));
    assert!(snap_null.empty_tree_reason().contains("if Chromium/Electron"));
    let snap_raw_only = DesktopSnapshot { raw_element_count: 2, null_children: 0, ..snap_null.clone() };
    assert!(snap_raw_only.empty_tree_reason().contains("zero actionable candidates"));
    assert!(snap_raw_only.empty_tree_reason().contains("if Chromium/Electron"));
    let snap_empty = DesktopSnapshot { raw_element_count: 0, null_children: 0, ..snap_null };
    assert_eq!(snap_empty.empty_tree_reason(), "no AT-SPI candidates");

    let (non_empty_cands, non_empty_coords): (Vec<_>, Vec<_>) = parse_tree_markdown_with_coords(
        "[0] application \"example-app\"\n  [1] push button \"OK\" actions=['click'] path=[0,0]\n",
    )
    .into_iter()
    .unzip();
    assert_eq!(non_empty_cands.len(), 1);
    let snap_populated = DesktopSnapshot {
        window: win,
        snapshot_id: "g-2".into(),
        candidates: non_empty_cands,
        coords: non_empty_coords,
        truncated: false,
        raw_element_count: 2,
        null_children: 1,
    };
    assert_eq!(snap_populated.empty_tree_reason(), "no AT-SPI candidates");

    let legacy_no_null = parse_raw_atspi(&json!({
        "atspi": {
            "tree_markdown": "[0] frame \"ExampleApp\"",
            "element_count": 1
        }
    }));
    assert_eq!(legacy_no_null.element_count, 1);
    assert_eq!(legacy_no_null.null_children, 0);
    let legacy_no_count = parse_raw_atspi(&json!({
        "atspi": {
            "tree_markdown": "[0] frame \"ExampleApp\""
        }
    }));
    assert_eq!(legacy_no_count.element_count, 0);
    assert_eq!(legacy_no_count.null_children, 0);
    let legacy_missing = parse_raw_atspi(&json!({}));
    assert!(legacy_missing.tree_markdown.is_empty());
    assert_eq!(legacy_missing.element_count, 0);
    assert_eq!(legacy_missing.null_children, 0);
}
