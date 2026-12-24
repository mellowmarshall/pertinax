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
