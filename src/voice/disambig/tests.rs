use super::*;

fn mk_choice(id: &str, label: &str, verb: Verb, value: Option<ValueSpec>, submit: bool) -> ChoiceItem {
    ChoiceItem {
        id: id.into(),
        label: label.into(),
        verb,
        value,
        submit,
        surface: Surface::Web,
        tab: Some("t1".into()),
        app: None,
    }
}

#[test]
fn label_matching_picks_unique_candidate_and_never_underflows_on_long_labels() {
    let choices = vec![
        mk_choice("c1", "Events", Verb::Click, None, false),
        mk_choice("c2", "Events (list)", Verb::Click, None, false),
    ];
    assert_eq!(match_choice_by_label(&choices, "Events list"), Some(1));
    assert_eq!(match_choice_by_label(&choices, "Events"), Some(0));
    assert_eq!(match_choice_by_label(&choices, "Its events in the nav bar"), None);

    let noisy = format!("events {}", (0..80).map(|i| format!("tok{i}")).collect::<Vec<_>>().join(" "));
    let long_choices = vec![
        mk_choice("c1", &noisy, Verb::Click, None, false),
        mk_choice("c2", "Events", Verb::Click, None, false),
    ];
    assert_eq!(match_choice_by_label(&long_choices, "events"), Some(1));
    assert_eq!(match_choice_by_label(&long_choices[..1], "events"), Some(0));
}

#[test]
fn build_choice_steps_preserves_fill_select_value_and_submit() {
    let fill = mk_choice("e4", "Search", Verb::Fill, Some(ValueSpec::Literal("rust".into())), true);
    let steps = build_choice_steps(&fill);
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0].verb, Verb::Fill);
    assert_eq!(steps[0].value, Some(ValueSpec::Literal("rust".into())));
    assert_eq!(steps[1].verb, Verb::Press);
    assert_eq!(steps[1].value, Some(ValueSpec::Literal("Enter".into())));

    let sel = mk_choice("e9", "Country", Verb::Select, Some(ValueSpec::Literal("Canada".into())), false);
    let sel_steps = build_choice_steps(&sel);
    assert_eq!(sel_steps.len(), 1);
    assert_eq!(sel_steps[0].verb, Verb::Select);
    assert_eq!(sel_steps[0].value, Some(ValueSpec::Literal("Canada".into())));
}

#[test]
fn disambig_matches_active_blocks_stale_tabs_windows_and_cross_surface() {
    let web_d = DisambigState {
        utterance: "click events".into(),
        surface: Surface::Web,
        tab: Some("t1".into()),
        window_id: Some(10),
        candidates: Vec::new(),
        choices: Vec::new(),
    };
    assert!(disambig_matches_active(&web_d, &ActiveTarget::Web { tab: "t1".into(), window_id: Some(10), geom: None }));
    assert!(!disambig_matches_active(&web_d, &ActiveTarget::Web { tab: "t2".into(), window_id: Some(10), geom: None }));
    let win = crate::desktop::gnome::DesktopWindow {
        pid: 1,
        window_id: 22,
        app_name: "Calculator".into(),
        wm_class: "calc".into(),
        title: "Calculator".into(),
        x: 0,
        y: 0,
        w: 300,
        h: 400,
        focused: true,
        minimized: false,
    };
    assert!(!disambig_matches_active(&web_d, &ActiveTarget::Desktop(win.clone())));
    let desk_d = DisambigState {
        utterance: "click 7".into(),
        surface: Surface::Desktop,
        tab: None,
        window_id: Some(22),
        candidates: Vec::new(),
        choices: Vec::new(),
    };
    assert!(disambig_matches_active(&desk_d, &ActiveTarget::Desktop(win.clone())));
    let mut other = win;
    other.window_id = 99;
    assert!(!disambig_matches_active(&desk_d, &ActiveTarget::Desktop(other)));
}
