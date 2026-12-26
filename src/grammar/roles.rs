use super::step::Verb;

const CLICKABLE: &[&str] = &[
    "button",
    "link",
    "checkbox",
    "radio",
    "switch",
    "tab",
    "menuitem",
    "menuitemcheckbox",
    "menuitemradio",
    "option",
    "treeitem",
    "combobox",
    "listbox",
    "gridcell",
    "cell",
    "row",
    "summary",
];

const FILLABLE: &[&str] = &["textbox", "searchbox", "combobox", "spinbutton"];

const SELECTABLE: &[&str] = &["combobox", "listbox"];

const PRESSABLE: &[&str] = &[
    "textbox",
    "searchbox",
    "combobox",
    "spinbutton",
    "button",
    "link",
    "listbox",
    "slider",
    "tab",
    "menuitem",
    "option",
    "checkbox",
    "radio",
    "switch",
];

pub const CONTEXT_ROLES: &[&str] = &[
    "heading",
    "region",
    "navigation",
    "main",
    "form",
    "dialog",
    "alertdialog",
    "group",
    "banner",
    "contentinfo",
    "complementary",
    "tabpanel",
    "menu",
    "table",
    "row",
    "list",
    "listitem",
    "search",
    "article",
    "section",
];

pub fn allowed_roles(verb: Verb) -> Option<&'static [&'static str]> {
    match verb {
        Verb::Click => Some(CLICKABLE),
        Verb::Fill => Some(FILLABLE),
        Verb::Select => Some(SELECTABLE),
        Verb::Press => Some(PRESSABLE),
        Verb::Scroll | Verb::Wait | Verb::AssertUrl | Verb::AssertDom | Verb::LaunchApp | Verb::FocusApp | Verb::OpenUrl => None,
    }
}

pub fn role_allowed(verb: Verb, role: &str) -> bool {
    match allowed_roles(verb) {
        Some(list) => list.iter().any(|r| r.eq_ignore_ascii_case(role)),
        None => true,
    }
}

pub fn is_context_role(role: &str) -> bool {
    CONTEXT_ROLES.iter().any(|r| r.eq_ignore_ascii_case(role))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_rejects_buttons_and_click_rejects_textboxes() {
        assert!(!role_allowed(Verb::Fill, "button"));
        assert!(role_allowed(Verb::Fill, "textbox"));
        assert!(!role_allowed(Verb::Click, "textbox"));
        assert!(role_allowed(Verb::Click, "Button"));
        assert!(role_allowed(Verb::Click, "listbox"));
        assert!(!role_allowed(Verb::Select, "button"));
        assert!(role_allowed(Verb::Scroll, "anything"));
    }
}
