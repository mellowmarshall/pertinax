use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KeyCombo {
    pub web: String,
    pub desktop: String,
    pub label: String,
}

const KNOWN_APPS: &[(&str, &str)] = &[
    ("chrome", "google-chrome"),
    ("google chrome", "google-chrome"),
    ("browser", "google-chrome"),
    ("chromium", "chromium"),
    ("firefox", "firefox"),
    ("terminal", "kitty"),
    ("kitty", "kitty"),
    ("files", "nautilus"),
    ("file manager", "nautilus"),
    ("calculator", "gnome-calculator"),
    ("settings", "gnome-control-center"),
    ("code", "code"),
    ("vs code", "code"),
    ("vscode", "code"),
    ("slack", "slack"),
    ("discord", "discord"),
    ("spotify", "spotify"),
];

const SITE_ALIASES: &[(&str, &str)] = &[
    ("google", "https://www.google.com"),
    ("gmail", "https://mail.google.com"),
    ("github", "https://github.com"),
    ("youtube", "https://www.youtube.com"),
    ("hacker news", "https://news.ycombinator.com"),
    ("reddit", "https://www.reddit.com"),
    ("wikipedia", "https://www.wikipedia.org"),
    ("amazon", "https://www.amazon.com"),
    ("calendar", "https://calendar.google.com"),
    ("google calendar", "https://calendar.google.com"),
    ("google docs", "https://docs.google.com"),
    ("google drive", "https://drive.google.com"),
];

const ROLE_SUFFIXES: &[(&str, &str)] = &[
    ("search box", "searchbox"),
    ("search bar", "searchbox"),
    ("search field", "searchbox"),
    ("text box", "textbox"),
    ("text field", "textbox"),
    ("input box", "textbox"),
    ("input field", "textbox"),
    ("check box", "checkbox"),
    ("radio button", "radio"),
    ("drop down", "combobox"),
    ("dropdown", "combobox"),
    ("button", "button"),
    ("link", "link"),
    ("tab", "tab"),
    ("checkbox", "checkbox"),
    ("switch", "switch"),
    ("toggle", "switch"),
    ("textbox", "textbox"),
    ("field", "textbox"),
    ("input", "textbox"),
    ("box", "textbox"),
    ("menu", "menuitem"),
    ("option", "option"),
];

pub fn key_combo(web: &str, desktop: &str, label: &str) -> KeyCombo {
    KeyCombo {
        web: web.to_string(),
        desktop: desktop.to_string(),
        label: label.to_string(),
    }
}

pub fn parse_key_phrase(phrase: &str) -> Option<KeyCombo> {
    let norm = phrase
        .trim()
        .to_ascii_lowercase()
        .replace('-', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    match norm.as_str() {
        "enter" | "return" | "enter key" | "return key" => Some(key_combo("Enter", "Return", "Enter")),
        "escape" | "esc" | "escape key" => Some(key_combo("Escape", "Escape", "Escape")),
        "tab" | "tab key" => Some(key_combo("Tab", "Tab", "Tab")),
        "shift tab" | "back tab" | "previous field" => Some(key_combo("Shift+Tab", "shift+Tab", "Shift+Tab")),
        "space" | "spacebar" | "space bar" => Some(key_combo("Space", "space", "Space")),
        "backspace" | "delete back" => Some(key_combo("Backspace", "BackSpace", "Backspace")),
        "delete" | "delete key" => Some(key_combo("Delete", "Delete", "Delete")),
        "up" | "arrow up" | "up arrow" => Some(key_combo("ArrowUp", "Up", "Up")),
        "down" | "arrow down" | "down arrow" => Some(key_combo("ArrowDown", "Down", "Down")),
        "left" | "arrow left" | "left arrow" => Some(key_combo("ArrowLeft", "Left", "Left")),
        "right" | "arrow right" | "right arrow" => Some(key_combo("ArrowRight", "Right", "Right")),
        "home" | "home key" => Some(key_combo("Home", "Home", "Home")),
        "end" | "end key" => Some(key_combo("End", "End", "End")),
        "page up" | "pageup" => Some(key_combo("PageUp", "Page_Up", "Page Up")),
        "page down" | "pagedown" => Some(key_combo("PageDown", "Page_Down", "Page Down")),
        "copy" | "control c" | "ctrl c" => Some(key_combo("Control+c", "ctrl+c", "Ctrl+C")),
        "paste" | "control v" | "ctrl v" => Some(key_combo("Control+v", "ctrl+v", "Ctrl+V")),
        "cut" | "control x" | "ctrl x" => Some(key_combo("Control+x", "ctrl+x", "Ctrl+X")),
        "select all" | "control a" | "ctrl a" => Some(key_combo("Control+a", "ctrl+a", "Ctrl+A")),
        "undo" | "control z" | "ctrl z" => Some(key_combo("Control+z", "ctrl+z", "Ctrl+Z")),
        "redo" | "control shift z" | "ctrl shift z" => Some(key_combo("Control+Shift+z", "ctrl+shift+z", "Ctrl+Shift+Z")),
        "new tab" | "control t" | "ctrl t" => Some(key_combo("Control+t", "ctrl+t", "Ctrl+T")),
        "close tab" | "control w" | "ctrl w" => Some(key_combo("Control+w", "ctrl+w", "Ctrl+W")),
        "next tab" | "control tab" | "ctrl tab" => Some(key_combo("Control+Tab", "ctrl+Tab", "Ctrl+Tab")),
        "previous tab" | "prev tab" | "control shift tab" => Some(key_combo("Control+Shift+Tab", "ctrl+shift+Tab", "Ctrl+Shift+Tab")),
        "alt f4" | "alt f 4" => Some(key_combo("Alt+F4", "alt+F4", "Alt+F4")),
        "control enter" | "ctrl enter" => Some(key_combo("Control+Enter", "ctrl+Return", "Ctrl+Enter")),
        "shift enter" | "new line" | "newline" => Some(key_combo("Shift+Enter", "shift+Return", "Shift+Enter")),
        _ => parse_tab_number_phrase(&norm).or_else(|| parse_chord(&norm)),
    }
}

fn parse_tab_number_phrase(norm: &str) -> Option<KeyCombo> {
    let s = norm.strip_prefix("the ").unwrap_or(norm);
    let digit = match s {
        "first tab" | "1st tab" | "tab 1" | "tab one" => '1',
        "second tab" | "2nd tab" | "tab 2" | "tab two" => '2',
        "third tab" | "3rd tab" | "tab 3" | "tab three" => '3',
        "fourth tab" | "4th tab" | "tab 4" | "tab four" => '4',
        "fifth tab" | "5th tab" | "tab 5" | "tab five" => '5',
        "sixth tab" | "6th tab" | "tab 6" | "tab six" => '6',
        "seventh tab" | "7th tab" | "tab 7" | "tab seven" => '7',
        "eighth tab" | "8th tab" | "tab 8" | "tab eight" => '8',
        "ninth tab" | "9th tab" | "tab 9" | "tab nine" | "last tab" => '9',
        _ => return None,
    };
    Some(key_combo(
        &format!("Control+{digit}"),
        &format!("ctrl+{digit}"),
        &format!("Ctrl+{digit}"),
    ))
}

pub fn parse_tab_nav_phrase(phrase: &str, allow_new_tab: bool) -> Option<KeyCombo> {
    let norm = phrase
        .trim()
        .to_ascii_lowercase()
        .replace('-', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let s = norm.strip_prefix("the ").unwrap_or(&norm);
    match s {
        "next tab" => Some(key_combo("Control+Tab", "ctrl+Tab", "Ctrl+Tab")),
        "previous tab" | "prev tab" => Some(key_combo("Control+Shift+Tab", "ctrl+shift+Tab", "Ctrl+Shift+Tab")),
        "new tab" | "a new tab" if allow_new_tab => Some(key_combo("Control+t", "ctrl+t", "Ctrl+T")),
        _ => parse_tab_number_phrase(s),
    }
}

fn parse_chord(norm: &str) -> Option<KeyCombo> {
    let parts: Vec<&str> = norm.split_whitespace().collect();
    if parts.len() < 2 || parts.len() > 3 {
        return None;
    }
    let mut web_mods = Vec::new();
    let mut desk_mods = Vec::new();
    for m in &parts[..parts.len() - 1] {
        match *m {
            "control" | "ctrl" => {
                web_mods.push("Control");
                desk_mods.push("ctrl");
            }
            "alt" => {
                web_mods.push("Alt");
                desk_mods.push("alt");
            }
            "shift" => {
                web_mods.push("Shift");
                desk_mods.push("shift");
            }
            "super" | "meta" => {
                web_mods.push("Meta");
                desk_mods.push("super");
            }
            _ => return None,
        }
    }
    let last = *parts.last()?;
    let (wk, dk) = if last.len() == 1 && last.chars().all(|c| c.is_ascii_alphanumeric()) {
        (last.to_string(), last.to_string())
    } else if last.starts_with('f') && last[1..].parse::<u8>().is_ok_and(|n| (1..=12).contains(&n)) {
        let up = last.to_ascii_uppercase();
        (up.clone(), up)
    } else {
        let base = parse_key_phrase(last)?;
        (base.web, base.desktop)
    };
    let web = format!("{}+{wk}", web_mods.join("+"));
    let desktop = format!("{}+{dk}", desk_mods.join("+"));
    Some(key_combo(&web, &desktop, &web))
}

pub fn normalize_url_candidate(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_matches(|c: char| matches!(c, '"' | '\'' | '.'));
    let lower = trimmed.to_ascii_lowercase();
    if let Some((_, url)) = SITE_ALIASES.iter().find(|(k, _)| *k == lower) {
        return Some((*url).to_string());
    }
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Some(trimmed.to_string());
    }
    let compact = lower.replace(" dot ", ".");
    if compact.contains(' ') {
        return None;
    }
    if compact.starts_with("localhost:") || compact == "localhost" {
        return Some(format!("http://{compact}"));
    }
    let host = compact.split('/').next().unwrap_or("");
    let (_, tld) = host.rsplit_once('.')?;
    let valid_tld = matches!(
        tld,
        "com"
            | "org"
            | "net"
            | "io"
            | "dev"
            | "ai"
            | "edu"
            | "gov"
            | "co"
            | "app"
            | "gg"
            | "tv"
            | "me"
            | "us"
            | "uk"
            | "xyz"
            | "test"
            | "quest"
            | "codes"
            | "sh"
            | "so"
            | "to"
            | "cloud"
            | "site"
            | "page"
            | "tech"
            | "info"
            | "ca"
            | "de"
    );
    if valid_tld && host.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == ':') {
        return Some(format!("https://{compact}"));
    }
    None
}

pub fn known_app_command(name: &str) -> Option<&'static str> {
    let low = name.trim().to_ascii_lowercase();
    KNOWN_APPS.iter().find(|(k, _)| *k == low).map(|(_, v)| *v)
}

fn strip_leading_article(s: &str) -> &str {
    let lower = s.to_ascii_lowercase();
    for art in ["the ", "a ", "an "] {
        if lower.starts_with(art) && s.len() > art.len() {
            return s[art.len()..].trim();
        }
    }
    s.trim()
}

fn split_within(raw: &str) -> (String, Option<String>) {
    let lower = raw.to_ascii_lowercase();
    for sep in [" in the ", " under the ", " inside the ", " in ", " under ", " inside "] {
        if let Some(idx) = lower.rfind(sep)
            && idx > 0
        {
            let left = raw[..idx].trim();
            let right = raw[idx + sep.len()..].trim();
            if !left.is_empty() && !right.is_empty() {
                return (left.to_string(), Some(right.to_string()));
            }
        }
    }
    (raw.trim().to_string(), None)
}

pub fn split_target_and_role(raw: &str) -> (String, Option<String>, Option<String>) {
    let (head, within) = split_within(raw);
    let cleaned = strip_leading_article(head.trim());
    let lower = cleaned.to_ascii_lowercase();
    for (suffix, role) in ROLE_SUFFIXES {
        let pat = format!(" {suffix}");
        if lower.ends_with(&pat) && cleaned.len() > pat.len() {
            let core = cleaned[..cleaned.len() - pat.len()].trim();
            if !core.is_empty() {
                return (core.to_string(), Some((*role).to_string()), within);
            }
        }
    }
    (cleaned.to_string(), None, within)
}
