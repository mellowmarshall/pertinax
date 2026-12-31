pub const HUMAN_GATE_TERMS: &[&str] = &[
    "unlock 1password",
    "master password",
    "unlock vault",
    "touch id",
    "fingerprint",
    "biometric",
    "use your passkey",
    "create a passkey",
    "choose a passkey",
    "insert your security key",
    "security key",
    "verify it's you",
    "two-factor",
    "2-step",
    "verification code",
    "one-time code",
    "enter code",
    "totp",
    "mfa",
    "2fa",
    "captcha",
    "not a robot",
];

pub const UNWANTED_TERMS: &[&str] = &[
    "save password",
    "save your password",
    "update password",
    "update your password",
    "save login",
    "update login",
    "never for this site",
    "never save",
];

pub const DISMISS_PRIORITY: &[&str] = &[
    "not now",
    "no thanks",
    "cancel",
    "close",
    "dismiss",
    "never",
];

const UTILITY_LABELS: &[&str] = &[
    "manage passwords",
    "password manager",
    "settings",
    "lock",
    "open 1password",
    "view in 1password",
    "create new",
    "new login",
    "add login",
    "close",
    "cancel",
    "dismiss",
    "not now",
    "no thanks",
    "never",
    "help",
    "more options",
    "search",
    "autofill settings",
    "never for this site",
    "save",
    "update",
    "got it",
    "edit",
    "delete",
    "copy password",
    "copy username",
    "show password",
    "hide password",
    "back",
    "unlock",
    "sign out",
];

const UTILITY_PHRASES: &[&str] = &[
    "suggest strong password",
    "generate password",
    "manage password",
    "create a new",
    "create new",
    "add a new",
    "use a different account",
    "switch account",
    "sign in with a passkey",
    "use your passkey",
    "autofill",
    "view in 1password",
    "open 1password",
    "edit login",
    "copy password",
    "copy username",
    "show password",
    "hide password",
    "never for this site",
    "more options",
    "unlock vault",
    "unlock 1password",
    "password settings",
];

pub const GENERIC_HINT_WORDS: &[&str] = &[
    "sign", "with", "into", "from", "that", "this", "your", "login", "account", "email", "google",
    "password", "pass", "chrome", "continue", "select", "click", "open", "user", "name", "auto",
    "save", "gmail", "outlook", "icloud", "yahoo", "mail", "site", "page", "using", "saved",
    "choose", "option", "item", "1password", "admin", "billing", "default", "primary", "main",
    "console", "portal",
];

pub const NEGATION_WORDS: &[&str] = &[
    "not", "don't", "dont", "never", "avoid", "without", "no", "instead", "except",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopupProvider {
    OnePassword,
    GooglePasswords,
    BrowserPasswords,
}

impl PopupProvider {
    pub fn label(self) -> &'static str {
        match self {
            PopupProvider::OnePassword => "1Password",
            PopupProvider::GooglePasswords => "Google Password Manager",
            PopupProvider::BrowserPasswords => "Password manager",
        }
    }
}

pub fn detect_provider(text: &str) -> Option<PopupProvider> {
    let lower = text.to_ascii_lowercase();
    if lower.contains("1password") || lower.contains("1pass") {
        Some(PopupProvider::OnePassword)
    } else if lower.contains("google password") {
        Some(PopupProvider::GooglePasswords)
    } else if lower.contains("password manager")
        || lower.contains("saved password")
        || lower.contains("save password")
        || lower.contains("update password")
        || lower.contains("use saved")
        || lower.contains("saved login")
        || lower.contains("passkey")
    {
        Some(PopupProvider::BrowserPasswords)
    } else {
        None
    }
}

pub fn is_utility_label(label: &str) -> bool {
    let lower = label.trim().to_ascii_lowercase();
    UTILITY_LABELS.contains(&lower.as_str()) || UTILITY_PHRASES.iter().any(|p| lower.contains(p))
}
