pub(super) fn clean_utterance(raw: &str) -> String {
    let mut current = raw
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\''))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    loop {
        let lower = current.to_ascii_lowercase();
        let mut stripped = None;
        for prefix in [
            "hey pertinax ",
            "ok pertinax ",
            "okay pertinax ",
            "pertinax ",
            "please ",
            "can you ",
            "could you ",
            "would you ",
            "go ahead and ",
        ] {
            if lower.starts_with(prefix) && current.len() > prefix.len() {
                stripped = Some(current[prefix.len()..].trim_start_matches([',', ' ']).to_string());
                break;
            }
        }
        match stripped {
            Some(next) if !next.is_empty() => current = next,
            _ => break,
        }
    }
    let lower = current.to_ascii_lowercase();
    if let Some(head) = lower.strip_suffix(" please")
        && !head.trim().is_empty()
    {
        current.truncate(head.trim_end().len());
    }
    current.trim().to_string()
}

pub(super) fn parse_choice_index(lower: &str) -> Option<usize> {
    let mut s = lower;
    for p in ["click ", "click on ", "select ", "choose ", "open ", "hit ", "try "] {
        if let Some(rest) = s.strip_prefix(p) {
            s = rest.trim();
            break;
        }
    }
    match s {
        "1" | "one" | "first" | "the first" | "first one" | "the first one" | "number one" | "number 1" | "option one"
        | "option 1" | "pick one" | "pick 1" => Some(0),
        "2" | "two" | "second" | "the second" | "second one" | "the second one" | "number two" | "number 2" | "option two"
        | "option 2" | "pick two" | "pick 2" => Some(1),
        "3" | "three" | "third" | "the third" | "third one" | "the third one" | "number three" | "number 3"
        | "option three" | "option 3" | "pick three" | "pick 3" => Some(2),
        "4" | "four" | "fourth" | "the fourth" | "fourth one" | "the fourth one" | "number four" | "number 4"
        | "option four" | "option 4" | "pick four" | "pick 4" => Some(3),
        "5" | "five" | "fifth" | "the fifth" | "fifth one" | "the fifth one" | "number five" | "number 5" | "option five"
        | "option 5" | "pick five" | "pick 5" => Some(4),
        _ => None,
    }
}

pub(super) fn split_fill_pair(rest: &str, seps: &[&str]) -> Option<(String, String)> {
    let lower = rest.to_ascii_lowercase();
    for sep in seps {
        if let Some(idx) = lower.find(sep)
            && idx > 0
        {
            let left = rest[..idx].trim();
            let right = rest[idx + sep.len()..].trim();
            if !left.is_empty() && !right.is_empty() {
                return Some((left.to_string(), right.to_string()));
            }
        }
    }
    None
}

pub(super) fn strip_ci_prefix<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let lower = text.to_ascii_lowercase();
    if lower.starts_with(prefix) {
        let rest = text[prefix.len()..].trim();
        (!rest.is_empty()).then_some(rest)
    } else {
        None
    }
}

pub(super) fn strip_enter_suffix(rest: &str) -> (&str, bool) {
    let lower = rest.to_ascii_lowercase();
    for suffix in [
        " and press enter",
        " and hit enter",
        " and enter",
        " then press enter",
        " then hit enter",
        " then enter",
    ] {
        if lower.ends_with(suffix) && rest.len() > suffix.len() {
            return (rest[..rest.len() - suffix.len()].trim(), true);
        }
    }
    (rest.trim(), false)
}

pub(super) fn parse_explicit_fallback(cleaned: &str, lower: &str) -> Option<Option<String>> {
    if matches!(
        lower,
        "none"
            | "none of those"
            | "none of them"
            | "neither"
            | "neither one"
            | "not on the list"
            | "not listed"
            | "not there"
            | "wrong ones"
            | "wrong list"
            | "fallback"
            | "use fallback"
            | "try fallback"
            | "run fallback"
            | "ask the model"
            | "use the model"
            | "use llm"
            | "ask llm"
    ) {
        return Some(None);
    }
    for prefix in [
        "fallback",
        "use fallback",
        "try fallback",
        "ask the model",
        "none of those",
        "none of them",
        "not on the list",
        "neither",
    ] {
        if lower.starts_with(prefix) && cleaned.len() > prefix.len() {
            let tail = &cleaned[prefix.len()..];
            if tail.starts_with([' ', ',', ';', ':']) {
                let rest = tail.trim_start_matches([' ', ',', ';', ':']).trim();
                if !rest.is_empty() {
                    return Some(Some(rest.to_string()));
                }
            }
        }
    }
    None
}

pub fn is_disambig_refinement(raw: &str) -> bool {
    let cleaned = clean_utterance(raw);
    let lower = cleaned.to_ascii_lowercase();
    for prefix in [
        "no ",
        "no, ",
        "nope ",
        "not that ",
        "not those ",
        "the one ",
        "one in ",
        "one on ",
        "one at ",
        "it's ",
        "its ",
        "in the ",
        "on the ",
        "at the ",
    ] {
        if lower.starts_with(prefix) && cleaned.len() > prefix.len() {
            return true;
        }
    }
    false
}
