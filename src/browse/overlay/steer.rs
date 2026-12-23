use crate::grammar::step::{Step, TargetSpec, ValueSpec, Verb};

fn is_ref(s: &str) -> bool {
    let Some(rest) = s.strip_prefix('e') else { return false };
    !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit())
}

fn target_of(raw: &str) -> TargetSpec {
    let t = raw.trim();
    if is_ref(t) {
        TargetSpec::Ref(t.to_string())
    } else {
        let unquoted = strip_quotes(t);
        TargetSpec::Query { text: unquoted.to_string(), role: None, within: None }
    }
}

fn strip_quotes(s: &str) -> &str {
    let t = s.trim();
    if t.len() >= 2 && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\''))) {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

fn split_target_value(rest: &str) -> Option<(&str, &str)> {
    let bytes = rest.as_bytes();
    let mut quote: Option<u8> = None;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if esc {
            esc = false;
            continue;
        }
        if b == b'\\' && quote.is_some() {
            esc = true;
            continue;
        }
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'=' || b == b':' => {
                let lhs = rest[..i].trim();
                let rhs = rest[i + 1..].trim();
                if lhs.is_empty() || rhs.is_empty() {
                    return None;
                }
                return Some((lhs, rhs));
            }
            None => {}
        }
    }
    None
}

fn split_on_target(rest: &str) -> (&str, Option<&str>) {
    let lower = rest.to_ascii_lowercase();
    let mut quote: Option<char> = None;
    for (i, c) in rest.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if lower[i..].starts_with(" on ") => {
                let key = rest[..i].trim();
                let tgt = rest[i + 4..].trim();
                if !key.is_empty() && !tgt.is_empty() {
                    return (key, Some(tgt));
                }
            }
            None => {}
        }
    }
    (rest.trim(), None)
}

pub fn parse_manual_step(raw: &str) -> Result<Step, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("enter a step like: click \"Details\", fill \"Email\" = a@b.com, or press Enter".into());
    }
    let (verb_str, rest) = match trimmed.find(char::is_whitespace) {
        Some(i) => (&trimmed[..i], trimmed[i..].trim()),
        None => (trimmed, ""),
    };
    let step = |verb: Verb, target: Option<TargetSpec>, value: Option<ValueSpec>| Step {
        verb,
        target,
        value,
        expect: None,
        timeout_ms: None,
    };
    match verb_str.to_ascii_lowercase().as_str() {
        "click" => {
            if rest.is_empty() {
                return Err("click needs a target, e.g. click \"Details\" or click e12".into());
            }
            Ok(step(Verb::Click, Some(target_of(rest)), None))
        }
        "fill" => {
            let Some((lhs, rhs)) = split_target_value(rest) else {
                return Err("fill format: fill \"Email\" = user@example.com".into());
            };
            Ok(step(Verb::Fill, Some(target_of(lhs)), Some(ValueSpec::Literal(strip_quotes(rhs).to_string()))))
        }
        "select" => {
            let Some((lhs, rhs)) = split_target_value(rest) else {
                return Err("select format: select \"Size\" = Large".into());
            };
            Ok(step(Verb::Select, Some(target_of(lhs)), Some(ValueSpec::Literal(strip_quotes(rhs).to_string()))))
        }
        "press" => {
            if rest.is_empty() {
                return Err("press needs a key, e.g. press Enter or press Enter on \"Search\"".into());
            }
            let (key, tgt) = split_on_target(rest);
            let target = tgt.map(target_of);
            Ok(step(Verb::Press, target, Some(ValueSpec::Literal(strip_quotes(key).to_string()))))
        }
        "scroll" => match rest.to_ascii_lowercase().as_str() {
            "" | "down" => Ok(step(Verb::Scroll, None, Some(ValueSpec::Literal("600".into())))),
            "up" => Ok(step(Verb::Scroll, None, Some(ValueSpec::Literal("-600".into())))),
            "top" | "bottom" => Ok(step(Verb::Scroll, None, Some(ValueSpec::Literal(rest.to_ascii_lowercase())))),
            _ if rest.parse::<f64>().is_ok() => Ok(step(Verb::Scroll, None, Some(ValueSpec::Literal(rest.to_string())))),
            _ => Ok(step(Verb::Scroll, Some(target_of(rest)), None)),
        },
        "wait" => {
            let val = (!rest.is_empty()).then(|| ValueSpec::Literal(strip_quotes(rest).to_string()));
            Ok(step(Verb::Wait, None, val))
        }
        other => Err(format!("unknown verb `{other}`; use click, fill, select, press, scroll, or wait")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_click_fill_select_press_scroll_wait() {
        let c = parse_manual_step("click \"Details\"").unwrap();
        assert_eq!(c.verb, Verb::Click);
        assert_eq!(c.target, Some(TargetSpec::Query { text: "Details".into(), role: None, within: None }));

        let r = parse_manual_step("click e42").unwrap();
        assert_eq!(r.target, Some(TargetSpec::Ref("e42".into())));

        let f = parse_manual_step("fill \"Email\" = ada@example.com").unwrap();
        assert_eq!(f.verb, Verb::Fill);
        assert_eq!(f.target, Some(TargetSpec::Query { text: "Email".into(), role: None, within: None }));
        assert_eq!(f.value.unwrap().resolve().as_deref(), Some("ada@example.com"));

        let fc = parse_manual_step("fill Name: Ada Lovelace").unwrap();
        assert_eq!(fc.value.unwrap().resolve().as_deref(), Some("Ada Lovelace"));

        let s = parse_manual_step("select \"Size\" = \"Large\"").unwrap();
        assert_eq!(s.verb, Verb::Select);
        assert_eq!(s.value.unwrap().resolve().as_deref(), Some("Large"));

        let p = parse_manual_step("press Enter on \"Search\"").unwrap();
        assert_eq!(p.verb, Verb::Press);
        assert_eq!(p.target, Some(TargetSpec::Query { text: "Search".into(), role: None, within: None }));
        assert_eq!(p.value.unwrap().resolve().as_deref(), Some("Enter"));

        let p2 = parse_manual_step("press Escape").unwrap();
        assert_eq!(p2.target, None);
        assert_eq!(p2.value.unwrap().resolve().as_deref(), Some("Escape"));

        assert_eq!(parse_manual_step("scroll up").unwrap().value.unwrap().resolve().as_deref(), Some("-600"));
        assert_eq!(parse_manual_step("scroll bottom").unwrap().value.unwrap().resolve().as_deref(), Some("bottom"));
        assert_eq!(parse_manual_step("wait \"Saved\"").unwrap().verb, Verb::Wait);
    }

    #[test]
    fn rejects_bad_commands_with_clear_errors() {
        assert!(parse_manual_step("").is_err());
        assert!(parse_manual_step("click").unwrap_err().contains("click needs"));
        assert!(parse_manual_step("fill Email").unwrap_err().contains("fill format"));
        assert!(parse_manual_step("yeet box").unwrap_err().contains("unknown verb"));
    }
}
