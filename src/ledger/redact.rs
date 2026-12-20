use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ValueShape {
    pub class: &'static str,
    pub len: &'static str,
}

pub fn strip_url(url: &str) -> String {
    let cut = url.find(['?', '#']).unwrap_or(url.len());
    let base = &url[..cut];
    match base.split_once("://") {
        Some((scheme, rest)) => {
            let rest = match rest.find('/') {
                Some(slash) => {
                    let (auth, path) = rest.split_at(slash);
                    format!("{}{}", auth.rsplit('@').next().unwrap_or(auth), path)
                }
                None => rest.rsplit('@').next().unwrap_or(rest).to_string(),
            };
            format!("{scheme}://{rest}")
        }
        None => base.to_string(),
    }
}

pub fn origin(url: &str) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    let auth = rest.split(['/', '?', '#']).next()?;
    let host = auth.rsplit('@').next()?;
    if host.is_empty() {
        return None;
    }
    Some(format!("{scheme}://{host}"))
}

pub fn len_bucket(n: usize) -> &'static str {
    match n {
        0 => "0",
        1..=8 => "1-8",
        9..=32 => "9-32",
        33..=128 => "33-128",
        _ => "129+",
    }
}

pub fn value_shape(class: &'static str, value: Option<&str>) -> ValueShape {
    ValueShape { class, len: len_bucket(value.map(|v| v.chars().count()).unwrap_or(0)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_query_fragment_and_userinfo() {
        assert_eq!(strip_url("https://u:pw@ex.com/a/b?tok=1#f"), "https://ex.com/a/b");
        assert_eq!(strip_url("http://127.0.0.1:18731/index.html?x=1"), "http://127.0.0.1:18731/index.html");
        assert_eq!(strip_url("about:blank"), "about:blank");
        assert_eq!(strip_url("https://ex.com?q=secret"), "https://ex.com");
    }

    #[test]
    fn origin_and_buckets() {
        assert_eq!(origin("http://127.0.0.1:18731/x?y").as_deref(), Some("http://127.0.0.1:18731"));
        assert_eq!(origin("about:blank"), None);
        assert_eq!(len_bucket(0), "0");
        assert_eq!(len_bucket(7), "1-8");
        assert_eq!(len_bucket(200), "129+");
        let s = value_shape("literal", Some("hunter2"));
        assert_eq!(s, ValueShape { class: "literal", len: "1-8" });
    }
}
