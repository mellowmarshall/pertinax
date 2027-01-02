const VALUED: &[&str] = &[
    "query", "verb", "within", "allow", "iterations", "ledger", "import", "out", "window", "max-delta", "bundle", "bundles", "platt", "tau-abs",
    "tau-margin", "tau-none", "suite-report", "holdout", "reason", "max-upper", "from-dir", "min-samples", "dir", "retries", "brain-summary",
    "overlay-hold", "select", "state", "text", "step", "open",
    "once", "fallback-url", "fallback-cmd", "stt-bin", "stt-lib", "stt-model", "threads", "silence-ms",
    "sock", "model-dir", "hip-lib", "model", "port", "ctx", "max-tokens",
];

pub struct Args {
    pub positional: Vec<String>,
    pub flags: Vec<(String, Option<String>)>,
}

impl Args {
    pub fn parse(raw: &[String]) -> Args {
        let mut a = Args { positional: Vec::new(), flags: Vec::new() };
        let mut it = raw.iter();
        while let Some(x) = it.next() {
            if let Some(name) = x.strip_prefix("--") {
                let val = if VALUED.contains(&name) { it.next().cloned() } else { None };
                a.flags.push((name.to_string(), val));
            } else {
                a.positional.push(x.clone());
            }
        }
        a
    }

    pub fn get(&self, k: &str) -> Option<&str> {
        self.flags.iter().find(|(n, _)| n == k).and_then(|(_, v)| v.as_deref())
    }

    pub fn has(&self, k: &str) -> bool {
        self.flags.iter().any(|(n, _)| n == k)
    }

    pub fn all(&self, k: &str) -> Vec<String> {
        self.flags.iter().filter(|(n, _)| n == k).filter_map(|(_, v)| v.clone()).collect()
    }

    pub fn num(&self, k: &str) -> Result<Option<f64>, String> {
        match self.get(k) {
            None => Ok(None),
            Some(v) => v.parse::<f64>().ok().filter(|x| x.is_finite()).map(Some).ok_or_else(|| format!("--{k} needs a number")),
        }
    }
}

pub fn print_json(v: &impl serde::Serialize) {
    println!("{}", serde_json::to_string_pretty(v).unwrap_or_default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valued_and_boolean_flags() {
        let raw: Vec<String> = ["mine", "--ledger", "/l", "--import", "a", "--import", "b", "--auto-accept", "--window", "x", "--retries", "2"].iter().map(|s| s.to_string()).collect();
        let a = Args::parse(&raw);
        assert_eq!(a.positional, vec!["mine"]);
        assert_eq!((a.get("ledger"), a.all("import").len(), a.has("auto-accept"), a.get("retries")), (Some("/l"), 2, true, Some("2")));
        assert!(a.num("window").is_err());
        assert_eq!(a.num("tau-abs").unwrap(), None);

        let ov: Vec<String> = ["123", "--state", "thinking", "--text", "checking options", "--step", "Click"].iter().map(|s| s.to_string()).collect();
        let b = Args::parse(&ov);
        assert_eq!(b.positional, vec!["123"]);
        assert_eq!((b.get("state"), b.get("text"), b.get("step")), (Some("thinking"), Some("checking options"), Some("Click")));
    }
}
