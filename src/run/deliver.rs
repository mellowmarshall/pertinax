use crate::browse::act::{self, Act, Driver, Readback};
use crate::browse::activate::{self, Activation, ClickProbe, FillCheck, SubmitOutcome};
use crate::dom::diff::url_matches;
use crate::grammar::step::Verb;
use crate::safety::confirm;

const LOAD_WAIT_MS: u64 = 3_000;
const EXPECT_URL_WAIT_MS: u64 = 2_500;
const FILL_CHUNK_CHARS: usize = 6;

fn stopped_readback() -> Readback {
    Readback { ok: false, user_stopped: true, error: Some("stopped by user".into()), ..Readback::default() }
}

pub(crate) fn sleep_interruptible_ms(ms: u64) -> bool {
    if crate::browse::overlay::panel::is_stopped() {
        return true;
    }
    let mut left = ms;
    while left > 0 {
        let slice = left.min(50);
        std::thread::sleep(std::time::Duration::from_millis(slice));
        if crate::browse::overlay::panel::is_stopped() {
            return true;
        }
        left -= slice;
    }
    false
}

pub struct Delivery<'a> {
    pub verb: Verb,
    pub ref_id: Option<&'a str>,
    pub value: Option<&'a str>,
    pub role: &'a str,
    pub probe: Option<ClickProbe>,
    pub timeout_ms: u64,
    pub expect_url: Option<&'a str>,
    pub natural: bool,
}

impl Delivery<'_> {
    fn click_ref(&self) -> Option<&str> {
        self.ref_id.filter(|_| self.verb == Verb::Click)
    }

    fn direct(&self) -> bool {
        !self.natural
            && self.click_ref().is_some()
            && activate::may_fallback(self.role, self.probe.as_ref())
            && self.probe.is_some_and(|p| !p.frames || !p.needs_trusted)
    }

    fn fill_direct(&self) -> Option<(&str, &str)> {
        if self.natural {
            return None;
        }
        let starved = self.probe.is_some_and(|p| !p.frames && p.actionable());
        (self.verb == Verb::Fill && starved && activate::fillable(self.role) && self.role != "searchbox").then_some((self.ref_id?, self.value?))
    }
}

fn jitter_range(min: u64, max: u64) -> u64 {
    let span = max.saturating_sub(min) + 1;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as u64;
    min + (nanos % span)
}

fn natural_fillable(role: &str) -> bool {
    matches!(role, "textbox" | "searchbox" | "spinbutton" | "combobox")
}

fn natural_fill(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, before_url: Option<&str>) -> Readback {
    let (Some(r), Some(val)) = (job.ref_id, job.value) else {
        return trusted(d, tab, job, before_url);
    };
    if sleep_interruptible_ms(jitter_range(140, 280)) {
        return stopped_readback();
    }
    let click_rb = act::dispatch(
        d,
        tab,
        Act { verb: Verb::Click, ref_id: Some(r), value: None, timeout_ms: job.timeout_ms, force: false },
        before_url,
    );
    if !click_rb.ok {
        return click_rb;
    }
    if sleep_interruptible_ms(jitter_range(70, 130)) {
        return stopped_readback();
    }
    let existing_nonempty = match activate::focus_and_value(d, tab, r) {
        Some((false, _)) => {
            return if activate::dom_fill(d, tab, r, val) {
                Readback { ok: true, filled: true, activation: Some("dom_fill_focus_guard"), url: click_rb.url, ..Readback::default() }
            } else {
                Readback { ok: false, filled: false, error: Some("focus stolen from target input".into()), url: click_rb.url, ..Readback::default() }
            };
        }
        Some((true, existing)) => !existing.is_empty(),
        None => act::probe::active_field_value(d, tab)
            .or_else(|| act::probe::field_value(d, tab, r))
            .is_some_and(|v| !v.is_empty()),
    };
    if existing_nonempty {
        let _ = act::press_key(d, tab, "Control+A", 3_000, before_url);
        let _ = act::press_key(d, tab, "Backspace", 3_000, before_url);
    }
    if val.is_empty() {
        return Readback { ok: true, filled: true, url: click_rb.url, ..Readback::default() };
    }
    let chars: Vec<char> = val.chars().collect();
    let mut last_rb = Readback { ok: true, filled: true, url: click_rb.url, ..Readback::default() };
    for chunk in chars.chunks(FILL_CHUNK_CHARS) {
        if crate::browse::overlay::panel::is_stopped() {
            return stopped_readback();
        }
        let text: String = chunk.iter().collect();
        let chunk_timeout = job.timeout_ms.max(10_000 + (chunk.len() as u64) * 300);
        let rb = act::type_text(d, tab, &text, None, chunk_timeout, before_url);
        if !rb.ok {
            return rb;
        }
        last_rb = rb;
    }
    last_rb
}

pub fn probe_for(d: &mut dyn Driver, tab: &str, verb: Verb, ref_id: Option<&str>, role: &str) -> Option<ClickProbe> {
    let r = ref_id?;
    match verb {
        Verb::Click => activate::probe(d, tab, r),
        Verb::Fill if activate::fillable(role) => activate::probe_fill(d, tab, r),
        _ => None,
    }
}

pub fn send(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, before_url: Option<&str>) -> Readback {
    if crate::browse::overlay::panel::is_stopped() {
        return stopped_readback();
    }
    if job.natural && job.verb == Verb::Fill && job.ref_id.is_some() && natural_fillable(job.role) {
        return natural_fill(d, tab, job, before_url);
    }
    if job.natural && sleep_interruptible_ms(jitter_range(140, 280)) {
        return stopped_readback();
    }
    if let Some((r, v)) = job.fill_direct()
        && activate::dom_fill(d, tab, r, v)
    {
        return Readback { ok: true, filled: true, activation: Some("dom_fill_direct"), ..Readback::default() };
    }
    if job.direct()
        && let Some(r) = job.click_ref()
    {
        let (act_res, act_url) = activate::dom_activate_with_url(d, tab, r);
        let mut rb = match act_res {
            Activation::Done => Readback { ok: true, url: act_url, ..Readback::default() },
            Activation::Dialog(t) => Readback { ok: true, dialog: Some(t), ..Readback::default() },
            Activation::NotActionable => return Readback { error: Some("target not actionable at activation".into()), ..Readback::default() },
            Activation::Error(e) => return Readback { error: Some(e), activation: Some("dom_direct"), ..Readback::default() },
        };
        rb.activation = Some("dom_direct");
        if rb.dialog.is_none() {
            if rb.url.is_none() || job.expect_url.is_some() || job.role == "link" {
                rb.url = settle(d, tab, job, before_url);
            }
            rb.url_changed = matches!((before_url, rb.url.as_deref()), (Some(b), Some(a)) if a != b);
        }
        return rb;
    }
    if !job.natural
        && job.verb == Verb::Press
        && job.value.is_some_and(confirm::is_enter_key)
    {
        return send_dom_enter(d, tab, job, before_url);
    }
    trusted(d, tab, job, before_url)
}

fn send_dom_enter(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, before_url: Option<&str>) -> Readback {
    let armed = activate::arm_key_hit(d, tab);
    let mut rb = trusted(d, tab, job, before_url);
    if !armed || !rb.ok || rb.url_changed || rb.dialog.is_some() || rb.challenge.is_some() {
        return rb;
    }
    if activate::key_delivered(d, tab) != Some(false) {
        return rb;
    }
    match activate::dom_submit_with_url(d, tab, job.ref_id) {
        SubmitOutcome::Done { nav, url } => {
            rb.activation = Some("dom_submit_fallback");
            rb.url = url;
            rb.url = settle_submit(d, tab, job, before_url, nav, rb.url.clone());
            rb.url_changed = matches!((before_url, rb.url.as_deref()), (Some(b), Some(a)) if a != b);
            rb
        }
        SubmitOutcome::Dialog(t) => {
            rb.activation = Some("dom_submit_fallback");
            rb.dialog = Some(t);
            rb
        }
        SubmitOutcome::Skip => Readback {
            ok: false,
            error: Some("key event was not delivered to background tab".into()),
            ..rb
        },
        SubmitOutcome::Error(e) => Readback {
            ok: false,
            activation: Some("dom_submit_fallback"),
            error: Some(e),
            ..rb
        },
    }
}

fn settle_submit(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, before_url: Option<&str>, nav: bool, initial_url: Option<String>) -> Option<String> {
    let mut loaded = false;
    let mut url = initial_url.or_else(|| read_url(d, tab, &mut loaded));
    match (job.expect_url, before_url) {
        (Some(w), _) if !url.as_deref().is_some_and(|u| url_matches(u, w)) => {
            act::wait_url(d, tab, w, EXPECT_URL_WAIT_MS);
            url = read_url(d, tab, &mut loaded);
        }
        (None, Some(b)) if nav && url.as_deref() == Some(b) => {
            let nav_res = activate::await_nav(d, tab, b);
            if nav_res != Some(false) {
                url = read_url(d, tab, &mut loaded);
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
                while !cfg!(test) && url.as_deref() == Some(b) && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    url = read_url(d, tab, &mut loaded);
                }
            }
        }
        (None, Some(b)) if url.as_deref() == Some(b) && activate::await_change(d, tab, b) != Some(false) => {
            url = read_url(d, tab, &mut loaded);
        }
        _ => {}
    }
    let document_changed = matches!((url.as_deref(), before_url), (Some(u), b) if b.is_none_or(|b| base(u) != base(b)));
    if !loaded && document_changed && (nav || job.expect_url.is_some()) {
        act::wait_load(d, tab, LOAD_WAIT_MS);
    }
    url
}

fn read_url(d: &mut dyn Driver, tab: &str, loaded: &mut bool) -> Option<String> {
    act::current_url(d, tab).or_else(|| {
        act::wait_load(d, tab, LOAD_WAIT_MS);
        *loaded = true;
        act::current_url(d, tab)
    })
}

fn base(url: &str) -> &str {
    url.split('#').next().unwrap_or(url)
}

fn settle(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, before_url: Option<&str>) -> Option<String> {
    let link = job.role == "link";
    let mut loaded = false;
    let mut url = read_url(d, tab, &mut loaded);
    match (job.expect_url, before_url) {
        (Some(w), _) if !url.as_deref().is_some_and(|u| url_matches(u, w)) => {
            act::wait_url(d, tab, w, EXPECT_URL_WAIT_MS);
            url = read_url(d, tab, &mut loaded);
        }
        (None, Some(b)) if link && url.as_deref() == Some(b) && activate::await_change(d, tab, b) != Some(false) => url = read_url(d, tab, &mut loaded),
        _ => {}
    }
    let document_changed = matches!((url.as_deref(), before_url), (Some(u), b) if b.is_none_or(|b| base(u) != base(b)));
    if link && !loaded && document_changed {
        act::wait_load(d, tab, LOAD_WAIT_MS);
    }
    url
}

fn trusted(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, before_url: Option<&str>) -> Readback {
    let a = Act { verb: job.verb, ref_id: job.ref_id, value: job.value, timeout_ms: job.timeout_ms, force: job.probe.is_some_and(|p| p.actionable()) };
    act::dispatch(d, tab, a, before_url)
}

pub fn check_fill(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, rb: &mut Readback) {
    if rb.activation == Some("dom_fill_direct") {
        return;
    }
    if let (Verb::Fill, true, Some(r), Some(v)) = (job.verb, rb.filled, job.ref_id, job.value) {
        match activate::verify_fill(d, tab, r, job.role, v) {
            FillCheck::Held => {}
            FillCheck::Set => rb.activation = Some("dom_fill_fallback"),
            FillCheck::Failed => rb.filled = false,
        }
    }
}

pub fn redeliver(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, rb: &Readback) -> Option<Activation> {
    let r = job.click_ref()?;
    if rb.activation.is_some() || !activate::may_fallback(job.role, job.probe.as_ref()) || activate::delivered(d, tab, r) != Some(false) {
        return None;
    }
    Some(activate::dom_activate(d, tab, r))
}

#[cfg(test)]
mod tests;
