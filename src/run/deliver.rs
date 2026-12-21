use crate::browse::act::{self, Act, Driver, Readback};
use crate::browse::activate::{self, Activation, ClickProbe, FillCheck};
use crate::dom::diff::url_matches;
use crate::grammar::step::Verb;

const LOAD_WAIT_MS: u64 = 3_000;
const EXPECT_URL_WAIT_MS: u64 = 2_500;

pub struct Delivery<'a> {
    pub verb: Verb,
    pub ref_id: Option<&'a str>,
    pub value: Option<&'a str>,
    pub role: &'a str,
    pub probe: Option<ClickProbe>,
    pub timeout_ms: u64,
    pub expect_url: Option<&'a str>,
}

impl Delivery<'_> {
    fn click_ref(&self) -> Option<&str> {
        self.ref_id.filter(|_| self.verb == Verb::Click)
    }

    fn direct(&self) -> bool {
        self.click_ref().is_some() && self.probe.is_some_and(|p| !p.frames) && activate::may_fallback(self.role, self.probe.as_ref())
    }

    fn fill_direct(&self) -> Option<(&str, &str)> {
        let starved = self.probe.is_some_and(|p| !p.frames && p.actionable());
        (self.verb == Verb::Fill && starved && activate::fillable(self.role)).then_some((self.ref_id?, self.value?))
    }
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
    if let Some((r, v)) = job.fill_direct()
        && activate::dom_fill(d, tab, r, v)
    {
        return Readback { ok: true, filled: true, activation: Some("dom_fill_direct"), ..Readback::default() };
    }
    if job.direct()
        && let Some(r) = job.click_ref()
    {
        let mut rb = match activate::dom_activate(d, tab, r) {
            Activation::Done => Readback { ok: true, ..Readback::default() },
            Activation::Dialog(t) => Readback { ok: true, dialog: Some(t), ..Readback::default() },
            Activation::NotActionable => return Readback { error: Some("target not actionable at activation".into()), ..Readback::default() },
            Activation::Error(e) => Readback { error: Some(e), activation: Some("dom_direct"), ..Readback::default() },
        };
        if !rb.ok {
            return rb;
        }
        rb.activation = Some("dom_direct");
        if rb.dialog.is_none() {
            rb.url = settle(d, tab, job, before_url);
            rb.url_changed = matches!((before_url, rb.url.as_deref()), (Some(b), Some(a)) if a != b);
        }
        return rb;
    }
    trusted(d, tab, job, before_url)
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
