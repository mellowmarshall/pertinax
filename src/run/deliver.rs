use crate::browse::act::{self, Act, Driver, Readback};
use crate::browse::activate::{self, Activation, ClickProbe, FillCheck};
use crate::grammar::step::Verb;

pub struct Delivery<'a> {
    pub verb: Verb,
    pub ref_id: Option<&'a str>,
    pub value: Option<&'a str>,
    pub role: &'a str,
    pub probe: Option<ClickProbe>,
    pub timeout_ms: u64,
}

impl Delivery<'_> {
    fn click_ref(&self) -> Option<&str> {
        self.ref_id.filter(|_| self.verb == Verb::Click)
    }

    fn direct(&self) -> bool {
        self.click_ref().is_some() && self.probe.is_some_and(|p| !p.frames) && activate::may_fallback(self.role, self.probe.as_ref())
    }
}

pub fn probe_for(d: &mut dyn Driver, tab: &str, verb: Verb, ref_id: Option<&str>) -> Option<ClickProbe> {
    ref_id.filter(|_| verb == Verb::Click).and_then(|r| activate::probe(d, tab, r))
}

pub fn send(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, before_url: Option<&str>) -> Readback {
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
            rb.url = act::current_url(d, tab);
            rb.url_changed = matches!((before_url, rb.url.as_deref()), (Some(b), Some(a)) if a != b);
        }
        return rb;
    }
    trusted(d, tab, job, before_url)
}

fn trusted(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, before_url: Option<&str>) -> Readback {
    let a = Act { verb: job.verb, ref_id: job.ref_id, value: job.value, timeout_ms: job.timeout_ms, force: job.probe.is_some_and(|p| p.actionable()) };
    act::dispatch(d, tab, a, before_url)
}

pub fn check_fill(d: &mut dyn Driver, tab: &str, job: &Delivery<'_>, rb: &mut Readback) {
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
