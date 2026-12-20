use super::act::Driver;
use serde::Deserialize;
use serde_json::{Value, json};

const PROBE: &str = "(e)=>new Promise(res=>{const w=window,k='__domstepHits';if(!e[k+'Armed']){e[k+'Armed']=1;for(const t of ['mousedown','click'])e.addEventListener(t,()=>{w[k]=(w[k]||0)+1},true)}w[k]=0;let f=false;requestAnimationFrame(()=>{f=true});let r=e.getBoundingClientRect();if(r.bottom<0||r.right<0||r.top>innerHeight||r.left>innerWidth){e.scrollIntoView({block:'center',inline:'center'});r=e.getBoundingClientRect()}setTimeout(()=>{const q=e.getBoundingClientRect(),cs=getComputedStyle(e),cx=q.left+q.width/2,cy=q.top+q.height/2,inview=cx>=0&&cy>=0&&cx<innerWidth&&cy<innerHeight,top=inview?document.elementFromPoint(cx,cy):null;res({connected:e.isConnected,visible:q.width>0&&q.height>0&&cs.visibility!=='hidden'&&cs.display!=='none',enabled:!e.disabled&&e.getAttribute('aria-disabled')!=='true',uncovered:inview&&!!top&&(top===e||e.contains(top)),stable:Math.abs(q.x-r.x)<1&&Math.abs(q.y-r.y)<1&&Math.abs(q.width-r.width)<1&&Math.abs(q.height-r.height)<1,frames:f})},100)})";

const HITS: &str = "window.__domstepHits||0";

const ACTIVATE: &str = "(e)=>{if(!e.isConnected||e.disabled||e.getAttribute('aria-disabled')==='true')return false;e.click();return true}";

const FILL_CHECK: &str = "(e)=>{const v=__V__;if(e.value===v)return 'ok';const d=Object.getOwnPropertyDescriptor(Object.getPrototypeOf(e),'value');if(!d||!d.set||e.disabled||e.readOnly||!e.isConnected)return 'fail';e.focus();d.set.call(e,v);e.dispatchEvent(new Event('input',{bubbles:true}));e.dispatchEvent(new Event('change',{bubbles:true}));return e.value===v?'set':'fail'}";

const FILLABLE: &[&str] = &["textbox", "searchbox", "spinbutton"];

const ACTIVATABLE: &[&str] = &["button", "link", "checkbox", "radio", "switch", "tab", "menuitem", "menuitemcheckbox", "menuitemradio", "option", "treeitem"];

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq)]
pub struct ClickProbe {
    pub connected: bool,
    pub visible: bool,
    pub enabled: bool,
    pub uncovered: bool,
    pub stable: bool,
    pub frames: bool,
}

impl ClickProbe {
    pub fn actionable(&self) -> bool {
        self.connected && self.visible && self.enabled && self.uncovered && self.stable
    }
}

fn eval(d: &mut dyn Driver, tab: &str, ref_id: Option<&str>, expr: &str) -> Option<Value> {
    let mut args = json!({"tab": tab, "expression": expr});
    if let Some(r) = ref_id {
        args["ref"] = json!(r);
    }
    let out = d.call("eval", args, 3_000).ok()?;
    if out.is_error {
        return None;
    }
    out.structured?.get("value").cloned()
}

pub fn probe(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<ClickProbe> {
    serde_json::from_value(eval(d, tab, Some(ref_id), PROBE)?).ok()
}

pub fn delivered(d: &mut dyn Driver, tab: &str) -> Option<bool> {
    eval(d, tab, None, HITS)?.as_u64().map(|n| n > 0)
}

pub fn may_fallback(role: &str, probe: Option<&ClickProbe>) -> bool {
    ACTIVATABLE.contains(&role) && probe.is_some_and(ClickProbe::actionable)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Activation {
    Done,
    Dialog(String),
    Failed,
}

pub fn dom_activate(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Activation {
    let Ok(out) = d.call("eval", json!({"tab": tab, "ref": ref_id, "expression": ACTIVATE}), 3_000) else { return Activation::Failed };
    if out.is_error {
        let first: String = out.text.lines().next().unwrap_or_default().chars().take(120).collect();
        return if first.to_lowercase().contains("dialog") { Activation::Dialog(first) } else { Activation::Failed };
    }
    match out.structured.and_then(|s| s.get("value").and_then(Value::as_bool)) {
        Some(true) => Activation::Done,
        _ => Activation::Failed,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FillCheck {
    Held,
    Set,
    Failed,
}

pub fn verify_fill(d: &mut dyn Driver, tab: &str, ref_id: &str, role: &str, value: &str) -> FillCheck {
    if !FILLABLE.contains(&role) {
        return FillCheck::Held;
    }
    let expr = FILL_CHECK.replace("__V__", &Value::String(value.to_string()).to_string());
    match eval(d, tab, Some(ref_id), &expr).as_ref().and_then(Value::as_str) {
        Some("ok") => FillCheck::Held,
        Some("set") => FillCheck::Set,
        _ => FillCheck::Failed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::client::{ClientError, ToolOutput};

    struct Fake(Vec<Value>);

    impl Driver for Fake {
        fn call(&mut self, _tool: &str, _args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
            let v = self.0.remove(0);
            if let Some(t) = v.get("err").and_then(Value::as_str) {
                return Ok(ToolOutput { text: t.to_string(), structured: None, is_error: true });
            }
            Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false })
        }
    }

    #[test]
    fn forced_trusted_click_only_when_actionable() {
        let mut d = Fake(vec![json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": false})]);
        let p = probe(&mut d, "1", "e7").unwrap();
        assert!(p.actionable() && may_fallback("button", Some(&p)));
        for bad in [ClickProbe { uncovered: false, ..p }, ClickProbe { enabled: false, ..p }, ClickProbe { stable: false, ..p }] {
            assert!(!bad.actionable() && !may_fallback("button", Some(&bad)));
        }
        assert!(!may_fallback("textbox", Some(&p)) && !may_fallback("button", None));
    }

    #[test]
    fn hit_counter_reports_delivery() {
        let mut d = Fake(vec![json!(0), json!(2), json!(true), json!(false), json!({"err": "A confirm dialog is open: \"Really delete?\"."}), json!({"err": "No element"})]);
        assert_eq!(delivered(&mut d, "1"), Some(false));
        assert_eq!(delivered(&mut d, "1"), Some(true));
        assert_eq!(dom_activate(&mut d, "1", "e7"), Activation::Done);
        assert_eq!(dom_activate(&mut d, "1", "e7"), Activation::Failed);
        assert!(matches!(dom_activate(&mut d, "1", "e7"), Activation::Dialog(t) if t.contains("confirm dialog")));
        assert_eq!(dom_activate(&mut d, "1", "e7"), Activation::Failed);
    }

    #[test]
    fn fill_readback_detects_dropped_value() {
        let mut d = Fake(vec![json!("ok"), json!("set"), json!("fail")]);
        assert_eq!(verify_fill(&mut d, "1", "e5", "textbox", "a\"b"), FillCheck::Held);
        assert_eq!(verify_fill(&mut d, "1", "e5", "textbox", "x"), FillCheck::Set);
        assert_eq!(verify_fill(&mut d, "1", "e5", "searchbox", "x"), FillCheck::Failed);
        assert_eq!(verify_fill(&mut d, "1", "e5", "combobox", "x"), FillCheck::Held);
    }
}
