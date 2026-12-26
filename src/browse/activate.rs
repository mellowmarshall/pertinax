use super::act::Driver;
use crate::ledger::redact::scrub_urls;
use serde::Deserialize;
use serde_json::{Value, json};

macro_rules! actionable_js {
    () => {
        "const D=e.ownerDocument,W=D.defaultView||window,cs=W.getComputedStyle(e),q=e.getBoundingClientRect(),cx=q.left+q.width/2,cy=q.top+q.height/2,inview=cx>=0&&cy>=0&&cx<W.innerWidth&&cy<W.innerHeight,top=inview?D.elementFromPoint(cx,cy):null,visible=e.isConnected&&q.width>0&&q.height>0&&cs.display!=='none'&&cs.visibility!=='hidden'&&cs.visibility!=='collapse'&&parseFloat(cs.opacity)>0&&!e.closest('[inert]')&&(!e.checkVisibility||e.checkVisibility({opacityProperty:true,visibilityProperty:true})),enabled=!e.matches(':disabled')&&!e.closest('[aria-disabled=\"true\"]'),uncovered=inview&&!!top&&(top===e||e.contains(top));"
    };
}

const PROBE: &str = concat!(
    "(e)=>new Promise(res=>{const V=e.ownerDocument.defaultView||window,k='__pertinaxHits';if(!e[k+'Armed']){e[k+'Armed']=1;for(const t of ['mousedown','click'])e.addEventListener(t,()=>{V[k]=(V[k]||0)+1},true)}V[k]=0;let r=e.getBoundingClientRect(),moved=false;if(r.bottom<0||r.right<0||r.top>V.innerHeight||r.left>V.innerWidth){e.scrollIntoView({block:'center',inline:'center'});r=e.getBoundingClientRect();moved=true}let done=0;const fin=f=>{if(done)return;done=1;",
    actionable_js!(),
    "const nt=!!(e.onpointerdown||e.onmousedown||(typeof e.matches==='function'&&e.matches('[data-radix-collection-item],[aria-haspopup=\"menu\"],[aria-haspopup=\"listbox\"],[aria-haspopup=\"dialog\"],[role=\"combobox\"],[role=\"listbox\"],[role=\"menuitem\"],[role=\"slider\"],input[type=\"file\"]')));res({connected:e.isConnected,visible,enabled,uncovered,stable:Math.abs(q.x-r.x)<1&&Math.abs(q.y-r.y)<1&&Math.abs(q.width-r.width)<1&&Math.abs(q.height-r.height)<1,frames:f,needs_trusted:nt,vx:q.left+q.width/2,vy:q.top+q.height/2,vw:W.innerWidth||0,vh:W.innerHeight||0,w:q.width,h:q.height,outer_w:W.outerWidth||0})};if(V.document.hidden||V.document.visibilityState==='hidden')return fin(false);const chk=()=>{const s=e.getBoundingClientRect();if(!moved&&Math.abs(s.x-r.x)<1&&Math.abs(s.y-r.y)<1&&Math.abs(s.width-r.width)<1&&Math.abs(s.height-r.height)<1)fin(true);else V.setTimeout(()=>fin(true),40)};V.requestAnimationFrame(chk);V.setTimeout(()=>fin(false),30)})"
);

macro_rules! text_field_js {
    () => {
        "const field=(e instanceof W.HTMLInputElement&&!/^(file|checkbox|radio|submit|button|reset|image|hidden|range|color)$/i.test(e.type))||e instanceof W.HTMLTextAreaElement;"
    };
}

const FILL_PROBE: &str = concat!(
    "(e)=>new Promise(res=>{const V=e.ownerDocument.defaultView||window;const r=e.getBoundingClientRect();if(r.bottom<0||r.right<0||r.top>V.innerHeight||r.left>V.innerWidth)e.scrollIntoView({block:'center',inline:'center'});let done=0;const fin=f=>{if(done)return;done=1;",
    actionable_js!(),
    text_field_js!(),
    "res({connected:e.isConnected,visible,enabled:enabled&&field&&!e.readOnly,uncovered,stable:true,frames:f})};if(V.document.hidden||V.document.visibilityState==='hidden')return fin(false);V.requestAnimationFrame(()=>fin(true));V.setTimeout(()=>fin(false),30)})"
);

const FILL_DIRECT: &str = concat!(
    "(e,v)=>{if(!e.isConnected)return 'skip';",
    actionable_js!(),
    text_field_js!(),
    "if(!field)return 'skip';const d=Object.getOwnPropertyDescriptor(e instanceof W.HTMLInputElement?W.HTMLInputElement.prototype:W.HTMLTextAreaElement.prototype,'value');if(!d||!d.set||!(visible&&enabled&&uncovered)||e.readOnly||!e.isConnected)return 'skip';const n=s=>String(s).toLowerCase().replace(/[^\\p{L}\\p{N}]/gu,'');e.focus({preventScroll:true});d.set.call(e,v);e.dispatchEvent(new Event('input',{bubbles:true,composed:true}));e.dispatchEvent(new Event('change',{bubbles:true}));return e.value===v||(n(v)!==''&&n(e.value)===n(v))?'set':'fail'}"
);

const SETTLE: &str = "(_,b)=>new Promise(res=>{const W=window;if(location.href!==b)return res(true);let t=0;const o=new MutationObserver(()=>fin(true)),fin=v=>{o.disconnect();W.clearTimeout(t);W.removeEventListener('hashchange',h);res(v)},h=()=>fin(true);o.observe(document,{subtree:true,childList:true,attributes:true,characterData:true});W.addEventListener('hashchange',h);t=W.setTimeout(()=>fin(location.href!==b),400)})";

const WAIT_MUTATE: &str = "(_,ms)=>new Promise(res=>{const W=window;let t=0;const o=new MutationObserver(()=>fin(true)),fin=v=>{o.disconnect();W.clearTimeout(t);res(v)};o.observe(document,{subtree:true,childList:true,attributes:true,characterData:true});t=W.setTimeout(()=>fin(false),Math.max(20,Math.min(Number(ms)||250,1500)))})";

const WAIT_NAV: &str = "(_,b)=>new Promise(res=>{const W=window;if(location.href!==b)return res(true);let t=0;const fin=v=>{W.clearTimeout(t);W.removeEventListener('pagehide',h);W.removeEventListener('hashchange',h);res(v)},h=()=>fin(true);W.addEventListener('pagehide',h);W.addEventListener('hashchange',h);t=W.setTimeout(()=>fin(location.href!==b),2500)})";

const KEY_ARM: &str = "()=>{const W=window,k='__pertinaxKeyHits';if(!W[k+'Armed']){W[k+'Armed']=1;document.addEventListener('keydown',()=>{W[k]=(W[k]||0)+1},true)}W[k]=0;return true}";

const KEY_HITS: &str = "()=>window.__pertinaxKeyHits||0";

macro_rules! dom_submit_body_js {
    () => {
        "if(!e||!e.isConnected)return {res:'skip'};const D=e.ownerDocument||document,W=D.defaultView||window;if((e.matches&&e.matches(':disabled'))||(e.closest&&e.closest('[inert],[aria-hidden=\"true\"]')))return {res:'skip'};const runSub=(f,fn)=>{const same=!f.target||f.target==='_self';let nav=false;const onS=ev=>{nav=same&&!ev.defaultPrevented;};f.addEventListener('submit',onS,{once:true});try{fn();}finally{f.removeEventListener('submit',onS);}return nav;};try{if(e instanceof W.HTMLButtonElement||e.getAttribute('role')==='button'||e instanceof W.HTMLAnchorElement){const nav=e.form?runSub(e.form,()=>e.click()):(()=>{e.click();return false;})();return {res:'done',nav,url:String(W.location.href||'')};}const f=e.form;if(!f||!f.isConnected)return {res:'skip'};if(typeof f.requestSubmit==='function'){const nav=runSub(f,()=>f.requestSubmit());return {res:'done',nav,url:String(W.location.href||'')};}const b=f.querySelector('button[type=\"submit\"]:not(:disabled),input[type=\"submit\"]:not(:disabled),button:not([type=\"button\"]):not([type=\"reset\"]):not(:disabled)');if(b){const nav=runSub(f,()=>b.click());return {res:'done',nav,url:String(W.location.href||'')};}return {res:'skip'};}catch(_){return {res:'skip'};}"
    };
}

const DOM_SUBMIT_REF: &str = concat!("(e)=>{", dom_submit_body_js!(), "}");
const DOM_SUBMIT_ACTIVE: &str = concat!("()=>{const e=document.activeElement;", dom_submit_body_js!(), "}");

const HITS: &str = "(e)=>(e.ownerDocument.defaultView||window).__pertinaxHits||0";

const ACTIVATE: &str = concat!("(e)=>{if(!e.isConnected)return {res:'not_actionable'};", actionable_js!(), "if(!(visible&&enabled&&uncovered))return {res:'not_actionable'};try{e.click();return {res:'done',url:String(W.location.href||'')};}finally{W.__pertinaxActing=false;W.__pertinaxActEndTs=Date.now()+250;}}");

const ACTIVE_FILL_MATCH: &str = "(_,v)=>{const e=document.activeElement;if(!e||!(e instanceof HTMLInputElement||e instanceof HTMLTextAreaElement))return false;const n=s=>String(s).toLowerCase().replace(/[^\\p{L}\\p{N}]/gu,'');return e.value===v||n(e.value)===n(v);}";

const FOCUS_AND_VALUE: &str = "(e)=>{const a=e.ownerDocument.activeElement;const focused=!!a&&(a===e||e.contains(a));const val=String((e&&(e.value!==undefined?e.value:e.textContent))||'');return {focused,val};}";

const FILL_CHECK: &str = "(e,v)=>{const W=e.ownerDocument.defaultView||window,inp=e instanceof W.HTMLInputElement,ta=e instanceof W.HTMLTextAreaElement;if(!inp&&!ta)return 'ok';const n=s=>String(s).toLowerCase().replace(/[^\\p{L}\\p{N}]/gu,'');if(e.value===v||n(e.value)===n(v))return 'ok';const ae=W.document.activeElement;if(ae&&(ae instanceof W.HTMLInputElement||ae instanceof W.HTMLTextAreaElement)&&(ae.value===v||n(ae.value)===n(v)))return 'ok';const d=Object.getOwnPropertyDescriptor(inp?W.HTMLInputElement.prototype:W.HTMLTextAreaElement.prototype,'value');if(!d||!d.set||e.disabled||e.readOnly||!e.isConnected)return 'fail';e.focus();d.set.call(e,v);e.dispatchEvent(new Event('input',{bubbles:true,composed:true}));e.dispatchEvent(new Event('change',{bubbles:true}));return e.value===v?'set':'fail'}";

const FILLABLE: &[&str] = &["textbox", "searchbox", "spinbutton"];

const ACTIVATABLE: &[&str] = &["button", "link", "checkbox", "radio", "switch", "tab", "menuitem", "menuitemcheckbox", "menuitemradio", "option", "treeitem"];

pub fn is_label_choice_role(role: &str) -> bool {
    matches!(role, "radio" | "checkbox" | "switch")
}

macro_rules! label_resolve_js {
    () => {
        "const D=e.ownerDocument,W=D.defaultView||window;if(!e.isConnected||e.matches(':disabled')||e.getAttribute('aria-disabled')==='true'||e.closest('[inert],[aria-hidden=\"true\"]'))return null;let lbl=(e.labels&&e.labels.length?e.labels[0]:null);if(!lbl&&e.id){const esc=W.CSS&&W.CSS.escape?W.CSS.escape(e.id):String(e.id).replace(/([\"\\\\])/g,'\\\\$1');lbl=D.querySelector('label[for=\"'+esc+'\"]');}if(!lbl)lbl=e.closest('label');if(!lbl||lbl===e||!lbl.isConnected)return null;lbl.scrollIntoView({block:'center',inline:'center',behavior:'instant'});const cs=W.getComputedStyle(lbl),r=lbl.getBoundingClientRect();if(!r||r.width<=1||r.height<=1||cs.display==='none'||cs.visibility==='hidden'||cs.visibility==='collapse'||!(parseFloat(cs.opacity)>0))return null;const vw=W.innerWidth||0,vh=W.innerHeight||0,cy=r.top+r.height/2;let pt=null;for(const cx of [r.left+Math.min(24,r.width/2),r.left+r.width/2]){if(cx<0||cy<0||cx>=vw||cy>=vh)continue;const top=D.elementFromPoint(cx,cy);if(top&&(top===lbl||lbl.contains(top)||top===e)){pt={vx:cx,vy:cy,vw,vh,w:r.width,h:r.height,outer_w:W.outerWidth||0};break;}}"
    };
}

const LABEL_VIEWPORT_POS: &str = concat!(
    "(e)=>{const W0=e.ownerDocument&&e.ownerDocument.defaultView||window;if(W0!==W0.top)return null;",
    label_resolve_js!(),
    "return pt;}"
);

const ACTIVATE_LABEL: &str = concat!(
    "(e)=>{const fn=()=>{",
    label_resolve_js!(),
    "if(!pt)return null;lbl.click();return 'done';};return fn()||'not_actionable';}"
);

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq)]
pub struct ClickProbe {
    pub connected: bool,
    pub visible: bool,
    pub enabled: bool,
    pub uncovered: bool,
    pub stable: bool,
    pub frames: bool,
    #[serde(default)]
    pub needs_trusted: bool,
    #[serde(default)]
    pub vx: Option<f64>,
    #[serde(default)]
    pub vy: Option<f64>,
    #[serde(default)]
    pub vw: Option<f64>,
    #[serde(default)]
    pub vh: Option<f64>,
    #[serde(default)]
    pub w: Option<f64>,
    #[serde(default)]
    pub h: Option<f64>,
    #[serde(default)]
    pub outer_w: f64,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
pub struct ElementViewportPos {
    pub vx: f64,
    pub vy: f64,
    pub vw: f64,
    pub vh: f64,
    pub w: f64,
    pub h: f64,
    #[serde(default)]
    pub outer_w: f64,
}

const VIEWPORT_POS: &str = "(e)=>{if(!e||!e.isConnected)return null;e.scrollIntoView({block:'center',inline:'center'});const r=e.getBoundingClientRect();const vw=window.innerWidth||0,vh=window.innerHeight||0;if(!r||r.width<=1||r.height<=1||r.bottom<=0||r.right<=0||r.top>=vh||r.left>=vw)return null;return {vx:r.left+r.width/2,vy:r.top+r.height/2,vw,vh,w:r.width,h:r.height,outer_w:window.outerWidth||0};}";

pub fn viewport_pos(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<ElementViewportPos> {
    serde_json::from_value(eval(d, tab, Some(ref_id), VIEWPORT_POS, None)?).ok()
}

pub fn label_viewport_pos(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<ElementViewportPos> {
    serde_json::from_value(eval(d, tab, Some(ref_id), LABEL_VIEWPORT_POS, None)?).ok()
}

impl ClickProbe {
    pub fn actionable(&self) -> bool {
        self.connected && self.visible && self.enabled && self.uncovered && self.stable
    }

    pub fn viewport_pos(&self) -> Option<ElementViewportPos> {
        let (vx, vy, vw, vh, w, h) = (self.vx?, self.vy?, self.vw?, self.vh?, self.w?, self.h?);
        (vw > 1.0 && vh > 1.0 && w > 1.0 && h > 1.0).then_some(ElementViewportPos { vx, vy, vw, vh, w, h, outer_w: self.outer_w })
    }
}

const FAST_EVAL_TIMEOUT_MS: u64 = 350;
const SETTLE_EVAL_TIMEOUT_MS: u64 = 650;

pub fn is_hidden_error(msg: &str) -> bool {
    let low = msg.to_ascii_lowercase();
    low.contains("is hidden") || low.contains("not visible")
}

#[derive(Debug, Clone, PartialEq)]
pub enum ProbeCheck {
    Ready(ClickProbe),
    Hidden(String),
    None,
}

fn eval_t(d: &mut dyn Driver, tab: &str, ref_id: Option<&str>, expr: &str, arg: Option<&str>, timeout_ms: u64) -> Result<Value, String> {
    let mut args = json!({"tab": tab, "expression": expr, "timeout": timeout_ms});
    if let Some(r) = ref_id {
        args["ref"] = json!(r);
    }
    if let Some(a) = arg {
        args["arg"] = json!(a);
    }
    let out = d.call("eval", args, timeout_ms.max(1_500)).map_err(|e| e.to_string())?;
    if out.is_error {
        return Err(out.text);
    }
    out.structured.and_then(|s| s.get("value").cloned()).ok_or_else(|| "missing eval value".into())
}

fn eval(d: &mut dyn Driver, tab: &str, ref_id: Option<&str>, expr: &str, arg: Option<&str>) -> Option<Value> {
    eval_t(d, tab, ref_id, expr, arg, FAST_EVAL_TIMEOUT_MS).ok()
}

pub fn probe_checked(d: &mut dyn Driver, tab: &str, ref_id: &str) -> ProbeCheck {
    match eval_t(d, tab, Some(ref_id), PROBE, None, FAST_EVAL_TIMEOUT_MS) {
        Ok(v) => match serde_json::from_value::<ClickProbe>(v) {
            Ok(p) if !p.visible => ProbeCheck::Hidden("target is hidden".into()),
            Ok(p) => ProbeCheck::Ready(p),
            Err(_) => ProbeCheck::None,
        },
        Err(e) if is_hidden_error(&e) => ProbeCheck::Hidden(e),
        Err(_) => ProbeCheck::None,
    }
}

pub fn probe(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<ClickProbe> {
    match probe_checked(d, tab, ref_id) {
        ProbeCheck::Ready(p) => Some(p),
        ProbeCheck::Hidden(_) | ProbeCheck::None => None,
    }
}

pub fn fillable(role: &str) -> bool {
    FILLABLE.contains(&role)
}

pub fn probe_fill(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<ClickProbe> {
    serde_json::from_value(eval(d, tab, Some(ref_id), FILL_PROBE, None)?).ok()
}

pub fn dom_fill(d: &mut dyn Driver, tab: &str, ref_id: &str, value: &str) -> bool {
    eval(d, tab, Some(ref_id), FILL_DIRECT, Some(value)).as_ref().and_then(Value::as_str) == Some("set")
}

pub fn await_change(d: &mut dyn Driver, tab: &str, before_url: &str) -> Option<bool> {
    eval_t(d, tab, None, SETTLE, Some(before_url), SETTLE_EVAL_TIMEOUT_MS).ok()?.as_bool()
}

pub fn await_nav(d: &mut dyn Driver, tab: &str, before_url: &str) -> Option<bool> {
    eval_t(d, tab, None, WAIT_NAV, Some(before_url), 2_800).ok()?.as_bool()
}

pub fn arm_key_hit(d: &mut dyn Driver, tab: &str) -> bool {
    eval(d, tab, None, KEY_ARM, None).as_ref().and_then(Value::as_bool) == Some(true)
}

pub fn key_delivered(d: &mut dyn Driver, tab: &str) -> Option<bool> {
    eval(d, tab, None, KEY_HITS, None)?.as_u64().map(|n| n > 0)
}

#[derive(Debug, Clone, PartialEq)]
pub enum SubmitOutcome {
    Done { nav: bool, url: Option<String> },
    Dialog(String),
    Skip,
    Error(String),
}

pub fn dom_submit_with_url(d: &mut dyn Driver, tab: &str, ref_id: Option<&str>) -> SubmitOutcome {
    let mut args = json!({"tab": tab, "expression": if ref_id.is_some() { DOM_SUBMIT_REF } else { DOM_SUBMIT_ACTIVE }, "timeout": FAST_EVAL_TIMEOUT_MS});
    if let Some(r) = ref_id {
        args["ref"] = json!(r);
    }
    let out = match d.call("eval", args, 1_500) {
        Ok(o) => o,
        Err(e) => return SubmitOutcome::Error(e.to_string()),
    };
    if out.is_error {
        let first = scrub_urls(&out.text.lines().next().unwrap_or_default().chars().take(120).collect::<String>());
        return if first.to_lowercase().contains("dialog") { SubmitOutcome::Dialog(first) } else { SubmitOutcome::Error(first) };
    }
    let Some(obj) = out.structured.as_ref().and_then(|s| s.get("value")).and_then(Value::as_object) else {
        return SubmitOutcome::Error("unexpected submit result".into());
    };
    match obj.get("res").and_then(Value::as_str) {
        Some("done") => SubmitOutcome::Done {
            nav: obj.get("nav").and_then(Value::as_bool).unwrap_or(false),
            url: obj.get("url").and_then(Value::as_str).filter(|u| !u.is_empty()).map(String::from),
        },
        Some("skip") => SubmitOutcome::Skip,
        _ => SubmitOutcome::Error("unexpected submit result".into()),
    }
}

pub fn wait_dom_mutation(d: &mut dyn Driver, tab: &str, timeout_ms: u64) -> bool {
    let ms = timeout_ms.clamp(20, 1_500);
    eval_t(d, tab, None, WAIT_MUTATE, Some(&ms.to_string()), ms + 250)
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

pub fn delivered(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<bool> {
    eval(d, tab, Some(ref_id), HITS, None)?.as_u64().map(|n| n > 0)
}

pub fn may_fallback(role: &str, probe: Option<&ClickProbe>) -> bool {
    ACTIVATABLE.contains(&role) && probe.is_some_and(ClickProbe::actionable)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Activation {
    Done,
    Dialog(String),
    NotActionable,
    Error(String),
}

fn eval_activate_with_url(d: &mut dyn Driver, tab: &str, ref_id: &str, expr: &str) -> (Activation, Option<String>) {
    let out = match d.call("eval", json!({"tab": tab, "ref": ref_id, "expression": expr, "timeout": FAST_EVAL_TIMEOUT_MS}), 1_500) {
        Ok(o) => o,
        Err(e) => return (Activation::Error(e.to_string()), None),
    };
    if out.is_error {
        let first = scrub_urls(&out.text.lines().next().unwrap_or_default().chars().take(120).collect::<String>());
        return (if first.to_lowercase().contains("dialog") { Activation::Dialog(first) } else { Activation::Error(first) }, None);
    }
    let val = out.structured.as_ref().and_then(|s| s.get("value"));
    if let Some(s) = val.and_then(Value::as_str) {
        return match s {
            "done" => (Activation::Done, None),
            "not_actionable" => (Activation::NotActionable, None),
            _ => (Activation::Error("unexpected activation result".into()), None),
        };
    }
    if let Some(obj) = val.and_then(Value::as_object) {
        return match obj.get("res").and_then(Value::as_str) {
            Some("done") => (
                Activation::Done,
                obj.get("url").and_then(Value::as_str).filter(|u| !u.is_empty()).map(String::from),
            ),
            Some("not_actionable") => (Activation::NotActionable, None),
            _ => (Activation::Error("unexpected activation result".into()), None),
        };
    }
    (Activation::Error("unexpected activation result".into()), None)
}

pub fn dom_activate_with_url(d: &mut dyn Driver, tab: &str, ref_id: &str) -> (Activation, Option<String>) {
    eval_activate_with_url(d, tab, ref_id, ACTIVATE)
}

pub fn dom_activate(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Activation {
    eval_activate_with_url(d, tab, ref_id, ACTIVATE).0
}

pub fn dom_click_label(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Activation {
    eval_activate_with_url(d, tab, ref_id, ACTIVATE_LABEL).0
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FillCheck {
    Held,
    Set,
    Failed,
}

pub fn focus_and_value(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<(bool, String)> {
    let v = eval(d, tab, Some(ref_id), FOCUS_AND_VALUE, None)?;
    let focused = v.get("focused")?.as_bool()?;
    let val = v.get("val").and_then(Value::as_str).unwrap_or_default().to_string();
    Some((focused, val))
}

pub fn verify_fill(d: &mut dyn Driver, tab: &str, ref_id: &str, role: &str, value: &str) -> FillCheck {
    if !fillable(role) {
        return FillCheck::Held;
    }
    if role == "searchbox"
        && eval(d, tab, None, ACTIVE_FILL_MATCH, Some(value)).as_ref().and_then(Value::as_bool) == Some(true)
    {
        return FillCheck::Held;
    }
    match eval(d, tab, Some(ref_id), FILL_CHECK, Some(value)) {
        Some(v) => match v.as_str() {
            Some("ok") => FillCheck::Held,
            Some("set") => FillCheck::Set,
            _ => FillCheck::Failed,
        },
        None => {
            if eval(d, tab, None, ACTIVE_FILL_MATCH, Some(value)).as_ref().and_then(Value::as_bool) == Some(true) {
                FillCheck::Held
            } else {
                FillCheck::Failed
            }
        }
    }
}

#[cfg(test)]
mod tests;
