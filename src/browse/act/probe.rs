use super::Driver;
use crate::safety::confirm::FieldMeta;
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct OpaqueSurface {
    pub tag: String,
    pub label: String,
}

const OPAQUE_PROBE: &str = "Array.from(document.querySelectorAll('canvas,embed,object,iframe,video,svg[role=img]')).filter(e=>{const r=e.getBoundingClientRect();return r.width>8&&r.height>8}).slice(0,16).map(e=>({tag:e.tagName.toLowerCase(),label:(e.getAttribute('aria-label')||e.getAttribute('title')||e.getAttribute('name')||'').slice(0,80)}))";

const FIELD_PROBE: &str = "(e)=>({type:String(e.type||''),autocomplete:String(e.autocomplete||e.getAttribute('autocomplete')||''),name:String(e.name||e.getAttribute('name')||''),id:String(e.id||''),label:String(e.getAttribute('aria-label')||(e.labels&&e.labels[0]?e.labels[0].textContent:'')||'').slice(0,120),role:String(e.getAttribute('role')||''),form_method:String((e.form&&e.form.method)||''),form_action:String((e.form&&e.form.getAttribute('action'))||'').slice(0,160)})";

const ACTIVE_FIELD_PROBE: &str = "(()=>{const e=document.activeElement;if(!e)return null;const t=(e.tagName||'').toLowerCase();const r=String(e.getAttribute('role')||'').toLowerCase();if(t!=='input'&&t!=='textarea'&&r!=='searchbox'&&r!=='textbox'&&r!=='combobox')return null;return {type:String(e.type||''),autocomplete:String(e.autocomplete||e.getAttribute('autocomplete')||''),name:String(e.name||e.getAttribute('name')||''),id:String(e.id||''),label:String(e.getAttribute('aria-label')||(e.labels&&e.labels[0]?e.labels[0].textContent:'')||'').slice(0,120),role:r,form_method:String((e.form&&e.form.method)||''),form_action:String((e.form&&e.form.getAttribute('action'))||'').slice(0,160)};})()";

pub fn field_value(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<String> {
    let expr = "(e)=>String((e&&(e.value!==undefined?e.value:e.textContent))||'')";
    let out = d.call("eval", json!({"tab": tab, "ref": ref_id, "expression": expr, "timeout": 350}), 1_500).ok()?;
    if out.is_error {
        return None;
    }
    out.structured?.get("value")?.as_str().map(String::from)
}

pub fn active_field_value(d: &mut dyn Driver, tab: &str) -> Option<String> {
    let expr = "(()=>{const e=document.activeElement;return e&&'value' in e?String(e.value||''):'';})()";
    let out = d.call("eval", json!({"tab": tab, "expression": expr}), 2_000).ok()?;
    if out.is_error {
        return None;
    }
    out.structured?.get("value")?.as_str().map(String::from)
}

pub fn opaque_surfaces(d: &mut dyn Driver, tab: &str) -> Vec<OpaqueSurface> {
    let Ok(out) = d.call("eval", json!({"tab": tab, "expression": OPAQUE_PROBE}), 5_000) else {
        return Vec::new();
    };
    let items = out.structured.and_then(|s| s.get("value").cloned()).unwrap_or(Value::Null);
    items
        .as_array()
        .map(|a| {
            a.iter()
                .map(|v| OpaqueSurface {
                    tag: v["tag"].as_str().unwrap_or_default().to_string(),
                    label: v["label"].as_str().unwrap_or_default().to_string(),
                })
                .collect()
        })
        .unwrap_or_default()
}

pub fn field_meta(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<FieldMeta> {
    let out = d.call("eval", json!({"tab": tab, "ref": ref_id, "expression": FIELD_PROBE, "timeout": 350}), 1_500).ok()?;
    if out.is_error {
        return None;
    }
    serde_json::from_value(out.structured?.get("value")?.clone()).ok()
}

pub fn page_text(d: &mut dyn Driver, tab: &str) -> Option<String> {
    d.call("eval", json!({"tab": tab, "expression": "(document.body&&document.body.innerText||'').trim().slice(0,6000)"}), 3_000)
        .ok()
        .and_then(|o| (!o.is_error).then_some(o.structured)?.and_then(|s| s.get("value")?.as_str().map(String::from)))
}

const WAIT_PAGE_READY_JS: &str = r#"(_,arg)=>new Promise(res=>{
  const maxMs=Math.max(200,Math.min(Number(arg&&arg.maxMs)||5000,15000));
  const quietMs=Math.max(50,Math.min(Number(arg&&arg.quietMs)||150,1000));
  const settleCap=Math.max(quietMs,Math.min(Number(arg&&arg.settleCap)||1200,5000));
  const D=document,W=window;
  let done=0,qt=0,ct=0,ht=0,obs=null;
  const hasContent=()=>{
    const b=D.body;
    if(!b)return false;
    const t=(b.innerText||'').trim().length;
    return t>40||b.querySelectorAll('a,button,input,select,textarea,h1,main,[role]').length>=3||(t>0&&D.readyState==='complete');
  };
  const readyNow=()=>D.readyState==='complete'||(D.readyState==='interactive'&&hasContent());
  const fin=ok=>{
    if(done)return;
    done=1;
    if(obs)obs.disconnect();
    W.clearTimeout(qt);W.clearTimeout(ct);W.clearTimeout(ht);
    D.removeEventListener('DOMContentLoaded',chk);
    W.removeEventListener('load',chk);
    res(ok);
  };
  const armSettle=()=>{
    if(done)return;
    if(!ct)ct=W.setTimeout(()=>fin(true),settleCap);
    W.clearTimeout(qt);
    qt=W.setTimeout(()=>fin(true),quietMs);
  };
  const chk=()=>{
    if(done)return;
    if(readyNow())armSettle();
  };
  obs=new MutationObserver(()=>{if(done)return;if(ct)armSettle();else chk();});
  obs.observe(D.documentElement||D,{subtree:true,childList:true,attributes:false,characterData:true});
  D.addEventListener('DOMContentLoaded',chk);
  W.addEventListener('load',chk);
  ht=W.setTimeout(()=>fin(false),maxMs);
  chk();
})"#;

pub fn wait_page_ready_inner(d: &mut dyn Driver, tab: &str, max_ms: u64) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(max_ms);
    for attempt in 0..2 {
        let left = deadline.saturating_duration_since(std::time::Instant::now()).as_millis() as u64;
        if left < 200 {
            return false;
        }
        let arg = json!({"maxMs": left, "quietMs": 150, "settleCap": left.min(1_200)});
        match d.call("eval", json!({"tab": tab, "expression": WAIT_PAGE_READY_JS, "arg": arg, "timeout": left + 250}), left + 1_000) {
            Ok(out) if !out.is_error => {
                return out.structured.as_ref().and_then(|s| s.get("value")).and_then(Value::as_bool).unwrap_or(false);
            }
            Ok(out) if attempt == 0 => {
                let low = out.text.to_ascii_lowercase();
                if low.contains("navigated") || low.contains("context was destroyed") {
                    super::wait_load(d, tab, left.min(3_000));
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

pub fn wait_page_ready(d: &mut dyn Driver, tab: &str, max_ms: u64) -> bool {
    if cfg!(test) {
        return true;
    }
    wait_page_ready_inner(d, tab, max_ms)
}

pub fn active_field_meta(d: &mut dyn Driver, tab: &str) -> Option<FieldMeta> {
    let out = d.call("eval", json!({"tab": tab, "expression": ACTIVE_FIELD_PROBE}), 2_000).ok()?;
    if out.is_error {
        return None;
    }
    let val = out.structured?.get("value")?.clone();
    if val.is_null() {
        return None;
    }
    serde_json::from_value(val).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::client::{ClientError, ToolOutput};

    #[test]
    fn wait_page_ready_retries_once_after_redirect_context_loss() {
        struct RedirectDriver {
            calls: Vec<(String, Value)>,
        }
        impl Driver for RedirectDriver {
            fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
                self.calls.push((tool.into(), args));
                match self.calls.len() {
                    1 => Ok(ToolOutput { text: "Execution context was destroyed".into(), structured: None, is_error: true }),
                    2 => Ok(ToolOutput { text: String::new(), structured: Some(json!({})), is_error: false }),
                    _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false }),
                }
            }
        }
        let mut d = RedirectDriver { calls: Vec::new() };
        assert!(wait_page_ready_inner(&mut d, "7", 3_000));
        assert_eq!(d.calls.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(), vec!["eval", "wait_for", "eval"]);
        assert!(WAIT_PAGE_READY_JS.contains("MutationObserver") && WAIT_PAGE_READY_JS.contains("DOMContentLoaded") && WAIT_PAGE_READY_JS.contains("quietMs"));
    }
}
