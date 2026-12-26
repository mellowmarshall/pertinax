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
