use super::act::Driver;
use crate::grammar::step::Step;
use crate::run::report::StepCtx;
use serde::Serialize;
use serde_json::{Value, json};
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OverlayCandidate {
    pub ref_id: String,
    pub role: String,
    pub name: String,
    pub prob: f64,
    pub rect: Option<Rect>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OverlayFrame {
    pub verb: String,
    pub query: String,
    pub tier: String,
    pub status: String,
    pub pick_ms: Option<f64>,
    pub margin: Option<f64>,
    pub top: Vec<OverlayCandidate>,
    pub picked_ref: Option<String>,
    pub brain_summary: String,
    pub escalation: Option<String>,
}

const RECT_PROBE: &str = "(e)=>{const r=e.getBoundingClientRect();const vw=window.innerWidth||0,vh=window.innerHeight||0;if(!r||r.width<=1||r.height<=1||r.bottom<=0||r.right<=0||r.top>=vh||r.left>=vw)return null;return {x:r.left,y:r.top,w:r.width,h:r.height};}";

const RENDER_JS: &str = r#"(_el, arg)=>{
  if(!arg)return false;
  const id='__domstep_overlay_root';
  let host=document.getElementById(id);
  if(host&&!host.__domstepShadow){host.remove();host=null;}
  if(!host){
    host=document.createElement('div');
    host.id=id;
    host.setAttribute('aria-hidden','true');
    host.setAttribute('role','presentation');
    host.setAttribute('data-domstep-overlay','1');
    host.style.cssText='position:fixed;inset:0;width:0;height:0;overflow:visible;pointer-events:none;z-index:2147483647;';
    host.__domstepShadow=host.attachShadow({mode:'closed'});
    (document.documentElement||document.body).appendChild(host);
  }
  const sr=host.__domstepShadow;
  if(!sr)return false;
  while(sr.firstChild)sr.removeChild(sr.firstChild);
  const el=(tag,css,txt)=>{const n=document.createElement(tag);if(css)n.style.cssText=css;if(txt!==undefined&&txt!==null)n.textContent=String(txt);return n;};
  const st=arg.status||'picked';
  const primaryColor=(st==='confirm'||st==='escalated')?'#ef4444':(st==='held'?'#f59e0b':(st==='visual'?'#a855f7':'#22c55e'));
  const tierColor=String(arg.tier||'').startsWith('BRAIN')?'#38bdf8':(String(arg.tier||'').startsWith('VISUAL')?'#c084fc':'#34d399');
  const vw=window.innerWidth||1280,vh=window.innerHeight||720;
  const top=Array.isArray(arg.top)?arg.top:[];
  const primaryIdx=arg.picked_ref?top.findIndex(c=>c.ref_id===arg.picked_ref):0;
  top.forEach((c,i)=>{
    if(!c||!c.rect)return;
    const r=c.rect;
    const isP=(i===primaryIdx)||(arg.picked_ref&&c.ref_id===arg.picked_ref);
    const col=isP?primaryColor:'rgba(148,163,184,0.82)';
    const box=el('div',`position:fixed;left:${r.x}px;top:${r.y}px;width:${r.w}px;height:${r.h}px;border-radius:6px;box-sizing:border-box;pointer-events:none;`+(isP?`border:2.5px solid ${col};box-shadow:0 0 0 2px ${col}55,0 0 22px 4px ${col}88,inset 0 0 12px ${col}33;`:`border:1.5px dashed ${col};background:rgba(15,23,42,0.06);`));
    if(isP){
      const cx=r.x+r.w/2,cy=r.y+r.h/2;
      const dot=el('div',`position:fixed;left:${cx-6}px;top:${cy-6}px;width:12px;height:12px;border-radius:50%;border:2px solid #fff;background:${col};box-shadow:0 0 10px ${col};pointer-events:none;`);
      sr.appendChild(dot);
    }
    const pct=(Number(c.prob||0)*100).toFixed(1)+'%';
    const py=r.y>=24?r.y-22:Math.min(vh-22,r.y+r.h+4);
    const px=Math.max(4,Math.min(vw-130,r.x));
    const pill=el('div',`position:fixed;left:${px}px;top:${py}px;padding:1px 6px;border-radius:999px;font:700 10px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;color:#fff;background:${isP?col:'rgba(15,23,42,0.85)'};box-shadow:0 2px 8px rgba(0,0,0,0.4);white-space:nowrap;pointer-events:none;`,`#${i+1} ${c.ref_id} · ${pct}`);
    sr.appendChild(box);
    sr.appendChild(pill);
  });
  const card=el('div','position:fixed;top:14px;right:14px;width:340px;max-width:calc(100vw - 28px);background:rgba(15,23,42,0.90);backdrop-filter:blur(12px);border:1px solid rgba(148,163,184,0.32);border-radius:12px;padding:11px 13px;color:#f8fafc;font:12px/1.38 ui-monospace,SFMono-Regular,Menlo,monospace;box-shadow:0 12px 32px rgba(0,0,0,0.48);pointer-events:none;');
  const hdr=el('div','display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;');
  hdr.appendChild(el('span',`padding:2px 7px;border-radius:999px;font:700 10px/1.3 ui-monospace,monospace;background:${tierColor}26;color:${tierColor};border:1px solid ${tierColor}66;`,arg.tier||'DOM: ModernBERT'));
  hdr.appendChild(el('span',`padding:2px 7px;border-radius:999px;font:700 10px/1.3 ui-monospace,monospace;background:${primaryColor}2b;color:${primaryColor};border:1px solid ${primaryColor}77;text-transform:uppercase;`,st));
  card.appendChild(hdr);
  card.appendChild(el('div','font-weight:700;font-size:12px;color:#f8fafc;margin-bottom:3px;word-break:break-word;',`${arg.verb||'step'} ${arg.query||''}`.trim()));
  const ms=arg.pick_ms!=null?`${Number(arg.pick_ms).toFixed(1)} ms`:'n/a';
  const mg=arg.margin!=null?Number(arg.margin).toFixed(3):'n/a';
  card.appendChild(el('div','font-size:10.5px;color:#94a3b8;margin-bottom:7px;',`pick: ${ms} · margin: ${mg} · top ${top.length}`));
  const list=el('div','display:flex;flex-direction:column;gap:4px;margin-bottom:8px;');
  top.forEach((c,i)=>{
    const isP=(i===primaryIdx)||(arg.picked_ref&&c.ref_id===arg.picked_ref);
    const p=Math.max(0,Math.min(1,Number(c.prob||0)));
    const row=el('div',`position:relative;padding:3px 6px;border-radius:6px;overflow:hidden;border:1px solid ${isP?primaryColor+'88':'rgba(148,163,184,0.16)'};background:rgba(30,41,59,0.72);`);
    row.appendChild(el('div',`position:absolute;left:0;top:0;bottom:0;width:${(p*100).toFixed(1)}%;background:${isP?primaryColor+'33':'rgba(148,163,184,0.16)'};`));
    const txt=el('div','position:relative;display:flex;justify-content:space-between;gap:6px;font-size:10.5px;');
    txt.appendChild(el('span','overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#e2e8f0;',`#${i+1} ${c.ref_id} ${c.role} "${c.name}"`));
    txt.appendChild(el('span',`flex-shrink:0;font-weight:700;color:${isP?primaryColor:'#cbd5e1'};`,(p*100).toFixed(1)+'%'));
    row.appendChild(txt);
    list.appendChild(row);
  });
  if(top.length===0){list.appendChild(el('div','font-size:10.5px;color:#94a3b8;','no DOM candidates'));}
  card.appendChild(list);
  const br=el('div','border-top:1px solid rgba(148,163,184,0.22);padding-top:6px;font-size:10.5px;line-height:1.35;color:#bae6fd;word-break:break-word;');
  const label=String(arg.tier||'').startsWith('BRAIN')?'Brain (Helium Med): ':'Brain: ';
  br.appendChild(el('span','font-weight:700;color:#7dd3fc;',label));
  br.appendChild(el('span','color:#e2e8f0;',arg.brain_summary||'standby'));
  if(arg.escalation){
    br.appendChild(el('div','margin-top:3px;color:#fca5a5;',`note: ${arg.escalation}`));
  }
  card.appendChild(br);
  sr.appendChild(card);
  return true;
}"#;

pub fn scrub_text(s: &str, secret: Option<&str>, max_chars: usize) -> String {
    let mut cleaned = match secret.filter(|v| !v.is_empty()) {
        Some(v) => s.replace(v, "[redacted]"),
        None => s.to_string(),
    };
    cleaned = cleaned.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let trimmed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = trimmed.chars().count();
    if count <= max_chars {
        return trimmed;
    }
    let head: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{head}…")
}

fn tier_label(ctx: &StepCtx, status: &str, brain_summary: Option<&str>) -> String {
    if ctx.visual.is_some() || status == "visual" {
        return "VISUAL: Dexter".into();
    }
    let escalated = matches!(status, "escalated" | "confirm" | "held");
    if escalated && brain_summary.is_some_and(|b| !b.trim().is_empty()) {
        return "BRAIN: Helium Med".into();
    }
    if ctx.picker.contains("lexical") {
        return "DOM: lexical".into();
    }
    "DOM: ModernBERT".into()
}

pub fn build_frame(
    step: &Step,
    ctx: &StepCtx,
    status: &str,
    picked_ref: Option<&str>,
    escalation: Option<&str>,
    brain_summary: Option<&str>,
    secret: Option<&str>,
) -> OverlayFrame {
    let query_raw = step
        .target
        .as_ref()
        .and_then(|t| t.query_text().or(match t {
            crate::grammar::step::TargetSpec::Ref(r) => Some(r.as_str()),
            _ => None,
        }))
        .unwrap_or_default();
    let mut ranked: Vec<OverlayCandidate> = ctx
        .candidates
        .iter()
        .enumerate()
        .map(|(i, c)| OverlayCandidate {
            ref_id: c.id.clone(),
            role: c.role.clone(),
            name: scrub_text(&c.name, secret, 56),
            prob: ctx.probs.get(i).copied().filter(|p| p.is_finite()).unwrap_or(0.0),
            rect: None,
        })
        .collect();
    ranked.sort_by(|a, b| b.prob.total_cmp(&a.prob));
    ranked.truncate(5);
    let tier = tier_label(ctx, status, brain_summary);
    let esc_clean = escalation.map(|e| scrub_text(e, secret, 140)).filter(|e| !e.is_empty());
    let brain = match brain_summary.map(str::trim).filter(|b| !b.is_empty()) {
        Some(b) => scrub_text(b, secret, 220),
        None if status == "visual" => "delegated to Dexter visual tier".into(),
        None if matches!(status, "escalated" | "confirm" | "held") => {
            esc_clean.clone().unwrap_or_else(|| "escalation requested".into())
        }
        None => "standby — handled locally by DOM picker".into(),
    };
    OverlayFrame {
        verb: step.verb.as_str().to_string(),
        query: scrub_text(query_raw, secret, 90),
        tier,
        status: status.to_string(),
        pick_ms: ctx.timing.as_ref().and_then(|t| t.model_ms.or(Some(t.wall_ms))),
        margin: ctx.margin.filter(|m| m.is_finite()),
        top: ranked,
        picked_ref: picked_ref.map(String::from),
        brain_summary: brain,
        escalation: esc_clean,
    }
}

pub fn fetch_rects(d: &mut dyn Driver, tab: &str, cands: &mut [OverlayCandidate]) {
    for c in cands.iter_mut() {
        let Ok(out) = d.call("eval", json!({"tab": tab, "ref": c.ref_id, "expression": RECT_PROBE}), 2_000) else {
            continue;
        };
        if out.is_error {
            continue;
        }
        let Some(v) = out.structured.as_ref().and_then(|s| s.get("value")) else {
            continue;
        };
        if v.is_null() {
            continue;
        }
        let (Some(x), Some(y), Some(w), Some(h)) = (v["x"].as_f64(), v["y"].as_f64(), v["w"].as_f64(), v["h"].as_f64()) else {
            continue;
        };
        if [x, y, w, h].iter().all(|n| n.is_finite()) && w > 1.0 && h > 1.0 {
            c.rect = Some(Rect { x, y, w, h });
        }
    }
}

pub fn render(d: &mut dyn Driver, tab: &str, frame: &OverlayFrame) {
    let arg: Value = serde_json::to_value(frame).unwrap_or(Value::Null);
    let _ = d.call("eval", json!({"tab": tab, "arg": arg, "expression": RENDER_JS}), 2_000);
}

pub fn clear(d: &mut dyn Driver, tab: &str) {
    let _ = d.call("eval", json!({"tab": tab, "expression": "(()=>{const h=document.getElementById('__domstep_overlay_root');if(h)h.remove();return true;})()"}), 2_000);
}

#[allow(clippy::too_many_arguments)]
pub fn paint_step(
    d: &mut dyn Driver,
    tab: &str,
    step: &Step,
    ctx: &StepCtx,
    status: &str,
    picked_ref: Option<&str>,
    escalation: Option<&str>,
    brain_summary: Option<&str>,
    secret: Option<&str>,
    hold_ms: u64,
) {
    let mut frame = build_frame(step, ctx, status, picked_ref, escalation, brain_summary, secret);
    fetch_rects(d, tab, &mut frame.top);
    render(d, tab, &frame);
    if hold_ms > 0 {
        std::thread::sleep(Duration::from_millis(hold_ms.min(10_000)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::client::{ClientError, ToolOutput};
    use crate::dom::candidates::Candidate;
    use crate::grammar::step::{TargetSpec, ValueSpec, Verb};
    use crate::run::resolve::PickTiming;

    fn cand(id: &str, name: &str) -> Candidate {
        Candidate { id: id.into(), role: "button".into(), name: name.into(), ancestor: String::new(), state: String::new(), value: None, lexical: 0.5, order: 0 }
    }

    struct MockDriver {
        calls: Vec<(String, Value)>,
    }

    impl Driver for MockDriver {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            self.calls.push((tool.into(), args.clone()));
            if args.get("ref").is_some() {
                return Ok(ToolOutput {
                    text: String::new(),
                    structured: Some(json!({"value": {"x": 10.0, "y": 20.0, "w": 80.0, "h": 30.0}})),
                    is_error: false,
                });
            }
            Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false })
        }
    }

    #[test]
    fn scrub_redacts_strips_controls_and_truncates() {
        assert_eq!(scrub_text("tok=s3cr3t\nok\nnext", Some("s3cr3t"), 40), "tok=[redacted] ok next");
        assert_eq!(scrub_text("abcdefghij", None, 5), "abcd…");
    }

    #[test]
    fn build_frame_ranks_top_five_and_hides_secrets() {
        let step = Step {
            verb: Verb::Fill,
            target: Some(TargetSpec::Query { text: "Password superSecret1".into(), role: None, within: None }),
            value: Some(ValueSpec::Literal("superSecret1".into())),
            expect: None,
            timeout_ms: None,
        };
        let mut ctx = StepCtx { picker: "http://sock".into(), margin: Some(0.42), timing: Some(PickTiming { wall_ms: 14.0, model_ms: Some(11.5) }), ..StepCtx::default() };
        for i in 0..7 {
            ctx.candidates.push(cand(&format!("e{i}"), &format!("btn {i} superSecret1")));
            ctx.probs.push(i as f64 / 10.0);
        }
        let f = build_frame(&step, &ctx, "picked", Some("e6"), None, None, Some("superSecret1"));
        assert_eq!(f.top.len(), 5);
        assert_eq!(f.top[0].ref_id, "e6");
        assert_eq!(f.tier, "DOM: ModernBERT");
        assert_eq!(f.pick_ms, Some(11.5));
        assert!(f.brain_summary.contains("standby"));
        let dumped = serde_json::to_string(&f).unwrap();
        assert!(!dumped.contains("superSecret1"));
    }

    #[test]
    fn tier_label_marks_brain_on_escalation_with_summary() {
        let step = Step { verb: Verb::Click, target: Some(TargetSpec::Query { text: "Details".into(), role: None, within: None }), value: None, expect: None, timeout_ms: None };
        let ctx = StepCtx::default();
        let f = build_frame(&step, &ctx, "escalated", None, Some("low margin"), Some("Helium chose card B after reading summary"), None);
        assert_eq!(f.tier, "BRAIN: Helium Med");
        assert!(f.brain_summary.contains("Helium chose"));
        assert_eq!(f.escalation.as_deref(), Some("low margin"));
    }

    #[test]
    fn paint_step_uses_closed_shadow_dom_and_fetches_rects() {
        let step = Step { verb: Verb::Click, target: Some(TargetSpec::Ref("e1".into())), value: None, expect: None, timeout_ms: None };
        let ctx = StepCtx { candidates: vec![cand("e1", "Save")], probs: vec![0.97], ..StepCtx::default() };
        let mut d = MockDriver { calls: Vec::new() };
        paint_step(&mut d, "7", &step, &ctx, "picked", Some("e1"), None, None, None, 0);
        assert_eq!(d.calls.len(), 2);
        assert_eq!(d.calls[0].1["ref"], "e1");
        let expr = d.calls[1].1["expression"].as_str().unwrap();
        assert!(expr.starts_with("(_el, arg)=>{"));
        assert!(expr.contains("attachShadow({mode:'closed'})"));
        assert!(expr.contains("data-domstep-overlay"));
        assert!(expr.contains("aria-hidden"));
        assert_eq!(d.calls[1].1["arg"]["top"][0]["rect"]["w"], 80.0);
    }
}
