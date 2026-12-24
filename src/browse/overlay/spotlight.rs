use super::super::act::Driver;
use super::control::HumanAction;
use super::{Rect, scrub_text};
use serde_json::{Value, json};

pub const SPOTLIGHT_JS: &str = r#"(_el, arg)=>{
  if(!arg||!arg.rect)return false;
  const id='__domstep_spotlight_root';
  let host=document.getElementById(id);
  if(host&&!host.__dsShadow){host.remove();host=null;}
  if(!host){
    host=document.createElement('div');
    host.id=id;
    host.setAttribute('aria-hidden','true');
    host.style.cssText='position:fixed;inset:0;width:0;height:0;overflow:visible;pointer-events:none;z-index:2147483646;';
    host.__dsShadow=host.attachShadow({mode:'closed'});
    const st=document.createElement('style');
    st.textContent=`
      .ds-ring{position:fixed;box-sizing:border-box;border-radius:10px;border:2.5px solid #34D399;pointer-events:none;transition:left .14s cubic-bezier(.22,1,.36,1),top .14s cubic-bezier(.22,1,.36,1),width .14s cubic-bezier(.22,1,.36,1),height .14s cubic-bezier(.22,1,.36,1),border-color .14s,box-shadow .14s;}
      @keyframes dsRipple{0%{opacity:.78;transform:translate(-50%,-50%) scale(.25)}100%{opacity:0;transform:translate(-50%,-50%) scale(2.4)}}
      .ds-ripple{position:fixed;width:28px;height:28px;border-radius:999px;pointer-events:none;border:2.5px solid #34D399;animation:dsRipple .52s cubic-bezier(.22,1,.36,1) forwards;}
    `;
    const ring=document.createElement('div');
    ring.className='ds-ring';
    host.__dsShadow.append(st,ring);
    host.__dsRing=ring;
    (document.documentElement||document.body).appendChild(host);
  }
  const color=String(arg.color||'#34D399');
  const r=arg.rect;
  const pad=3;
  const ring=host.__dsRing;
  ring.style.left=Math.max(0,r.x-pad)+'px';
  ring.style.top=Math.max(0,r.y-pad)+'px';
  ring.style.width=Math.max(4,r.w+pad*2)+'px';
  ring.style.height=Math.max(4,r.h+pad*2)+'px';
  ring.style.borderColor=color;
  ring.style.boxShadow=`0 0 0 2px ${color}2e, 0 0 18px ${color}44`;
  if(arg.pulse){
    const rip=document.createElement('div');
    rip.className='ds-ripple';
    rip.style.left=(r.x+r.w/2)+'px';
    rip.style.top=(r.y+r.h/2)+'px';
    rip.style.borderColor=color;
    rip.style.background=`${color}22`;
    host.__dsShadow.appendChild(rip);
    setTimeout(()=>{try{rip.remove();}catch(_e){}},560);
  }
  return true;
}"#;

pub const CLEAR_SPOTLIGHT_JS: &str = "(()=>{const h=document.getElementById('__domstep_spotlight_root');if(h)h.remove();return true;})()";

pub const SET_ACTING_JS: &str = "(_el, arg)=>{const on=!!arg;window.__domstepActing=on;if(!on)window.__domstepActEndTs=Date.now()+250;return true;}";

pub const WATCH_HUMAN_JS: &str = r#"(()=>{
  const c=window.__domstepCtrl||(window.__domstepCtrl={paused:false,autoPaused:false,stopped:false,lastHumanTs:0,humanActions:[]});
  if(!Array.isArray(c.humanActions))c.humanActions=[];
  if(window.__domstepHumanBound)return true;
  window.__domstepHumanBound=true;
  let lastFillEl=null,lastFillTs=0;
  const clean=(s)=>String(s||'').replace(/\s+/g,' ').trim().slice(0,64);
  const roleOf=(el)=>{
    if(!el||!el.tagName)return 'element';
    const r=(el.getAttribute&&el.getAttribute('role')||'').trim().toLowerCase();
    if(r)return r;
    const t=el.tagName.toLowerCase(),ty=(el.type||'').toLowerCase();
    if(t==='a'&&el.getAttribute('href')!==null)return 'link';
    if(t==='button'||(t==='input'&&['button','submit','reset'].includes(ty)))return 'button';
    if(t==='input'&&ty==='checkbox')return 'checkbox';
    if(t==='input'&&ty==='radio')return 'radio';
    if(t==='select')return 'combobox';
    if(t==='input'&&ty==='search')return 'searchbox';
    if(t==='input'||t==='textarea'||el.isContentEditable)return 'textbox';
    return t;
  };
  const sensitiveKind=(el)=>{
    if(!el||!el.getAttribute)return '';
    const ty=String(el.type||'').toLowerCase();
    const ac=String(el.getAttribute('autocomplete')||'').toLowerCase();
    const nm=String(el.getAttribute('name')||'').toLowerCase();
    const id=String(el.id||'').toLowerCase();
    const lb=clean((el.getAttribute('aria-label')||'')+' '+(el.labels&&el.labels[0]?el.labels[0].textContent:'')).toLowerCase();
    const all=[ac,nm,id,lb].join(' ');
    if(ty==='password'||ac.includes('password')||/\b(password|passwd|passcode)\b/.test(all))return 'password';
    if(ac.includes('cc-')||/\b(card number|credit card|cvv|cvc|csc|iban|routing)\b/.test(all))return 'card';
    if(ac.includes('one-time-code')||/\b(otp|totp|2fa|mfa|ssn|security code|verification code)\b/.test(all))return 'secret';
    return '';
  };
  const nameOf=(el)=>{
    if(!el||!el.getAttribute)return '';
    const al=clean(el.getAttribute('aria-label')); if(al)return al;
    if(el.labels&&el.labels[0]){const l=clean(el.labels[0].textContent);if(l)return l;}
    const ph=clean(el.getAttribute('placeholder')); if(ph)return ph;
    const role=roleOf(el);
    if(['link','button','tab','menuitem'].includes(role)){const tx=clean(el.innerText||el.textContent);if(tx)return tx;}
    return clean(el.getAttribute('title')||el.getAttribute('name'));
  };
  const ancOf=(el)=>{
    if(!el||!el.parentElement||!el.parentElement.closest)return '';
    const box=el.parentElement.closest('dialog,form,fieldset,section,nav,main,tr,[role="dialog"],[role="form"],[role="region"],[role="row"]');
    if(!box)return '';
    const hd=box.querySelector&&box.querySelector('legend,h1,h2,h3,h4');
    return clean(box.getAttribute('aria-label')||(hd?hd.textContent:''));
  };
  const skip=(e)=>!e||!e.isTrusted||window.__domstepActing||Date.now()<(window.__domstepActEndTs||0);
  const record=(verb,el)=>{
    if(!el)return;
    const now=Date.now();
    c.lastHumanTs=now;
    if(verb==='fill'&&el===lastFillEl&&(now-lastFillTs)<1500)return;
    if(verb==='fill'){lastFillEl=el;lastFillTs=now;}
    c.paused=true;c.autoPaused=true;
    const sk=sensitiveKind(el);
    const act=sk
      ? {verb:'fill',role:sk==='password'?'password':'textbox',name:sk==='password'?'Password':(sk==='card'?'Card field':'Protected field'),ancestor:'',ts_ms:now}
      : {verb,role:roleOf(el),name:nameOf(el),ancestor:ancOf(el),ts_ms:now};
    c.humanActions.push(act);
    if(c.humanActions.length>20)c.humanActions.splice(0,c.humanActions.length-20);
  };
  window.addEventListener('click',(e)=>{
    if(skip(e))return;
    const raw=e.target&&e.target.closest?e.target.closest('a,button,input,select,textarea,label,[role],[tabindex]'):e.target;
    if(!raw)return;
    const el=(raw.tagName&&raw.tagName.toLowerCase()==='label'&&raw.control)?raw.control:raw;
    if(['textbox','searchbox','combobox'].includes(roleOf(el)))return;
    record('click',el);
  },true);
  window.addEventListener('change',(e)=>{
    if(skip(e))return;
    const el=e.target; if(!el||!el.tagName)return;
    const t=el.tagName.toLowerCase(),ty=(el.type||'').toLowerCase();
    if(t==='select')record('select',el);
    else if(t==='input'&&['date','datetime-local','time','month','week','color','range','file'].includes(ty))record('fill',el);
  },true);
  window.addEventListener('input',(e)=>{
    if(skip(e))return;
    const el=e.target; if(!el||!el.tagName)return;
    const t=el.tagName.toLowerCase();
    if(t==='input'||t==='textarea'||el.isContentEditable)record('fill',el);
  },true);
  return true;
})()"#;

pub const POLL_HUMAN_JS: &str = "(()=>{const c=window.__domstepCtrl;if(!c)return {paused:false,auto_paused:false,human_actions:[],idle_ms:null};const acts=Array.isArray(c.humanActions)?c.humanActions.splice(0,c.humanActions.length):[];return {paused:!!c.paused,auto_paused:!!c.autoPaused,human_actions:acts,idle_ms:c.lastHumanTs?Math.max(0,Date.now()-c.lastHumanTs):null};})()";

pub const CLEAR_HUMAN_PAUSE_JS: &str = "(()=>{const c=window.__domstepCtrl;if(c){c.paused=false;c.autoPaused=false;}return true;})()";

pub fn accent_color(status: &str) -> &'static str {
    match status {
        "thinking" | "retrying" => "#FBBF24",
        "visual" => "#A78BFA",
        "confirm" | "failed" | "stopped" => "#F87171",
        "active" | "planning" => "#38BDF8",
        _ => "#34D399",
    }
}

pub fn paint_spotlight(d: &mut dyn Driver, tab: &str, rect: &Rect, status: &str, pulse: bool) {
    if tab.is_empty() {
        return;
    }
    let arg = json!({"rect": rect, "color": accent_color(status), "pulse": pulse});
    let _ = d.call("eval", json!({"tab": tab, "arg": arg, "expression": SPOTLIGHT_JS}), 1_500);
}

pub fn clear_spotlight(d: &mut dyn Driver, tab: &str) {
    if tab.is_empty() {
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "expression": CLEAR_SPOTLIGHT_JS}), 1_500);
}

pub fn ensure_human_watcher(d: &mut dyn Driver, tab: &str) {
    if tab.is_empty() {
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "expression": WATCH_HUMAN_JS}), 1_500);
}

pub fn set_acting_flag(d: &mut dyn Driver, tab: &str, acting: bool) {
    if tab.is_empty() {
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "arg": acting, "expression": SET_ACTING_JS}), 1_500);
}

pub fn clear_human_pause(d: &mut dyn Driver, tab: &str) {
    if tab.is_empty() {
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "expression": CLEAR_HUMAN_PAUSE_JS}), 1_500);
}

pub struct HumanPoll {
    pub auto_paused: bool,
    pub human_actions: Vec<HumanAction>,
    pub idle_ms: Option<u64>,
}

pub fn poll_human_input(d: &mut dyn Driver, tab: &str) -> Option<HumanPoll> {
    if tab.is_empty() {
        return None;
    }
    let out = d.call("eval", json!({"tab": tab, "expression": POLL_HUMAN_JS}), 1_500).ok()?;
    if out.is_error {
        return None;
    }
    let v = out.structured.as_ref()?.get("value")?;
    let auto_paused = v["auto_paused"].as_bool().unwrap_or(false);
    let idle_ms = v["idle_ms"].as_u64();
    let human_actions = v
        .get("human_actions")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|a| {
                    let verb = a["verb"].as_str()?.trim().to_ascii_lowercase();
                    if verb.is_empty() {
                        return None;
                    }
                    Some(HumanAction {
                        verb,
                        role: scrub_text(a["role"].as_str().unwrap_or_default(), None, 32),
                        name: scrub_text(a["name"].as_str().unwrap_or_default(), None, 80),
                        ancestor: scrub_text(a["ancestor"].as_str().unwrap_or_default(), None, 80),
                        ts_ms: a["ts_ms"].as_u64().unwrap_or(0),
                    })
                })
                .take(20)
                .collect()
        })
        .unwrap_or_default();
    Some(HumanPoll { auto_paused, human_actions, idle_ms })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_human_js_never_reads_values_and_masks_sensitive_fields() {
        assert!(!WATCH_HUMAN_JS.contains(".value"));
        for needle in ["isTrusted", "__domstepActEndTs", "sensitiveKind", "password", "cc-", "one-time-code", "Password", "Card field"] {
            assert!(WATCH_HUMAN_JS.contains(needle), "missing {needle}");
        }
        assert!(SPOTLIGHT_JS.contains("pointer-events:none"));
        assert!(SPOTLIGHT_JS.contains("attachShadow({mode:'closed'})"));
        assert_eq!(accent_color("thinking"), "#FBBF24");
        assert_eq!(accent_color("running"), "#34D399");
        assert_eq!(accent_color("failed"), "#F87171");
    }
}
