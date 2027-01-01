use super::disambig::ChoiceItem;
use crate::browse::act::Driver;
use serde_json::json;

#[derive(Debug, Clone, Default)]
pub(super) struct HintMeta {
    pub(super) visible: bool,
    pub(super) pos_hint: Option<String>,
    pub(super) region: Option<String>,
    pub(super) y: Option<i64>,
}

const CLEAR_HINTS_JS: &str = r#"(()=>{
  const h=document.getElementById('__pertinax_voice_hints');
  if(!h)return true;
  if(h.__vhRaf){cancelAnimationFrame(h.__vhRaf);h.__vhRaf=0;}
  h.__vhItems=[];
  try{if(h.hidePopover&&h.matches&&h.matches(':popover-open'))h.hidePopover();}catch(_e){}
  h.remove();
  return true;
})()"#;

const ADD_HINT_JS: &str = r#"(el, arg)=>{
  if(!el||typeof el.getBoundingClientRect!=='function')return {ok:false};
  const rect=el.getBoundingClientRect();
  const hasBox=!!rect&&rect.width>=2&&rect.height>=2;
  const tag=(n)=>n&&n.tagName?n.tagName.toLowerCase():'';
  const findRegion=(node)=>{
    if(!node||!node.closest)return '';
    const m=node.closest('nav,[role="navigation"],header,[role="banner"],footer,[role="contentinfo"],aside,[role="complementary"],dialog,[role="dialog"],main,[role="main"]');
    if(!m)return '';
    const r=(m.getAttribute('role')||'').toLowerCase();
    const t=tag(m);
    if(t==='nav'||r==='navigation')return 'nav';
    if(t==='header'||r==='banner')return 'header';
    if(t==='footer'||r==='contentinfo')return 'footer';
    if(t==='aside'||r==='complementary')return 'sidebar';
    if(t==='dialog'||r==='dialog')return 'dialog';
    if(t==='main'||r==='main')return 'main';
    return '';
  };
  const region=findRegion(el);
  if(!hasBox)return {ok:false,visible:false,pos:'hidden',region,y:null};
  const id='__pertinax_voice_hints';
  let host=document.getElementById(id);
  const css=`
    :host{position:fixed;inset:0;width:0;height:0;margin:0;padding:0;border:0;background:transparent;overflow:visible;pointer-events:none;z-index:2147483647;}
    .vh-box{position:fixed;box-sizing:border-box;border:2.5px solid #F59E0B;border-radius:6px;background:rgba(245,158,11,0.16);box-shadow:inset 0 0 0 1px rgba(255,255,255,0.85),0 0 0 1px rgba(0,0,0,0.65),0 2px 12px rgba(245,158,11,0.4);pointer-events:none;}
    .vh-badge{position:fixed;min-width:22px;height:22px;padding:0 7px;border-radius:999px;background:#F59E0B;color:#111827;font:800 13px/22px system-ui,-apple-system,sans-serif;text-align:center;box-shadow:0 0 0 2px #111827,0 2px 8px rgba(0,0,0,0.6);pointer-events:none;white-space:nowrap;}
    .vh-badge.off{background:#111827;color:#FBBF24;box-shadow:0 0 0 2px #F59E0B,0 2px 8px rgba(0,0,0,0.65);}
  `;
  if(!host||!host.__vhShadow){
    if(host)host.remove();
    host=document.createElement('div');
    host.id=id;
    host.setAttribute('aria-hidden','true');
    host.setAttribute('popover','manual');
    host.style.cssText='position:fixed;inset:0;width:0;height:0;margin:0;padding:0;border:0;background:transparent;overflow:visible;pointer-events:none;z-index:2147483647;';
    const sr=host.attachShadow({mode:'closed'});
    host.__vhShadow=sr;
    if(typeof CSSStyleSheet!=='undefined'&&sr.adoptedStyleSheets){
      try{const sh=new CSSStyleSheet();sh.replaceSync(css);sr.adoptedStyleSheets=[sh];}catch(_e){
        const st=document.createElement('style');st.textContent=css;sr.appendChild(st);
      }
    }else{
      const st=document.createElement('style');st.textContent=css;sr.appendChild(st);
    }
    host.__vhItems=[];
    (document.documentElement||document.body).appendChild(host);
  }
  try{if(host.showPopover&&(!host.matches||!host.matches(':popover-open')))host.showPopover();}catch(_e){}
  const idx=Number((arg&&arg.index)||1);
  const box=document.createElement('div');
  box.className='vh-box';
  const badge=document.createElement('div');
  badge.className='vh-badge';
  host.__vhShadow.appendChild(box);
  host.__vhShadow.appendChild(badge);
  const item={el,idx,box,badge,prevKey:''};
  host.__vhItems.push(item);

  const place=(it)=>{
    if(!it.el.isConnected){
      if(it.prevKey!=='none'){it.prevKey='none';it.box.style.display='none';it.badge.style.display='none';}
      return;
    }
    const r=it.el.getBoundingClientRect();
    const vw=window.innerWidth||1,vh=window.innerHeight||1;
    if(r.width<2||r.height<2){
      if(it.prevKey!=='none'){it.prevKey='none';it.box.style.display='none';it.badge.style.display='none';}
      return;
    }
    const rl=Math.round(r.left),rt=Math.round(r.top),rw=Math.round(r.width),rh=Math.round(r.height);
    const vis=r.bottom>0&&r.right>0&&r.top<vh&&r.left<vw;
    const key=(vis?'v':'o')+':'+rl+','+rt+','+rw+','+rh+':'+vw+','+vh;
    if(it.prevKey===key)return;
    it.prevKey=key;
    if(vis){
      it.box.style.display='block';
      it.badge.style.display='block';
      it.badge.className='vh-badge';
      it.badge.textContent=String(it.idx);
      const pad=3;
      it.box.style.left=Math.max(0,r.left-pad)+'px';
      it.box.style.top=Math.max(0,r.top-pad)+'px';
      it.box.style.width=(r.width+pad*2)+'px';
      it.box.style.height=(r.height+pad*2)+'px';
      const bx=Math.min(Math.max(4,r.left-8),Math.max(4,vw-34));
      const by=Math.min(Math.max(4,r.top-12),Math.max(4,vh-28));
      it.badge.style.left=bx+'px';
      it.badge.style.top=by+'px';
      return;
    }
    it.box.style.display='none';
    it.badge.style.display='block';
    it.badge.className='vh-badge off';
    const above=r.bottom<=0;
    const below=r.top>=vh;
    it.badge.textContent=above?('\u2191 '+it.idx):(below?('\u2193 '+it.idx):String(it.idx));
    const bx=Math.min(Math.max(8,r.left+(it.idx-1)*44),Math.max(8,vw-56));
    const by=above?6:(below?Math.max(6,vh-28):Math.min(Math.max(6,r.top),Math.max(6,vh-28)));
    it.badge.style.left=bx+'px';
    it.badge.style.top=by+'px';
  };
  place(item);

  if(!host.__vhRaf){
    const tick=()=>{
      if(!host.isConnected||!host.__vhItems||!host.__vhItems.length){host.__vhRaf=0;return;}
      for(const it of host.__vhItems)place(it);
      host.__vhRaf=requestAnimationFrame(tick);
    };
    host.__vhRaf=requestAnimationFrame(tick);
  }
  const vw=window.innerWidth||1,vh=window.innerHeight||1;
  const visible=rect.bottom>0&&rect.right>0&&rect.top<vh&&rect.left<vw;
  const pos=visible?'':(rect.bottom<=0?'above':(rect.top>=vh?'below':'offscreen'));
  return {ok:true,visible,pos,region,y:Math.round(rect.top)};
}"#;

pub(super) fn clear_choice_hints(driver: &mut dyn Driver, tab: &str) {
    if tab.is_empty() {
        return;
    }
    let _ = driver.call(
        "eval",
        json!({"tab": tab, "expression": CLEAR_HINTS_JS, "timeout": 350}),
        1_500,
    );
}

pub(super) fn paint_choice_hints(driver: &mut dyn Driver, tab: &str, choices: &[ChoiceItem]) -> Vec<HintMeta> {
    let mut metas = vec![HintMeta::default(); choices.len()];
    if tab.is_empty() || choices.is_empty() {
        return metas;
    }
    clear_choice_hints(driver, tab);
    for (idx, choice) in choices.iter().enumerate() {
        let out = driver.call(
            "eval",
            json!({
                "tab": tab,
                "ref": choice.id,
                "arg": {"index": idx + 1, "label": choice.label},
                "expression": ADD_HINT_JS,
                "timeout": 400
            }),
            1_500,
        );
        if let Ok(res) = out
            && !res.is_error
            && let Some(val) = res.structured.as_ref().and_then(|v| v.get("value"))
        {
            metas[idx] = HintMeta {
                visible: val.get("visible").and_then(|v| v.as_bool()).unwrap_or(false),
                pos_hint: val
                    .get("pos")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(String::from),
                region: val
                    .get("region")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(String::from),
                y: val.get("y").and_then(|v| v.as_i64()),
            };
        }
    }
    metas
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_script_is_self_invoking_and_hints_use_csp_safe_shadow_dom() {
        assert!(CLEAR_HINTS_JS.trim_start().starts_with("(()=>{"));
        assert!(CLEAR_HINTS_JS.trim_end().ends_with("})()"));
        assert!(ADD_HINT_JS.contains("adoptedStyleSheets"));
        assert!(ADD_HINT_JS.contains("popover"));
        assert!(ADD_HINT_JS.contains("vh-badge off"));
        assert!(ADD_HINT_JS.contains("prevKey"));
    }
}
