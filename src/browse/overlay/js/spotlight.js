(el, arg)=>{
  const id='__pertinax_spotlight_root';
  const CLEAR_MS=140;
  const GLIDE_MS=180;
  const EASE='cubic-bezier(.2,0,0,1)';
  const reduced=window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const stopLoop=(h)=>{
    if(!h)return;
    if(h.__dsRaf){cancelAnimationFrame(h.__dsRaf);h.__dsRaf=0;}
    if(h.__dsFadeTimer){clearTimeout(h.__dsFadeTimer);h.__dsFadeTimer=0;}
    if(h.__dsChildTimer){clearTimeout(h.__dsChildTimer);h.__dsChildTimer=0;}
  };
  const fadeAndHide=(h)=>{
    if(!h||!h.__dsRing)return false;
    stopLoop(h);
    h.__dsTarget=null;
    const ring=h.__dsRing;
    const done=()=>{
      try{if(h.hidePopover&&h.matches&&h.matches(':popover-open'))h.hidePopover();}catch(_e){}
      ring.style.opacity='0';
      ring.style.boxShadow='none';
    };
    if(reduced||!ring.animate){done();return true;}
    try{
      const a=ring.animate([{opacity:getComputedStyle(ring).opacity||'1'},{opacity:0}],{duration:CLEAR_MS,easing:EASE,fill:'forwards'});
      h.__dsFadeTimer=setTimeout(done,CLEAR_MS+20);
      a.onfinish=done;
    }catch(_e){done();}
    return true;
  };
  if(arg&&arg.clear){
    return fadeAndHide(document.getElementById(id));
  }
  if(arg&&arg.acting){window.__pertinaxActing=true;}
  const hasEl=el&&typeof el.getBoundingClientRect==='function';
  const rawRect=hasEl?el.getBoundingClientRect():(arg&&arg.rect?arg.rect:null);
  if(!rawRect||rawRect.width<=1||rawRect.height<=1)return false;
  let host=document.getElementById(id);
  if(host&&!host.__dsShadow){stopLoop(host);host.remove();host=null;}
  const cssText=`
    :host{position:fixed;inset:0;width:0;height:0;margin:0;padding:0;border:0;background:transparent;overflow:visible;pointer-events:none;z-index:2147483646;}
    .ds-ring{position:fixed;box-sizing:border-box;border:2.5px solid #22C55E;background:rgba(34,197,94,0.11);pointer-events:none;opacity:0;will-change:transform,width,height,opacity;}
    @keyframes dsRipple{0%{opacity:.88;transform:translate(-50%,-50%) scale(.3)}100%{opacity:0;transform:translate(-50%,-50%) scale(2.8)}}
    .ds-ripple{position:fixed;width:30px;height:30px;border-radius:999px;pointer-events:none;border:2.5px solid #22C55E;animation:dsRipple 540ms ${EASE} forwards;}
  `;
  if(!host){
    host=document.createElement('div');
    host.id=id;
    host.setAttribute('aria-hidden','true');
    host.setAttribute('popover','manual');
    host.style.cssText='position:fixed;inset:0;width:0;height:0;margin:0;padding:0;border:0;background:transparent;overflow:visible;pointer-events:none;z-index:2147483646;';
    host.__dsShadow=host.attachShadow({mode:'closed'});
    let styled=false;
    if('adoptedStyleSheets' in host.__dsShadow&&typeof CSSStyleSheet==='function'){
      try{
        const sheet=new CSSStyleSheet();
        sheet.replaceSync(cssText);
        host.__dsShadow.adoptedStyleSheets=[sheet];
        styled=true;
      }catch(_e){}
    }
    if(!styled){
      const st=document.createElement('style');
      st.textContent=cssText;
      host.__dsShadow.appendChild(st);
    }
    const ring=document.createElement('div');
    ring.className='ds-ring';
    host.__dsShadow.appendChild(ring);
    host.__dsRing=ring;
    (document.documentElement||document.body).appendChild(host);
  }
  stopLoop(host);
  try{if(host.showPopover&&(!host.matches||!host.matches(':popover-open')))host.showPopover();}catch(_e){}
  const ring=host.__dsRing;
  const color=String((arg&&arg.color)||'#22C55E');
  const dim=!!(arg&&arg.dim);
  const pad=4;
  let br=10;
  if(hasEl){
    try{
      const parsed=parseFloat(getComputedStyle(el).borderTopLeftRadius||'0');
      if(Number.isFinite(parsed)&&parsed>=0)br=Math.min(28,Math.round(parsed+4));
    }catch(_e){}
  }
  const boxOf=(r)=>({
    left:Math.max(0,r.left!==undefined?r.left:r.x)-pad,
    top:Math.max(0,r.top!==undefined?r.top:r.y)-pad,
    w:Math.max(8,r.width!==undefined?r.width:r.w)+pad*2,
    h:Math.max(8,r.height!==undefined?r.height:r.h)+pad*2,
  });
  const applyBox=(b)=>{
    ring.style.left=b.left+'px';
    ring.style.top=b.top+'px';
    ring.style.width=b.w+'px';
    ring.style.height=b.h+'px';
    ring.style.borderRadius=br+'px';
  };
  const prevBox=host.__dsBox||null;
  const nextBox=boxOf(rawRect);
  host.__dsBox=nextBox;
  host.__dsTarget=hasEl?el:null;
  ring.style.borderColor=color;
  ring.style.background=dim?'transparent':(color==='#22C55E'?'rgba(34,197,94,0.11)':`${color}1A`);
  const inner='inset 0 0 0 1px rgba(255,255,255,0.92)';
  const outer='0 0 0 1px rgba(0,0,0,0.55)';
  ring.style.boxShadow=dim?`${inner}, ${outer}, 0 0 0 100vmax rgba(0,0,0,0.38)`:`${inner}, ${outer}, 0 0 18px ${color}66`;
  applyBox(nextBox);
  ring.style.opacity='1';
  if(!reduced&&ring.animate){
    try{
      if(prevBox){
        ring.animate([
          {left:prevBox.left+'px',top:prevBox.top+'px',width:prevBox.w+'px',height:prevBox.h+'px',opacity:1},
          {left:nextBox.left+'px',top:nextBox.top+'px',width:nextBox.w+'px',height:nextBox.h+'px',opacity:1},
        ],{duration:GLIDE_MS,easing:EASE});
      }else{
        ring.animate([{opacity:0},{opacity:1}],{duration:140,easing:EASE});
      }
    }catch(_e){}
  }
  if(arg&&arg.pulse&&!reduced){
    const spawnPing=()=>{
      const rip=document.createElement('div');
      rip.className='ds-ripple';
      rip.style.left=(nextBox.left+nextBox.w/2)+'px';
      rip.style.top=(nextBox.top+nextBox.h/2)+'px';
      rip.style.borderColor=color;
      host.__dsShadow.appendChild(rip);
      setTimeout(()=>{try{rip.remove();}catch(_e){}},580);
    };
    spawnPing();
    setTimeout(()=>{if(host.isConnected)spawnPing();},130);
  }
  if(hasEl){
    const tick=()=>{
      if(!host.isConnected||!host.__dsTarget||!host.__dsTarget.isConnected){host.__dsRaf=0;return;}
      const rr=host.__dsTarget.getBoundingClientRect();
      if(rr.width>1&&rr.height>1){
        const b=boxOf(rr);
        const p=host.__dsBox;
        if(!p||Math.abs(b.left-p.left)>0.5||Math.abs(b.top-p.top)>0.5||Math.abs(b.w-p.w)>0.5||Math.abs(b.h-p.h)>0.5){
          host.__dsBox=b;
          applyBox(b);
        }
      }
      host.__dsRaf=requestAnimationFrame(tick);
    };
    host.__dsRaf=requestAnimationFrame(tick);
  }
  if(window!==window.top){
    host.__dsChildTimer=setTimeout(()=>fadeAndHide(host),2500);
  }
  return true;
}
