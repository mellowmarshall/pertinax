pub const RECT_PROBE: &str = "(e)=>{const r=e.getBoundingClientRect();const vw=window.innerWidth||0,vh=window.innerHeight||0;if(!r||r.width<=1||r.height<=1||r.bottom<=0||r.right<=0||r.top>=vh||r.left>=vw)return null;return {x:r.left,y:r.top,w:r.width,h:r.height};}";

pub const RENDER_JS: &str = r#"(_el, arg)=>{
  if(!arg)return false;
  const rootId='__domstep_overlay_root';
  const ctrl=window.__domstepCtrl||(window.__domstepCtrl={paused:false,stopped:false,steer:null,steerOpen:false,steerMode:'llm',prevPaused:false});
  let host=document.getElementById(rootId);
  if(host&&!host.__domstepShadow){host.remove();host=null;}
  if(!host){
    host=document.createElement('div');
    host.id=rootId;
    host.setAttribute('aria-hidden','true');
    host.setAttribute('role','presentation');
    host.setAttribute('data-domstep-overlay','1');
    host.style.cssText='position:fixed;inset:0;width:0;height:0;overflow:visible;pointer-events:none;z-index:2147483647;';
    host.__domstepShadow=host.attachShadow({mode:'closed'});
    host.__domstepLastActive=-1;
    (document.documentElement||document.body).appendChild(host);
  }
  const sr=host.__domstepShadow;
  if(!sr)return false;
  const mk=(tag,css,txt)=>{const n=document.createElement(tag);if(css)n.style.cssText=css;if(txt!==undefined&&txt!==null)n.textContent=String(txt);return n;};
  let ui=host.__domstepUI;
  if(!ui){
    const style=document.createElement('style');
    style.textContent=`
      @keyframes domstepBlink{0%,20%{opacity:0.18}50%,100%{opacity:1}}
      .ds-dot{display:inline-block;animation:domstepBlink 1.2s infinite ease-in-out;font-weight:800;}
      .ds-d2{animation-delay:.2s}.ds-d3{animation-delay:.4s}
      .ds-strip::-webkit-scrollbar{height:4px}.ds-strip::-webkit-scrollbar-thumb{background:rgba(148,163,184,.45);border-radius:999px}
      .ds-btn{appearance:none;border:1px solid rgba(255,255,255,.22);background:rgba(30,41,59,.88);color:#f8fafc;border-radius:7px;padding:5px 10px;font:600 12px/1.15 system-ui,-apple-system,sans-serif;cursor:pointer;white-space:nowrap;transition:background .12s,border-color .12s;}
      .ds-btn:hover{background:rgba(51,65,85,.96);border-color:rgba(255,255,255,.4);}
      .ds-btn-stop{background:rgba(153,27,27,.86);border-color:rgba(248,113,113,.55);color:#fee2e2;}
      .ds-btn-stop:hover{background:rgba(185,28,28,.96);}
      .ds-btn-pause{background:rgba(120,53,15,.72);border-color:rgba(251,191,36,.45);color:#fef3c7;}
      .ds-btn-pause.is-paused{background:rgba(21,128,61,.88);border-color:rgba(74,222,128,.6);color:#dcfce7;}
      .ds-pill{appearance:none;border:1px solid rgba(255,255,255,.2);background:rgba(30,41,59,.75);color:#cbd5e1;border-radius:999px;padding:3px 10px;font:600 11.5px/1.2 system-ui,-apple-system,sans-serif;cursor:pointer;}
      .ds-pill.active{background:rgba(250,204,21,.22);border-color:#facc15;color:#fef08a;}
    `;
    sr.appendChild(style);
    const hlLayer=mk('div','position:fixed;inset:0;pointer-events:none;');
    const wrap=mk('div','position:fixed;left:0;right:0;bottom:0;display:flex;flex-direction:column;align-items:stretch;pointer-events:none;font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;');
    const drawer=mk('div','display:none;align-self:flex-end;margin:0 16px 8px 16px;width:min(640px,calc(100vw - 32px));background:rgba(10,14,23,.95);backdrop-filter:blur(12px);border:1px solid rgba(250,204,21,.45);border-radius:10px;padding:10px 12px;box-shadow:0 12px 32px rgba(0,0,0,.55);pointer-events:auto;color:#f8fafc;');
    drawer.setAttribute('data-drawer','1');
    const modeRow=mk('div','display:flex;align-items:center;gap:6px;margin-bottom:8px;');
    const llmPill=mk('button','ds-pill','Steer LLM'); llmPill.className='ds-pill active'; llmPill.setAttribute('data-mode','llm');
    const stepPill=mk('button','ds-pill','Run step'); stepPill.className='ds-pill'; stepPill.setAttribute('data-mode','step');
    const hint=mk('span','margin-left:auto;font-size:11px;color:#94a3b8;','Paused while steering');
    modeRow.append(llmPill,stepPill,hint);
    const inputRow=mk('div','display:flex;align-items:center;gap:6px;');
    const input=document.createElement('input');
    input.type='text';
    input.setAttribute('data-steer-input','1');
    input.placeholder='Tell the LLM how to continue...';
    input.style.cssText='flex:1;min-width:0;padding:6px 10px;border-radius:7px;border:1px solid rgba(148,163,184,.4);background:rgba(15,23,42,.95);color:#f8fafc;font:500 13px/1.25 system-ui,-apple-system,sans-serif;outline:none;';
    const sendBtn=mk('button','','Send'); sendBtn.className='ds-btn'; sendBtn.setAttribute('data-btn','send');
    const cancelBtn=mk('button','','Cancel'); cancelBtn.className='ds-btn'; cancelBtn.setAttribute('data-btn','cancel');
    inputRow.append(input,sendBtn,cancelBtn);
    const errLine=mk('div','display:none;margin-top:6px;font-size:11.5px;color:#fca5a5;'); errLine.setAttribute('data-steer-err','1');
    drawer.append(modeRow,inputRow,errLine);

    const scrim=mk('div','background:linear-gradient(180deg,rgba(10,14,23,.86) 0%,rgba(8,12,20,.95) 100%);backdrop-filter:blur(12px);border-top:1px solid rgba(255,255,255,.14);box-shadow:0 -8px 28px rgba(0,0,0,.42);padding:8px 16px 10px;pointer-events:auto;color:#f8fafc;');
    scrim.setAttribute('data-scrim','1');
    const statusRow=mk('div','display:none;align-items:flex-start;gap:10px;margin-bottom:6px;padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,.1);');
    statusRow.setAttribute('data-status-row','1');
    const badge=mk('span','flex-shrink:0;display:inline-flex;align-items:center;gap:2px;padding:2px 8px;border-radius:999px;font:700 11.5px/1.25 system-ui,-apple-system,sans-serif;letter-spacing:.02em;');
    const llmOut=mk('div','flex:1;min-width:0;max-height:42px;overflow-y:auto;font:500 12.5px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;color:#e2e8f0;white-space:pre-wrap;word-break:break-word;');
    statusRow.append(badge,llmOut);

    const mainRow=mk('div','display:flex;align-items:center;gap:12px;min-height:28px;');
    const strip=mk('div','flex:1;min-width:0;overflow-x:auto;overflow-y:hidden;white-space:nowrap;scroll-behavior:smooth;display:flex;align-items:center;gap:8px;font:600 14px/1.35 system-ui,-apple-system,sans-serif;padding:2px 0;');
    strip.className='ds-strip';
    strip.setAttribute('data-strip','1');
    strip.addEventListener('wheel',(e)=>{if(Math.abs(e.deltaY)>Math.abs(e.deltaX)){e.preventDefault();strip.scrollLeft+=e.deltaY;}},{passive:false});

    const controls=mk('div','flex-shrink:0;display:flex;align-items:center;gap:6px;');
    const steerBtn=mk('button','','Steer'); steerBtn.className='ds-btn'; steerBtn.setAttribute('data-btn','steer');
    const pauseBtn=mk('button','','Pause'); pauseBtn.className='ds-btn ds-btn-pause'; pauseBtn.setAttribute('data-btn','pause');
    const stopBtn=mk('button','','Stop'); stopBtn.className='ds-btn ds-btn-stop'; stopBtn.setAttribute('data-btn','stop');
    controls.append(steerBtn,pauseBtn,stopBtn);
    mainRow.append(strip,controls);
    scrim.append(statusRow,mainRow);
    wrap.append(drawer,scrim);
    sr.append(hlLayer,wrap);

    const syncMode=()=>{
      const m=ctrl.steerMode||'llm';
      llmPill.className=m==='llm'?'ds-pill active':'ds-pill';
      stepPill.className=m==='step'?'ds-pill active':'ds-pill';
      input.placeholder=m==='llm'?'Tell the LLM how to continue...':'click "Details" · fill "Email" = a@b.com · press Enter';
      sendBtn.textContent=m==='llm'?'Send':'Run';
    };
    const syncButtons=()=>{
      pauseBtn.textContent=ctrl.paused?'Resume':'Pause';
      pauseBtn.className=ctrl.paused?'ds-btn ds-btn-pause is-paused':'ds-btn ds-btn-pause';
      drawer.style.display=ctrl.steerOpen?'block':'none';
      syncMode();
    };
    const closeDrawer=(restorePause)=>{
      ctrl.steerOpen=false;
      if(restorePause)ctrl.paused=!!ctrl.prevPaused;
      errLine.style.display='none';
      errLine.textContent='';
      syncButtons();
    };
    const submitSteer=()=>{
      const text=(input.value||'').trim();
      if(!text)return;
      ctrl.steer={mode:ctrl.steerMode||'llm',text};
      input.value='';
      if((ctrl.steerMode||'llm')==='llm'){ctrl.paused=false;ctrl.steerOpen=false;}
      errLine.style.display='none';
      errLine.textContent='';
      syncButtons();
    };
    llmPill.addEventListener('click',()=>{ctrl.steerMode='llm';syncMode();input.focus();});
    stepPill.addEventListener('click',()=>{ctrl.steerMode='step';syncMode();input.focus();});
    steerBtn.addEventListener('click',()=>{
      if(ctrl.steerOpen){closeDrawer(true);return;}
      ctrl.prevPaused=!!ctrl.paused;
      ctrl.paused=true;
      ctrl.steerOpen=true;
      syncButtons();
      input.focus();
    });
    cancelBtn.addEventListener('click',()=>closeDrawer(true));
    sendBtn.addEventListener('click',submitSteer);
    input.addEventListener('keydown',(e)=>{
      if(e.key==='Enter'){e.preventDefault();submitSteer();}
      else if(e.key==='Escape'){e.preventDefault();closeDrawer(true);}
      e.stopPropagation();
    });
    pauseBtn.addEventListener('click',()=>{
      ctrl.paused=!ctrl.paused;
      if(!ctrl.paused&&ctrl.steerOpen){ctrl.steerOpen=false;}
      syncButtons();
      if(host.__domstepApplyStatus)host.__domstepApplyStatus(ctrl.paused?'paused':'active',ctrl.paused?'Paused by user — click Resume or Steer':null);
    });
    stopBtn.addEventListener('click',()=>{
      ctrl.stopped=true;
      ctrl.paused=false;
      ctrl.steerOpen=false;
      syncButtons();
      if(host.__domstepApplyStatus)host.__domstepApplyStatus('stopped','Stopping after current check...');
    });
    ui={hlLayer,drawer,statusRow,badge,llmOut,strip,steerBtn,pauseBtn,stopBtn,errLine,syncButtons};
    host.__domstepUI=ui;
    host.__domstepApplyStatus=(status,text)=>{
      const s=status||'running';
      const show=(s==='thinking'||s==='paused'||s==='confirm'||s==='stopped'||s==='visual')||(text&&String(text).trim().length>0);
      ui.statusRow.style.display=show?'flex':'none';
      if(!show)return;
      while(ui.badge.firstChild)ui.badge.removeChild(ui.badge.firstChild);
      let bg='rgba(34,197,94,.2)',fg='#4ade80',bd='rgba(74,222,128,.5)',label=s.toUpperCase();
      if(s==='thinking'){
        bg='rgba(250,204,21,.22)';fg='#facc15';bd='rgba(250,204,21,.55)';label='thinking';
      }else if(s==='paused'){
        bg='rgba(251,191,36,.2)';fg='#fbbf24';bd='rgba(251,191,36,.5)';label='PAUSED';
      }else if(s==='confirm'){
        bg='rgba(248,113,113,.22)';fg='#f87171';bd='rgba(248,113,113,.55)';label='CONFIRM';
      }else if(s==='stopped'){
        bg='rgba(239,68,68,.24)';fg='#fca5a5';bd='rgba(239,68,68,.6)';label='STOPPED';
      }else if(s==='visual'){
        bg='rgba(192,132,252,.22)';fg='#d8b4fe';bd='rgba(192,132,252,.55)';label='VISUAL';
      }
      ui.badge.style.background=bg;
      ui.badge.style.color=fg;
      ui.badge.style.border='1px solid '+bd;
      ui.badge.appendChild(mk('span','',label));
      if(s==='thinking'){
        const d1=mk('span','','.');d1.className='ds-dot';
        const d2=mk('span','','.');d2.className='ds-dot ds-d2';
        const d3=mk('span','','.');d3.className='ds-dot ds-d3';
        ui.badge.append(d1,d2,d3);
      }
      ui.llmOut.textContent=text?String(text):'';
    };
  }

  host.__domstepLastArg=arg;
  while(ui.hlLayer.firstChild)ui.hlLayer.removeChild(ui.hlLayer.firstChild);
  const st=arg.status||'running';
  const col=st==='thinking'?'#facc15':(st==='confirm'||st==='stopped'?'#ef4444':(st==='paused'?'#fbbf24':(st==='visual'?'#c084fc':'#4ade80')));
  if(arg.target_rect&&arg.target_rect.w>1&&arg.target_rect.h>1){
    const r=arg.target_rect;
    ui.hlLayer.appendChild(mk('div',`position:fixed;left:${r.x}px;top:${r.y}px;width:${r.w}px;height:${r.h}px;border-radius:6px;box-sizing:border-box;border:2.5px solid ${col};box-shadow:0 0 0 2px ${col}44,0 0 18px 2px ${col}77;pointer-events:none;`));
    const cx=r.x+r.w/2,cy=r.y+r.h/2;
    ui.hlLayer.appendChild(mk('div',`position:fixed;left:${cx-5}px;top:${cy-5}px;width:10px;height:10px;border-radius:50%;border:2px solid #fff;background:${col};pointer-events:none;`));
  }

  const effectiveStatus=ctrl.stopped?'stopped':(ctrl.paused?'paused':st);
  host.__domstepApplyStatus(effectiveStatus,arg.llm_text);

  if(arg.steer_error){
    ui.errLine.textContent=String(arg.steer_error);
    ui.errLine.style.display='block';
    ctrl.steerOpen=true;
    ctrl.paused=true;
  }else if(!ctrl.steerOpen){
    ui.errLine.style.display='none';
  }
  ui.syncButtons();

  while(ui.strip.firstChild)ui.strip.removeChild(ui.strip.firstChild);
  const steps=Array.isArray(arg.steps)?arg.steps:[];
  let activeEl=null;
  steps.forEach((item,i)=>{
    if(i>0){ui.strip.appendChild(mk('span','color:rgba(148,163,184,.5);font-size:15px;user-select:none;','›'));}
    const is=item.state||'pending';
    let color='rgba(226,232,240,.58)',weight='500',border='2px solid transparent',prefix='';
    if(is==='done'){color='#4ade80';weight='600';prefix='✓ ';}
    else if(is==='active'){color='#ffffff';weight='700';border='2px solid #4ade80';}
    else if(is==='thinking'){color='#facc15';weight='700';border='2px solid #facc15';}
    else if(is==='paused'){color='#fbbf24';weight='700';border='2px solid #fbbf24';}
    else if(is==='confirm'){color='#f87171';weight='700';border='2px solid #f87171';}
    else if(is==='stopped'){color='#ef4444';weight='700';border='2px solid #ef4444';}
    const span=mk('span',`display:inline-flex;align-items:center;gap:4px;color:${color};font-weight:${weight};border-bottom:${border};padding:1px 3px;border-radius:3px;text-shadow:0 1px 4px rgba(0,0,0,.65);`,prefix+(item.label||''));
    if(is==='thinking'){
      const pill=mk('span','display:inline-flex;align-items:center;gap:1px;font-size:11px;padding:0 5px;border-radius:999px;background:rgba(250,204,21,.2);color:#fef08a;','thinking');
      const d1=mk('span','','.');d1.className='ds-dot';
      const d2=mk('span','','.');d2.className='ds-dot ds-d2';
      const d3=mk('span','','.');d3.className='ds-dot ds-d3';
      pill.append(d1,d2,d3);
      span.appendChild(pill);
    }
    if(i===arg.active_index){activeEl=span;}
    ui.strip.appendChild(span);
  });
  if(activeEl&&host.__domstepLastActive!==arg.active_index){
    host.__domstepLastActive=arg.active_index;
    try{activeEl.scrollIntoView({inline:'center',block:'nearest',behavior:'smooth'});}catch(_e){}
  }
  return true;
}"#;

pub const STATUS_JS: &str = r#"(_el, arg)=>{
  if(!arg)return false;
  const host=document.getElementById('__domstep_overlay_root');
  if(!host||!host.__domstepApplyStatus||!host.__domstepUI)return false;
  const prev=host.__domstepLastArg||{steps:[],active_index:0,status:'running',llm_text:null};
  const next=Object.assign({},prev);
  if(arg.status)next.status=arg.status;
  if(arg.llm_text!==undefined&&arg.llm_text!==null)next.llm_text=arg.llm_text;
  if(arg.active_step&&Array.isArray(next.steps)){
    const idx=Math.max(0,Math.min(next.steps.length-1,Number(next.active_index||0)));
    if(next.steps[idx]){next.steps=next.steps.slice();next.steps[idx]=Object.assign({},next.steps[idx],{label:arg.active_step,state:arg.status==='thinking'?'thinking':(arg.status==='paused'?'paused':(arg.status==='done'?'done':'active'))});}
  }else if(arg.status&&Array.isArray(next.steps)){
    const idx=Math.max(0,Math.min(next.steps.length-1,Number(next.active_index||0)));
    if(next.steps[idx]){next.steps=next.steps.slice();next.steps[idx]=Object.assign({},next.steps[idx],{state:arg.status==='thinking'?'thinking':(arg.status==='paused'?'paused':(arg.status==='done'?'done':(arg.status==='stopped'?'stopped':(arg.status==='confirm'?'confirm':'active'))))});}
  }
  host.__domstepLastArg=next;
  host.__domstepApplyStatus(next.status,next.llm_text);
  const ui=host.__domstepUI;
  if(ui.strip&&next.steps&&next.steps.length){
    const mk=(t,c,x)=>{const n=document.createElement(t);if(c)n.style.cssText=c;if(x!==undefined)n.textContent=String(x);return n;};
    while(ui.strip.firstChild)ui.strip.removeChild(ui.strip.firstChild);
    next.steps.forEach((item,i)=>{
      if(i>0)ui.strip.appendChild(mk('span','color:rgba(148,163,184,.5);font-size:15px;','›'));
      const is=item.state||'pending';
      let color='rgba(226,232,240,.58)',weight='500',border='2px solid transparent',prefix='';
      if(is==='done'){color='#4ade80';weight='600';prefix='✓ ';}
      else if(is==='active'){color='#ffffff';weight='700';border='2px solid #4ade80';}
      else if(is==='thinking'){color='#facc15';weight='700';border='2px solid #facc15';}
      else if(is==='paused'){color='#fbbf24';weight='700';border='2px solid #fbbf24';}
      else if(is==='confirm'){color='#f87171';weight='700';border='2px solid #f87171';}
      else if(is==='stopped'){color='#ef4444';weight='700';border='2px solid #ef4444';}
      const sp=mk('span',`display:inline-flex;align-items:center;gap:4px;color:${color};font-weight:${weight};border-bottom:${border};padding:1px 3px;border-radius:3px;text-shadow:0 1px 4px rgba(0,0,0,.65);`,prefix+(item.label||''));
      if(is==='thinking'){
        const pill=mk('span','display:inline-flex;align-items:center;gap:1px;font-size:11px;padding:0 5px;border-radius:999px;background:rgba(250,204,21,.2);color:#fef08a;','thinking');
        const d1=mk('span','','.');d1.className='ds-dot';
        const d2=mk('span','','.');d2.className='ds-dot ds-d2';
        const d3=mk('span','','.');d3.className='ds-dot ds-d3';
        pill.append(d1,d2,d3);sp.appendChild(pill);
      }
      ui.strip.appendChild(sp);
    });
  }
  return true;
}"#;

pub const POLL_JS: &str = r#"(()=>{
  const c=window.__domstepCtrl;
  if(!c)return {paused:false,stopped:false,steer:null};
  const s=c.steer||null;
  if(s)c.steer=null;
  return {paused:!!c.paused,stopped:!!c.stopped,steer:s};
})()"#;

pub const TRAIL_READ_JS: &str = r#"(()=>{
  try{const raw=sessionStorage.getItem('__domstep_trail_v1');if(!raw)return [];const arr=JSON.parse(raw);return Array.isArray(arr)?arr.slice(-30):[];}catch(_e){return [];}
})()"#;

pub const TRAIL_WRITE_JS: &str = r#"(_el, arg)=>{
  try{if(Array.isArray(arg))sessionStorage.setItem('__domstep_trail_v1',JSON.stringify(arg.slice(-30)));return true;}catch(_e){return false;}
}"#;

pub const TRAIL_CLEAR_JS: &str = r#"(()=>{
  try{sessionStorage.removeItem('__domstep_trail_v1');window.__domstepCtrl={paused:false,stopped:false,steer:null,steerOpen:false,steerMode:'llm',prevPaused:false};return true;}catch(_e){return false;}
})()"#;

pub const CLEAR_JS: &str = "(()=>{const h=document.getElementById('__domstep_overlay_root');if(h)h.remove();return true;})()";
