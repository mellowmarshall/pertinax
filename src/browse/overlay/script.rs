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
  const NS='http://www.w3.org/2000/svg';
  const mk=(tag,css,txt)=>{const n=document.createElement(tag);if(css)n.style.cssText=css;if(txt!==undefined&&txt!==null)n.textContent=String(txt);return n;};
  const svgIcon=(vb,w,h,nodes)=>{
    const s=document.createElementNS(NS,'svg');
    s.setAttribute('viewBox',vb);s.setAttribute('width',String(w));s.setAttribute('height',String(h));
    s.setAttribute('fill','none');s.style.cssText='display:block;flex-shrink:0;';
    nodes.forEach(([t,attrs])=>{const p=document.createElementNS(NS,t);Object.entries(attrs).forEach(([k,v])=>p.setAttribute(k,String(v)));s.appendChild(p);});
    return s;
  };
  const icCheck=()=>svgIcon('0 0 12 12',12,12,[['path',{d:'M2.5 6.2L5 8.7L9.5 3.5',stroke:'currentColor','stroke-width':1.8,'stroke-linecap':'round','stroke-linejoin':'round'}]]);
  const icSteer=()=>svgIcon('0 0 16 16',13,13,[['path',{d:'M2.5 5h11M2.5 11h11',stroke:'currentColor','stroke-width':1.4,'stroke-linecap':'round'}],['circle',{cx:6,cy:5,r:1.7,fill:'rgba(16,17,20,0.9)',stroke:'currentColor','stroke-width':1.4}],['circle',{cx:10.5,cy:11,r:1.7,fill:'rgba(16,17,20,0.9)',stroke:'currentColor','stroke-width':1.4}]]);
  const icPause=()=>svgIcon('0 0 12 12',11,11,[['rect',{x:2.3,y:2,width:2.6,height:8,rx:0.8,fill:'currentColor'}],['rect',{x:7.1,y:2,width:2.6,height:8,rx:0.8,fill:'currentColor'}]]);
  const icPlay=()=>svgIcon('0 0 12 12',11,11,[['path',{d:'M3.2 2.1L9.6 6L3.2 9.9Z',fill:'currentColor'}]]);
  const icStop=()=>svgIcon('0 0 12 12',10,10,[['rect',{x:2.1,y:2.1,width:7.8,height:7.8,rx:1.6,fill:'currentColor'}]]);
  let ui=host.__domstepUI;
  if(!ui){
    const style=document.createElement('style');
    style.textContent=`
      @keyframes domstepBlink{0%,20%{opacity:0.2}50%,100%{opacity:1}}
      @keyframes domstepPulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:0.45;transform:scale(0.86)}}
      .ds-dot{display:inline-block;animation:domstepBlink 1.3s infinite ease-in-out;}
      .ds-d2{animation-delay:.22s}.ds-d3{animation-delay:.44s}
      .ds-pulse{animation:domstepPulse 1.6s infinite ease-in-out;}
      .ds-strip{scrollbar-width:none;-ms-overflow-style:none;}
      .ds-strip::-webkit-scrollbar{display:none;}
      .ds-btn{appearance:none;height:30px;display:inline-flex;align-items:center;gap:6px;border:1px solid transparent;background:transparent;color:rgba(244,244,245,.74);border-radius:8px;padding:0 10px;font:500 12.5px/1 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;letter-spacing:-0.005em;cursor:pointer;white-space:nowrap;transition:background .14s ease,border-color .14s ease,color .14s ease;}
      .ds-btn:hover{background:rgba(255,255,255,.08);color:#FAFAFA;}
      .ds-btn-steer.is-open{background:rgba(255,255,255,.12);border-color:rgba(255,255,255,.12);color:#FAFAFA;}
      .ds-btn-pause{background:rgba(255,255,255,.06);border-color:rgba(255,255,255,.08);color:#F4F4F5;}
      .ds-btn-pause:hover{background:rgba(255,255,255,.11);border-color:rgba(255,255,255,.14);}
      .ds-btn-pause.is-paused{background:rgba(110,231,183,.14);border-color:rgba(110,231,183,.28);color:#6EE7B7;}
      .ds-btn-pause.is-paused:hover{background:rgba(110,231,183,.2);}
      .ds-btn-stop{color:rgba(244,244,245,.66);}
      .ds-btn-stop:hover{background:rgba(242,139,130,.14);border-color:rgba(242,139,130,.24);color:#F28B82;}
      .ds-seg{display:inline-flex;align-items:center;padding:2px;border-radius:8px;background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.07);gap:2px;}
      .ds-pill{appearance:none;border:0;background:transparent;color:rgba(244,244,245,.6);border-radius:6px;padding:4px 10px;font:500 11.5px/1.1 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;cursor:pointer;transition:background .12s,color .12s;}
      .ds-pill:hover{color:#F4F4F5;}
      .ds-pill.active{background:rgba(255,255,255,.13);color:#FAFAFA;}
      .ds-input{flex:1;min-width:0;height:34px;padding:0 11px;border-radius:8px;border:1px solid rgba(255,255,255,.1);background:rgba(255,255,255,.05);color:#FAFAFA;font:450 13px/1.2 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;outline:none;transition:border-color .14s,background .14s;}
      .ds-input::placeholder{color:rgba(244,244,245,.36);}
      .ds-input:focus{border-color:rgba(255,255,255,.28);background:rgba(255,255,255,.07);}
      .ds-send{appearance:none;height:34px;padding:0 14px;border-radius:8px;border:0;background:#F4F4F5;color:#101114;font:600 12.5px/1 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;cursor:pointer;transition:background .12s;}
      .ds-send:hover{background:#FFFFFF;}
      .ds-cancel{appearance:none;height:34px;padding:0 10px;border-radius:8px;border:0;background:transparent;color:rgba(244,244,245,.58);font:500 12.5px/1 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;cursor:pointer;transition:color .12s,background .12s;}
      .ds-cancel:hover{background:rgba(255,255,255,.07);color:#F4F4F5;}
    `;
    sr.appendChild(style);
    const hlLayer=mk('div','position:fixed;inset:0;pointer-events:none;');
    const vignette=mk('div','position:fixed;left:0;right:0;bottom:0;height:88px;background:linear-gradient(180deg,rgba(0,0,0,0) 0%,rgba(0,0,0,.22) 100%);pointer-events:none;');
    const wrap=mk('div','position:fixed;left:0;right:0;bottom:0;padding:0 16px 16px;display:flex;flex-direction:column;align-items:center;pointer-events:none;font-family:-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;-webkit-font-smoothing:antialiased;');
    const col=mk('div','width:min(1020px,100%);display:flex;flex-direction:column;align-items:stretch;gap:8px;pointer-events:none;');

    const drawer=mk('div','display:none;align-self:flex-end;width:min(520px,100%);box-sizing:border-box;background:rgba(16,17,20,.94);backdrop-filter:blur(22px) saturate(160%);-webkit-backdrop-filter:blur(22px) saturate(160%);border:1px solid rgba(255,255,255,.12);border-radius:12px;padding:10px 12px;box-shadow:0 18px 44px rgba(0,0,0,.44),inset 0 1px 0 rgba(255,255,255,.07);pointer-events:auto;color:#F4F4F5;');
    drawer.setAttribute('data-drawer','1');
    const modeRow=mk('div','display:flex;align-items:center;gap:8px;margin-bottom:9px;');
    const seg=mk('div',''); seg.className='ds-seg';
    const llmPill=mk('button','','Steer LLM'); llmPill.className='ds-pill active'; llmPill.setAttribute('data-mode','llm');
    const stepPill=mk('button','','Run step'); stepPill.className='ds-pill'; stepPill.setAttribute('data-mode','step');
    seg.append(llmPill,stepPill);
    const hint=mk('span','margin-left:auto;font-size:11px;color:rgba(244,244,245,.38);letter-spacing:0.01em;','Esc to cancel');
    modeRow.append(seg,hint);
    const inputRow=mk('div','display:flex;align-items:center;gap:6px;');
    const input=document.createElement('input');
    input.type='text';
    input.className='ds-input';
    input.setAttribute('data-steer-input','1');
    input.placeholder='Tell the model how to continue...';
    const sendBtn=mk('button','','Send'); sendBtn.className='ds-send'; sendBtn.setAttribute('data-btn','send');
    const cancelBtn=mk('button','','Cancel'); cancelBtn.className='ds-cancel'; cancelBtn.setAttribute('data-btn','cancel');
    inputRow.append(input,sendBtn,cancelBtn);
    const errLine=mk('div','display:none;margin-top:7px;font-size:11.5px;color:#F28B82;'); errLine.setAttribute('data-steer-err','1');
    drawer.append(modeRow,inputRow,errLine);

    const scrim=mk('div','box-sizing:border-box;background:rgba(16,17,20,.88);backdrop-filter:blur(22px) saturate(160%);-webkit-backdrop-filter:blur(22px) saturate(160%);border:1px solid rgba(255,255,255,.11);border-radius:14px;box-shadow:0 18px 44px rgba(0,0,0,.38),inset 0 1px 0 rgba(255,255,255,.08);padding:10px 12px 10px 18px;pointer-events:auto;color:#F4F4F5;');
    scrim.setAttribute('data-scrim','1');
    const statusRow=mk('div','display:none;align-items:baseline;gap:10px;margin-bottom:8px;padding-bottom:8px;border-bottom:1px solid rgba(255,255,255,.07);');
    statusRow.setAttribute('data-status-row','1');
    const badge=mk('span','flex-shrink:0;display:inline-flex;align-items:center;gap:6px;font:560 12px/1.2 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;letter-spacing:-0.005em;');
    const llmOut=mk('div','flex:1;min-width:0;max-height:40px;overflow-y:auto;font:450 12.5px/1.38 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;color:rgba(244,244,245,.78);white-space:pre-wrap;word-break:break-word;');
    statusRow.append(badge,llmOut);

    const mainRow=mk('div','display:flex;align-items:center;gap:10px;min-height:30px;');
    const strip=mk('div','flex:1;min-width:0;overflow-x:auto;overflow-y:hidden;white-space:nowrap;scroll-behavior:smooth;display:flex;align-items:center;gap:9px;font:450 13.5px/1.35 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;letter-spacing:-0.01em;padding:2px 12px 2px 2px;-webkit-mask-image:linear-gradient(90deg,transparent 0,#000 10px,#000 calc(100% - 18px),transparent 100%);mask-image:linear-gradient(90deg,transparent 0,#000 10px,#000 calc(100% - 18px),transparent 100%);');
    strip.className='ds-strip';
    strip.setAttribute('data-strip','1');
    strip.addEventListener('wheel',(e)=>{if(Math.abs(e.deltaY)>Math.abs(e.deltaX)){e.preventDefault();strip.scrollLeft+=e.deltaY;}},{passive:false});

    const divider=mk('div','width:1px;height:20px;background:rgba(255,255,255,.09);flex-shrink:0;margin:0 2px;');
    const controls=mk('div','flex-shrink:0;display:flex;align-items:center;gap:4px;');
    const steerBtn=mk('button',''); steerBtn.className='ds-btn ds-btn-steer'; steerBtn.setAttribute('data-btn','steer');
    steerBtn.append(icSteer(),mk('span','','Steer'));
    const pauseBtn=mk('button',''); pauseBtn.className='ds-btn ds-btn-pause'; pauseBtn.setAttribute('data-btn','pause');
    const pauseIcon=mk('span','display:inline-flex;align-items:center;');
    const pauseLabel=mk('span','','Pause');
    pauseIcon.appendChild(icPause());
    pauseBtn.append(pauseIcon,pauseLabel);
    const stopBtn=mk('button',''); stopBtn.className='ds-btn ds-btn-stop'; stopBtn.setAttribute('data-btn','stop');
    stopBtn.append(icStop(),mk('span','','Stop'));
    controls.append(steerBtn,pauseBtn,stopBtn);
    mainRow.append(strip,divider,controls);
    scrim.append(statusRow,mainRow);
    col.append(drawer,scrim);
    wrap.appendChild(col);
    sr.append(hlLayer,vignette,wrap);

    const syncMode=()=>{
      const m=ctrl.steerMode||'llm';
      llmPill.className=m==='llm'?'ds-pill active':'ds-pill';
      stepPill.className=m==='step'?'ds-pill active':'ds-pill';
      input.placeholder=m==='llm'?'Tell the model how to continue...':'click "Details" · fill Email = a@b.com · press Enter';
      sendBtn.textContent=m==='llm'?'Send':'Run';
    };
    const syncButtons=()=>{
      while(pauseIcon.firstChild)pauseIcon.removeChild(pauseIcon.firstChild);
      pauseIcon.appendChild(ctrl.paused?icPlay():icPause());
      pauseLabel.textContent=ctrl.paused?'Resume':'Pause';
      pauseBtn.className=ctrl.paused?'ds-btn ds-btn-pause is-paused':'ds-btn ds-btn-pause';
      steerBtn.className=ctrl.steerOpen?'ds-btn ds-btn-steer is-open':'ds-btn ds-btn-steer';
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
      if(host.__domstepApplyStatus)host.__domstepApplyStatus(ctrl.paused?'paused':'active',ctrl.paused?'Paused — click Resume or Steer':null);
    });
    stopBtn.addEventListener('click',()=>{
      ctrl.stopped=true;
      ctrl.paused=false;
      ctrl.steerOpen=false;
      syncButtons();
      if(host.__domstepApplyStatus)host.__domstepApplyStatus('stopped','Stopping after current check…');
    });
    ui={hlLayer,drawer,statusRow,badge,llmOut,strip,steerBtn,pauseBtn,stopBtn,errLine,syncButtons};
    host.__domstepUI=ui;
    host.__domstepApplyStatus=(status,text)=>{
      const s=status||'running';
      const show=(s==='thinking'||s==='paused'||s==='confirm'||s==='stopped'||s==='visual')||(text&&String(text).trim().length>0);
      ui.statusRow.style.display=show?'flex':'none';
      if(!show)return;
      while(ui.badge.firstChild)ui.badge.removeChild(ui.badge.firstChild);
      let fg='#6EE7B7',label='Active',pulse=false,ell=false;
      if(s==='thinking'){fg='#F2C94C';label='Thinking';pulse=true;ell=true;}
      else if(s==='paused'){fg='#E5C07B';label='Paused';}
      else if(s==='confirm'){fg='#F28B82';label='Confirmation needed';}
      else if(s==='stopped'){fg='#F28B82';label='Stopped';}
      else if(s==='visual'){fg='#C4B5FD';label='Visual';}
      else if(s==='done'){fg='#6EE7B7';label='Done';}
      ui.badge.style.color=fg;
      const dot=mk('span',`width:6px;height:6px;border-radius:999px;background:${fg};flex-shrink:0;`);
      if(pulse)dot.className='ds-pulse';
      const txtWrap=mk('span','display:inline-flex;align-items:baseline;',label);
      if(ell){
        const d1=mk('span','','.');d1.className='ds-dot';
        const d2=mk('span','','.');d2.className='ds-dot ds-d2';
        const d3=mk('span','','.');d3.className='ds-dot ds-d3';
        txtWrap.append(d1,d2,d3);
      }
      ui.badge.append(dot,txtWrap);
      ui.llmOut.textContent=text?String(text):'';
    };
    host.__domstepRenderSteps=(steps,activeIndex)=>{
      while(ui.strip.firstChild)ui.strip.removeChild(ui.strip.firstChild);
      const list=Array.isArray(steps)?steps:[];
      let activeEl=null;
      list.forEach((item,i)=>{
        if(i>0){ui.strip.appendChild(mk('span','color:rgba(244,244,245,.22);font-size:14px;line-height:1;user-select:none;flex-shrink:0;','›'));}
        const is=item.state||'pending';
        let color='rgba(244,244,245,.42)',weight='450',opacity='1',dotColor=null,pulse=false,check=false;
        if(is==='done'){color='#6EE7B7';weight='500';opacity='0.9';check=true;}
        else if(is==='active'){color='#FAFAFA';weight='560';dotColor='#6EE7B7';}
        else if(is==='thinking'){color='#F2C94C';weight='560';dotColor='#F2C94C';pulse=true;}
        else if(is==='paused'){color='#E5C07B';weight='550';dotColor='#E5C07B';}
        else if(is==='confirm'||is==='stopped'){color='#F28B82';weight='560';dotColor='#F28B82';}
        const span=mk('span',`display:inline-flex;align-items:center;gap:6px;color:${color};font-weight:${weight};opacity:${opacity};flex-shrink:0;`);
        if(check){span.appendChild(icCheck());}
        else if(dotColor){
          const d=mk('span',`width:6px;height:6px;border-radius:999px;background:${dotColor};flex-shrink:0;`);
          if(pulse)d.className='ds-pulse';
          span.appendChild(d);
        }
        span.appendChild(mk('span','',item.label||''));
        if(i===activeIndex){activeEl=span;}
        ui.strip.appendChild(span);
      });
      if(activeEl&&host.__domstepLastActive!==activeIndex){
        host.__domstepLastActive=activeIndex;
        try{activeEl.scrollIntoView({inline:'center',block:'nearest',behavior:'smooth'});}catch(_e){}
      }
    };
  }

  host.__domstepLastArg=arg;
  while(ui.hlLayer.firstChild)ui.hlLayer.removeChild(ui.hlLayer.firstChild);
  const st=arg.status||'running';
  const ring=st==='thinking'?'rgba(242,201,76,.75)':(st==='confirm'||st==='stopped'?'rgba(242,139,130,.75)':(st==='paused'?'rgba(229,192,123,.75)':(st==='visual'?'rgba(196,181,253,.75)':'rgba(110,231,183,.75)')));
  const halo=st==='thinking'?'rgba(242,201,76,.16)':(st==='confirm'||st==='stopped'?'rgba(242,139,130,.16)':(st==='paused'?'rgba(229,192,123,.16)':(st==='visual'?'rgba(196,181,253,.16)':'rgba(110,231,183,.16)')));
  if(arg.target_rect&&arg.target_rect.w>1&&arg.target_rect.h>1){
    const r=arg.target_rect;
    ui.hlLayer.appendChild(mk('div',`position:fixed;left:${r.x}px;top:${r.y}px;width:${r.w}px;height:${r.h}px;border-radius:6px;box-sizing:border-box;border:1.5px solid ${ring};box-shadow:0 0 0 3px ${halo};pointer-events:none;`));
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
  host.__domstepRenderSteps(arg.steps,arg.active_index);
  return true;
}"#;

pub const STATUS_JS: &str = r#"(_el, arg)=>{
  if(!arg)return false;
  const host=document.getElementById('__domstep_overlay_root');
  if(!host||!host.__domstepApplyStatus||!host.__domstepRenderSteps)return false;
  const prev=host.__domstepLastArg||{steps:[],active_index:0,status:'running',llm_text:null};
  const next=Object.assign({},prev);
  if(arg.status)next.status=arg.status;
  if(arg.llm_text!==undefined&&arg.llm_text!==null)next.llm_text=arg.llm_text;
  if(Array.isArray(next.steps)&&next.steps.length){
    const idx=Math.max(0,Math.min(next.steps.length-1,Number(next.active_index||0)));
    const st=arg.status==='thinking'?'thinking':(arg.status==='paused'?'paused':(arg.status==='done'?'done':(arg.status==='stopped'?'stopped':(arg.status==='confirm'?'confirm':'active'))));
    if(next.steps[idx]){
      next.steps=next.steps.slice();
      next.steps[idx]=arg.active_step?Object.assign({},next.steps[idx],{label:arg.active_step,state:st}):Object.assign({},next.steps[idx],{state:st});
    }
  }
  host.__domstepLastArg=next;
  host.__domstepApplyStatus(next.status,next.llm_text);
  host.__domstepRenderSteps(next.steps,next.active_index);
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
