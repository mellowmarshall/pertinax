pub const RECT_PROBE: &str = "(e)=>{const r=e.getBoundingClientRect();const vw=window.innerWidth||0,vh=window.innerHeight||0;if(!r||r.width<=1||r.height<=1||r.bottom<=0||r.right<=0||r.top>=vh||r.left>=vw)return null;return {x:r.left,y:r.top,w:r.width,h:r.height};}";

pub const ACTING_JS: &str = "(_el, arg)=>{const on=!!arg;window.__domstepActing=on;const h=document.getElementById('__domstep_overlay_root');const u=h&&h.__domstepUI;if(u){const pe=on?'none':'auto';if(u.scrim)u.scrim.style.pointerEvents=pe;if(u.drawer)u.drawer.style.pointerEvents=pe;}return true;}";

pub const RENDER_JS: &str = r#"(_el, arg)=>{
  if(!arg)return false;
  const rootId='__domstep_overlay_root';
  const ctrl=window.__domstepCtrl||(window.__domstepCtrl={paused:false,autoPaused:false,stopped:false,steer:null,steerOpen:false,prevPaused:false,lastHumanTs:0,humanActions:[]});
  if(!Array.isArray(ctrl.humanActions))ctrl.humanActions=[];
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
    const wrap=mk('div','position:fixed;top:14px;right:14px;bottom:14px;width:296px;max-width:calc(100vw - 28px);display:flex;flex-direction:column;pointer-events:none;font-family:-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;-webkit-font-smoothing:antialiased;');
    const col=mk('div','flex:1;min-height:0;width:100%;display:flex;flex-direction:column;align-items:stretch;gap:8px;pointer-events:none;');

    const drawer=mk('div','display:none;width:100%;box-sizing:border-box;background:rgba(12,13,16,.96);border-top:1px solid rgba(255,255,255,.1);padding:10px 10px 8px;pointer-events:auto;color:#F4F4F5;flex-shrink:0;');
    drawer.setAttribute('data-drawer','1');
    const hdrRow=mk('div','display:flex;align-items:center;justify-content:space-between;margin-bottom:7px;');
    hdrRow.append(
      mk('span','font-size:11.5px;font-weight:560;color:rgba(244,244,245,.86);letter-spacing:-0.005em;','Steer model'),
      mk('span','font-size:10.5px;color:rgba(244,244,245,.38);','Esc')
    );
    const inputRow=mk('div','display:flex;align-items:center;gap:6px;');
    const input=document.createElement('input');
    input.type='text';
    input.className='ds-input';
    input.setAttribute('data-steer-input','1');
    input.placeholder='Tell the model what to do…';
    const sendBtn=mk('button','','Send'); sendBtn.className='ds-send'; sendBtn.setAttribute('data-btn','send');
    const cancelBtn=mk('button','','Cancel'); cancelBtn.className='ds-cancel'; cancelBtn.setAttribute('data-btn','cancel');
    inputRow.append(input,sendBtn,cancelBtn);
    const errLine=mk('div','display:none;margin-top:6px;font-size:11px;color:#F28B82;'); errLine.setAttribute('data-steer-err','1');
    drawer.append(hdrRow,inputRow,errLine);

    const scrim=mk('div','flex:1;min-height:0;display:flex;flex-direction:column;overflow:hidden;box-sizing:border-box;background:rgba(16,17,20,.90);backdrop-filter:blur(22px) saturate(160%);-webkit-backdrop-filter:blur(22px) saturate(160%);border:1px solid rgba(255,255,255,.12);border-radius:14px;box-shadow:0 18px 44px rgba(0,0,0,.42),inset 0 1px 0 rgba(255,255,255,.08);pointer-events:auto;color:#F4F4F5;');
    scrim.setAttribute('data-scrim','1');
    const statusRow=mk('div','display:flex;flex-direction:column;gap:4px;padding:12px 14px 10px;border-bottom:1px solid rgba(255,255,255,.08);flex-shrink:0;');
    statusRow.setAttribute('data-status-row','1');
    const badge=mk('span','display:inline-flex;align-items:center;gap:6px;font:600 12px/1.2 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;letter-spacing:-0.005em;');
    const llmOut=mk('div','max-height:54px;overflow-y:auto;font:450 12px/1.38 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;color:rgba(244,244,245,.76);white-space:pre-wrap;word-break:break-word;');
    statusRow.append(badge,llmOut);

    const strip=mk('div','flex:1;min-height:0;overflow-y:auto;overflow-x:hidden;display:flex;flex-direction:column;gap:3px;padding:8px 10px;font:450 12.5px/1.35 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;letter-spacing:-0.01em;');
    strip.className='ds-strip';
    strip.setAttribute('data-strip','1');
    strip.addEventListener('scroll',()=>{try{sessionStorage.setItem('__domstep_scroll_v1',String(strip.scrollTop));}catch(_e){}},{passive:true});

    const mainRow=mk('div','display:flex;align-items:center;justify-content:space-between;gap:4px;padding:8px 9px;border-top:1px solid rgba(255,255,255,.08);flex-shrink:0;');
    const controls=mk('div','width:100%;display:flex;align-items:center;justify-content:space-between;gap:4px;');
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
    mainRow.append(controls);
    scrim.append(statusRow,strip,drawer,mainRow);
    col.append(scrim);
    wrap.appendChild(col);
    sr.append(hlLayer,wrap);

    const syncButtons=()=>{
      while(pauseIcon.firstChild)pauseIcon.removeChild(pauseIcon.firstChild);
      pauseIcon.appendChild(ctrl.paused?icPlay():icPause());
      pauseLabel.textContent=ctrl.paused?'Resume':'Pause';
      pauseBtn.className=ctrl.paused?'ds-btn ds-btn-pause is-paused':'ds-btn ds-btn-pause';
      steerBtn.className=ctrl.steerOpen?'ds-btn ds-btn-steer is-open':'ds-btn ds-btn-steer';
      drawer.style.display=ctrl.steerOpen?'block':'none';
    };
    const closeDrawer=(restorePause)=>{
      ctrl.steerOpen=false;
      if(restorePause){ctrl.paused=!!ctrl.prevPaused;if(!ctrl.paused)ctrl.autoPaused=false;}
      errLine.style.display='none';errLine.textContent='';syncButtons();
    };
    const submitSteer=()=>{
      const text=(input.value||'').trim();
      if(!text)return;
      ctrl.steer=text;input.value='';ctrl.paused=false;ctrl.autoPaused=false;ctrl.steerOpen=false;
      errLine.style.display='none';errLine.textContent='';syncButtons();
    };
    steerBtn.addEventListener('click',()=>{
      if(ctrl.steerOpen){closeDrawer(true);return;}
      ctrl.prevPaused=!!ctrl.paused;ctrl.paused=true;ctrl.autoPaused=false;ctrl.steerOpen=true;
      syncButtons();input.focus();
    });
    cancelBtn.addEventListener('click',()=>closeDrawer(true));
    sendBtn.addEventListener('click',submitSteer);
    input.addEventListener('keydown',(e)=>{
      if(e.key==='Enter'){e.preventDefault();submitSteer();}
      else if(e.key==='Escape'){e.preventDefault();closeDrawer(true);}
      e.stopPropagation();
    });
    pauseBtn.addEventListener('click',()=>{
      ctrl.paused=!ctrl.paused;ctrl.autoPaused=false;
      if(!ctrl.paused&&ctrl.steerOpen)ctrl.steerOpen=false;
      syncButtons();
      if(host.__domstepApplyStatus)host.__domstepApplyStatus(ctrl.paused?'paused':'active',ctrl.paused?'Paused — act on the page, steer, or click Resume':null);
    });
    stopBtn.addEventListener('click',()=>{
      ctrl.stopped=true;ctrl.paused=false;ctrl.autoPaused=false;ctrl.steerOpen=false;syncButtons();
      if(host.__domstepApplyStatus)host.__domstepApplyStatus('stopped','Stopping after current check…');
    });
    ui={hlLayer,drawer,scrim,statusRow,badge,llmOut,strip,steerBtn,pauseBtn,stopBtn,errLine,syncButtons};
    host.__domstepUI=ui;
    host.__domstepApplyStatus=(status,text)=>{
      const s=status||'running';
      ui.statusRow.style.display='flex';
      while(ui.badge.firstChild)ui.badge.removeChild(ui.badge.firstChild);
      let fg='#6EE7B7',label='Running',pulse=true,ell=false;
      if(s==='planning'){fg='#7DD3FC';label='Planning';pulse=true;ell=true;}
      else if(s==='thinking'){fg='#F2C94C';label='Thinking';pulse=true;ell=true;}
      else if(s==='paused'){fg='#E5C07B';label='Paused';pulse=false;}
      else if(s==='confirm'){fg='#F28B82';label='Confirmation needed';pulse=false;}
      else if(s==='stopped'){fg='#F28B82';label='Stopped';pulse=false;}
      else if(s==='visual'){fg='#C4B5FD';label='Visual';pulse=true;}
      else if(s==='done'){fg='#6EE7B7';label='Done';pulse=false;}
      const argNow=host.__domstepLastArg||{};
      const total=Array.isArray(argNow.steps)?argNow.steps.length:0;
      const doneCnt=Array.isArray(argNow.steps)?argNow.steps.filter(x=>x&&x.state==='done').length:0;
      const prog=total>0&&s!=='planning'?` · ${doneCnt}/${total}`:'';
      ui.badge.style.color=fg;
      const dot=mk('span',`width:6px;height:6px;border-radius:999px;background:${fg};flex-shrink:0;`);
      if(pulse)dot.className='ds-pulse';
      const txtWrap=mk('span','display:inline-flex;align-items:baseline;',label+prog);
      if(ell){
        const d1=mk('span','','.');d1.className='ds-dot';
        const d2=mk('span','','.');d2.className='ds-dot ds-d2';
        const d3=mk('span','','.');d3.className='ds-dot ds-d3';
        txtWrap.append(d1,d2,d3);
      }
      ui.badge.append(dot,txtWrap);
      ui.llmOut.textContent=text?String(text):(s==='planning'?'Inspecting page and preparing steps…':'');
    };
    const updateRow=(row,item,i)=>{
      const is=item.state||'pending';
      let color='rgba(244,244,245,.46)',weight='450',bg='transparent',dotColor=null,pulse=false,check=false;
      if(is==='done'){color='#6EE7B7';weight='500';bg='rgba(110,231,183,.05)';check=true;}
      else if(is==='active'){color='#FAFAFA';weight='560';bg='rgba(255,255,255,.07)';dotColor='#6EE7B7';pulse=true;}
      else if(is==='planning'){color='#7DD3FC';weight='560';bg='rgba(125,211,252,.08)';dotColor='#7DD3FC';pulse=true;}
      else if(is==='thinking'){color='#F2C94C';weight='560';bg='rgba(242,201,76,.08)';dotColor='#F2C94C';pulse=true;}
      else if(is==='paused'){color='#E5C07B';weight='550';bg='rgba(229,192,123,.08)';dotColor='#E5C07B';}
      else if(is==='confirm'||is==='stopped'){color='#F28B82';weight='560';bg='rgba(242,139,130,.08)';dotColor='#F28B82';}
      row.style.cssText=`display:flex;align-items:flex-start;gap:8px;padding:6px 8px;border-radius:8px;background:${bg};color:${color};font-weight:${weight};flex-shrink:0;`;
      while(row.firstChild)row.removeChild(row.firstChild);
      const ic=mk('span','width:16px;flex-shrink:0;display:inline-flex;align-items:center;justify-content:center;padding-top:2px;font-size:10.5px;color:inherit;');
      if(check){ic.appendChild(icCheck());}
      else if(dotColor){
        const d=mk('span',`width:6px;height:6px;border-radius:999px;background:${dotColor};flex-shrink:0;`);
        if(pulse)d.className='ds-pulse';
        ic.appendChild(d);
      }else{ic.textContent=String(i+1);ic.style.opacity='0.6';}
      const txt=mk('span','flex:1;min-width:0;white-space:normal;word-break:break-word;',item.label||'');
      row.append(ic,txt);
    };
    host.__domstepRenderSteps=(steps,activeIndex)=>{
      const list=Array.isArray(steps)?steps:[];
      let saved=0;
      try{saved=Number(sessionStorage.getItem('__domstep_scroll_v1')||'0')||0;}catch(_e){}
      const prevScroll=host.__domstepInitScroll?ui.strip.scrollTop:saved;
      host.__domstepInitScroll=true;
      if(ui.strip.children.length===list.length){
        list.forEach((item,i)=>updateRow(ui.strip.children[i],item,i));
      }else{
        while(ui.strip.firstChild)ui.strip.removeChild(ui.strip.firstChild);
        list.forEach((item,i)=>{const row=mk('div','');updateRow(row,item,i);ui.strip.appendChild(row);});
        ui.strip.scrollTop=prevScroll;
      }
      const activeEl=(typeof activeIndex==='number'&&activeIndex>=0&&activeIndex<ui.strip.children.length)?ui.strip.children[activeIndex]:null;
      if(activeEl&&host.__domstepLastActive!==activeIndex){
        host.__domstepLastActive=activeIndex;
        const viewH=ui.strip.clientHeight||0;
        if(viewH>0){
          const cur=ui.strip.scrollTop;
          const top=activeEl.offsetTop;
          const bot=top+activeEl.offsetHeight;
          if(top<cur+16||bot>cur+viewH-28){
            const targetTop=Math.max(0,top-Math.max(24,(viewH-activeEl.offsetHeight)/3));
            try{ui.strip.scrollTo({top:targetTop,behavior:'smooth'});}catch(_e){ui.strip.scrollTop=targetTop;}
            try{sessionStorage.setItem('__domstep_scroll_v1',String(Math.round(targetTop)));}catch(_e){}
          }
        }
      }
    };
  }

  if(!window.__domstepListenersBound){
    window.__domstepListenersBound=true;
    let lastFillEl=null,lastFillTs=0;
    const clean=(s)=>String(s||'').replace(/\s+/g,' ').trim().slice(0,80);
    const inOverlay=(e)=>{
      const h=document.getElementById(rootId);
      return !!(h&&e.composedPath&&e.composedPath().includes(h));
    };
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
    const nameOf=(el)=>{
      if(!el||!el.getAttribute)return '';
      const al=clean(el.getAttribute('aria-label')); if(al)return al;
      if(el.labels&&el.labels[0]){const l=clean(el.labels[0].textContent);if(l)return l;}
      const ph=clean(el.getAttribute('placeholder')); if(ph)return ph;
      const role=roleOf(el);
      if(['link','button','tab','menuitem'].includes(role)){
        const tx=clean(el.innerText||el.textContent);if(tx)return tx;
      }
      const ti=clean(el.getAttribute('title')); if(ti)return ti;
      return clean(el.getAttribute('name'));
    };
    const ancOf=(el)=>{
      if(!el||!el.parentElement||!el.parentElement.closest)return '';
      const box=el.parentElement.closest('dialog,form,fieldset,section,nav,main,tr,[role="dialog"],[role="form"],[role="region"],[role="row"]');
      if(!box)return '';
      const al=clean(box.getAttribute('aria-label')); if(al)return al;
      const hd=box.querySelector&&box.querySelector('legend,h1,h2,h3,h4');
      return hd?clean(hd.textContent):'';
    };
    const record=(verb,el)=>{
      if(!el)return;
      const c=window.__domstepCtrl; if(!c)return;
      const now=Date.now();
      c.lastHumanTs=now;
      if(verb==='fill'&&el===lastFillEl&&(now-lastFillTs)<1500)return;
      if(verb==='fill'){lastFillEl=el;lastFillTs=now;}
      if(!c.paused){c.paused=true;c.autoPaused=true;}
      const act={verb,role:roleOf(el),name:nameOf(el),ancestor:ancOf(el),ts_ms:now};
      if(!Array.isArray(c.humanActions))c.humanActions=[];
      c.humanActions.push(act);
      if(c.humanActions.length>20)c.humanActions.splice(0,c.humanActions.length-20);
      try{sessionStorage.setItem('__domstep_human_v1',JSON.stringify(c.humanActions));}catch(_e){}
      const h=document.getElementById(rootId);
      if(h&&h.__domstepUI)h.__domstepUI.syncButtons();
      if(h&&h.__domstepApplyStatus){
        const what=act.verb==='click'?(act.name?`Clicked "${act.name}"`:`Clicked ${act.role}`):(act.verb==='fill'?(act.name?`Filled ${act.name}`:'Filled field'):(act.name?`Selected "${act.name}"`:'Selected option'));
        const tail=c.autoPaused?'Taking over — click Resume or wait 2s':`Paused — recorded ${c.humanActions.length} action(s)`;
        h.__domstepApplyStatus('paused',`You: ${what} · ${tail}`);
      }
    };
    window.addEventListener('click',(e)=>{
      if(window.__domstepActing||inOverlay(e))return;
      const raw=e.target&&e.target.closest?e.target.closest('a,button,input,select,textarea,label,[role],[tabindex]'):e.target;
      if(!raw)return;
      const el=(raw.tagName&&raw.tagName.toLowerCase()==='label'&&raw.control)?raw.control:raw;
      const role=roleOf(el);
      if(['textbox','searchbox','combobox'].includes(role))return;
      record('click',el);
    },true);
    window.addEventListener('change',(e)=>{
      if(window.__domstepActing||inOverlay(e))return;
      const el=e.target; if(!el||!el.tagName)return;
      const t=el.tagName.toLowerCase(),ty=(el.type||'').toLowerCase();
      if(t==='select')record('select',el);
      else if(t==='input'&&['date','datetime-local','time','month','week','color','range','file'].includes(ty))record('fill',el);
    },true);
    window.addEventListener('input',(e)=>{
      if(window.__domstepActing||inOverlay(e))return;
      const el=e.target; if(!el)return;
      const t=(el.tagName||'').toLowerCase(),ty=(el.type||'').toLowerCase();
      if(t==='textarea'||el.isContentEditable||(t==='input'&&!['checkbox','radio','button','submit','reset'].includes(ty)))record('fill',el);
    },true);
    const touch=()=>{
      const c=window.__domstepCtrl;
      if(c&&c.autoPaused)c.lastHumanTs=Date.now();
    };
    window.addEventListener('pointerdown',(e)=>{if(!window.__domstepActing&&!inOverlay(e))touch();},true);
    window.addEventListener('keydown',(e)=>{if(!window.__domstepActing&&!inOverlay(e))touch();},true);
  }

  host.__domstepLastArg=arg;
  while(ui.hlLayer.firstChild)ui.hlLayer.removeChild(ui.hlLayer.firstChild);
  const st=arg.status||'running';
  const ring=st==='thinking'?'rgba(242,201,76,.75)':(st==='confirm'||st==='stopped'?'rgba(242,139,130,.75)':(st==='paused'?'rgba(229,192,123,.75)':(st==='visual'?'rgba(196,181,253,.75)':'rgba(110,231,183,.75)')));
  const halo=st==='thinking'?'rgba(242,201,76,.16)':(st==='confirm'||st==='stopped'?'rgba(242,139,130,.16)':(st==='paused'?'rgba(229,192,123,.16)':(st==='visual'?'rgba(196,181,253,.16)':'rgba(110,231,183,.16)')));
  if(arg.target_rect&&arg.target_rect.w>1&&arg.target_rect.h>1){
    const r=arg.target_rect;
    ui.hlLayer.appendChild(mk('div',`position:fixed;left:${r.x}px;top:${r.y}px;width:${r.w}px;height:${r.h}px;border-radius:6px;box-sizing:border-box;border:1.5px solid ${ring};box-shadow:0 0 0 3px ${halo};pointer-events:none;`));
    const tx=r.x+r.w/2,ty=r.y+r.h/2;
    let prev={x:Math.max(40,tx-180),y:Math.max(40,ty-110)};
    try{const raw=sessionStorage.getItem('__domstep_cursor_v1');if(raw){const p=JSON.parse(raw);if(p&&Number.isFinite(p.x)&&Number.isFinite(p.y))prev=p;}}catch(_e){}
    const curEl=svgIcon('0 0 24 24',20,20,[['path',{d:'M4 3L19 12L12.5 13.5L9.5 20L4 3Z',fill:'#FAFAFA',stroke:'#101114','stroke-width':1.5,'stroke-linejoin':'round'}]]);
    curEl.style.cssText=`position:fixed;left:0;top:0;width:20px;height:20px;pointer-events:none;filter:drop-shadow(0 2px 5px rgba(0,0,0,.55));transform:translate(${prev.x}px,${prev.y}px);`;
    const ripple=mk('div',`position:fixed;left:${tx-12}px;top:${ty-12}px;width:24px;height:24px;border-radius:999px;border:2px solid ${ring};opacity:0;transform:scale(.5);pointer-events:none;transition:transform .24s ease-out,opacity .28s ease-out;`);
    ui.hlLayer.append(curEl,ripple);
    const key=`${Math.round(tx)}:${Math.round(ty)}`;
    if(host.__domstepCursorKey!==key){
      host.__domstepCursorKey=key;
      const cx=(prev.x+tx)/2+(ty-prev.y)*0.18,cy=(prev.y+ty)/2-(tx-prev.x)*0.18;
      const t0=performance.now(),dur=260;
      const tick=(now)=>{
        const u=Math.min(1,(now-t0)/dur);
        const e=u<0.5?4*u*u*u:1-Math.pow(-2*u+2,3)/2;
        const m=1-e;
        const x=m*m*prev.x+2*m*e*cx+e*e*tx,y=m*m*prev.y+2*m*e*cy+e*e*ty;
        curEl.style.transform=`translate(${x.toFixed(1)}px,${y.toFixed(1)}px)`;
        if(u<1)requestAnimationFrame(tick);
        else{ripple.style.opacity='0.85';ripple.style.transform='scale(1.25)';setTimeout(()=>{ripple.style.opacity='0';},120);}
      };
      requestAnimationFrame(tick);
      try{sessionStorage.setItem('__domstep_cursor_v1',JSON.stringify({x:tx,y:ty}));}catch(_e){}
    }else{curEl.style.transform=`translate(${tx}px,${ty}px)`;}
  }

  const effectiveStatus=ctrl.stopped?'stopped':(ctrl.paused?'paused':st);
  host.__domstepApplyStatus(effectiveStatus,arg.llm_text);

  if(arg.steer_error){ui.errLine.textContent=String(arg.steer_error);ui.errLine.style.display='block';}
  else if(!ctrl.steerOpen){ui.errLine.style.display='none';}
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
    const st=arg.status==='planning'?'planning':(arg.status==='thinking'?'thinking':(arg.status==='paused'?'paused':(arg.status==='done'?'done':(arg.status==='stopped'?'stopped':(arg.status==='confirm'?'confirm':'active')))));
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
  let stored=[];
  try{const raw=sessionStorage.getItem('__domstep_human_v1');if(raw){const a=JSON.parse(raw);if(Array.isArray(a))stored=a;}sessionStorage.removeItem('__domstep_human_v1');}catch(_e){}
  if(!c)return {paused:false,auto_paused:false,stopped:false,steer:null,human_actions:stored,idle_ms:null};
  const s=c.steer||null; if(s)c.steer=null;
  const acts=(Array.isArray(c.humanActions)&&c.humanActions.length)?c.humanActions.slice():stored;
  c.humanActions=[];
  return {paused:!!c.paused,auto_paused:!!c.autoPaused,stopped:!!c.stopped,steer:s,human_actions:acts,idle_ms:c.lastHumanTs?Math.max(0,Date.now()-c.lastHumanTs):null};
})()"#;

pub const TRAIL_READ_JS: &str = r#"(()=>{
  try{const raw=sessionStorage.getItem('__domstep_trail_v1');if(!raw)return [];const arr=JSON.parse(raw);return Array.isArray(arr)?arr.slice(-30):[];}catch(_e){return [];}
})()"#;

pub const TRAIL_WRITE_JS: &str = r#"(_el, arg)=>{
  try{if(Array.isArray(arg))sessionStorage.setItem('__domstep_trail_v1',JSON.stringify(arg.slice(-30)));return true;}catch(_e){return false;}
}"#;

pub const TRAIL_CLEAR_JS: &str = r#"(()=>{
  try{sessionStorage.removeItem('__domstep_trail_v1');sessionStorage.removeItem('__domstep_human_v1');window.__domstepActing=false;window.__domstepCtrl={paused:false,autoPaused:false,stopped:false,steer:null,steerOpen:false,prevPaused:false,lastHumanTs:0,humanActions:[]};return true;}catch(_e){return false;}
})()"#;

pub const CLEAR_JS: &str = "(()=>{const h=document.getElementById('__domstep_overlay_root');if(h)h.remove();return true;})()";
