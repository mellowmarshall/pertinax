(_el, arg)=>{
  const c=window.__pertinaxCtrl||(window.__pertinaxCtrl={paused:false,autoPaused:false,stopped:false,lastHumanTs:0,humanActions:[]});
  if(!Array.isArray(c.humanActions))c.humanActions=[];
  if(!window.__pertinaxHumanBound){
    window.__pertinaxHumanBound=true;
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
    const skip=(e)=>!e||!e.isTrusted||window.__pertinaxActing||Date.now()<(window.__pertinaxActEndTs||0);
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
  }
  if(arg&&arg.clearSpotlight){
    const h=document.getElementById('__pertinax_spotlight_root');
    if(h){
      if(h.__dsRaf){cancelAnimationFrame(h.__dsRaf);h.__dsRaf=0;}
      h.__dsTarget=null;
      const ring=h.__dsRing;
      if(ring){
        ring.style.opacity='0';
        ring.style.boxShadow='none';
      }
      if(h.__dsFadeTimer)clearTimeout(h.__dsFadeTimer);
      h.__dsFadeTimer=setTimeout(()=>{
        try{if(h.hidePopover&&h.matches&&h.matches(':popover-open'))h.hidePopover();}catch(_e){}
      },150);
    }
  }
  const iw=Math.max(1,window.innerWidth||1);
  const ow=window.outerWidth||iw;
  const vh=Math.round((window.innerHeight||0)*(ow/iw));
  return {ok:true,viewport_h:vh>100?vh:null};
}
