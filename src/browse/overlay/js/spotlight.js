(_el, arg)=>{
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
}
