// Keep unsent edits separately so a failed request or another tab cannot replace an entire save.
export function createProgressSync(onUpdate,allowed){
  const legacy={mission:'jackcui-leonida-progress-v1',guide:'jackcui-leonida-play-checks-v1'};
  const prefix='leonida-sync-v2:';
  let account='',message='正在检查云端进度…',signedOut=false,working=false,again=false;
  function saved(k,fallback){try{return JSON.parse(localStorage.getItem(k))??fallback}catch{return fallback}}
  account=saved(prefix+'active','');
  const key=(type,id='')=>prefix+account+':'+type+id;
  function pending(){
    const p=key('edit:');return Object.keys(localStorage).filter(k=>k.startsWith(p)).map(k=>saved(k,null)).filter(Boolean);
  }
  function records(){
    if(!account){
      const guestDates=saved(prefix+'guest-dates',{});
      return Object.entries(legacy).flatMap(([kind,k])=>saved(k,[]).map(id=>{
        const item=kind+'/'+id;return {item,checked:true,stamp:guestDates[item]||'0'};
      }));
    }
    const marks=new Map(saved(key('rows'),[]).map(row=>[row.item,row]));
    for(const row of pending())marks.set(row.item,row);
    return [...marks.values()];
  }
  function read(kind){
    return new Set(records().filter(x=>x.checked&&x.item.startsWith(kind+'/')).map(x=>x.item.slice(kind.length+1)));
  }
  function mark(kind,id,checked){
    if(!account){
      const vals=read(kind);if(checked)vals.add(id);else vals.delete(id);
      const dates=saved(prefix+'guest-dates',{});
      if(checked)dates[kind+'/'+id]=Date.now()+'-'+crypto.randomUUID();else delete dates[kind+'/'+id];
      localStorage.setItem(prefix+'guest-dates',JSON.stringify(dates));
      localStorage.setItem(legacy[kind],JSON.stringify([...vals]));
    }else{
      const item=kind+'/'+id;
      const base=saved(key('edit:',item),null)||saved(key('rows'),[]).find(x=>x.item===item);
      const clock=Math.max(Date.now(),Number((base?.stamp||'0').split('-')[0])+1);
      localStorage.setItem(key('edit:',item),JSON.stringify({item,checked,stamp:clock+'-'+crypto.randomUUID()}));
      message='正在保存到云端…';
    }
    void refresh();
  }
  async function refresh(){
    if(working){again=true;return}
    working=true;
    try{
      do{
        again=false;
        let response=await fetch('/api/progress',{cache:'no-store',signal:AbortSignal.timeout(10000)});
        if(response.status===401){account='';localStorage.removeItem(prefix+'active');signedOut=true;message='仅保存在此浏览器';break}
        if(!response.ok)throw Error();
        let data=await response.json();
        account=data.account;localStorage.setItem(prefix+'active',JSON.stringify(account));signedOut=false;
        const claim=prefix+'legacy-owner';
        const initial=[];
        if(!localStorage.getItem(claim)){
          for(const [kind,k] of Object.entries(legacy))for(const id of saved(k,[]))
            if(allowed.has(kind+'/'+id))initial.push({item:kind+'/'+id,checked:true,stamp:saved(prefix+'guest-dates',{})[kind+'/'+id]||'0'});
        }
        const edits=pending(),known=new Set(edits.map(r=>r.item));
        const batch=[...initial.filter(x=>!known.has(x.item)),...edits];
        if(batch.length){
          response=await fetch('/api/progress',{method:'POST',headers:{'Content-Type':'application/json'},
            body:JSON.stringify({account,marks:batch}),signal:AbortSignal.timeout(12000)});
          if(!response.ok)throw Error();
          data=await response.json();
        }
        if(data.account!==account)throw Error();
        localStorage.setItem(key('rows'),JSON.stringify(data.marks));
        if(!localStorage.getItem(claim))localStorage.setItem(claim,account);
        for(const e of edits)if(saved(key('edit:',e.item),null)?.stamp===e.stamp)localStorage.removeItem(key('edit:',e.item));
        message='已同步到云端';
      }while(again);
    }catch{message='暂时无法同步，已保留本机记录'}finally{working=false;onUpdate()}
  }
  function status(){return {message,signedOut,working}}
  window.addEventListener('online',refresh);
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)void refresh()});
  window.addEventListener('storage',e=>{if(e.key?.startsWith(prefix)||Object.values(legacy).includes(e.key))onUpdate()});
  setInterval(()=>{if(!document.hidden)void refresh()},20000);
  return {read,records,mark,refresh,status};
}
