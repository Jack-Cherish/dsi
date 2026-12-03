'use strict';
const $=id=>document.getElementById(id);
const names={douban:'豆瓣小组',xhs:'小红书',wellcee:'Wellcee'};
const bathPattern=/(?:独立|独享|单独|专用)(?:的)?(?:卫生间|卫浴)|独卫|主卧独卫/;
let state={entries:[],job:{sources:{}}}, source='all', pending=false, notice='', previous='', timer;
let matched=null, matchSeq=0;
let activeId=sessionStorage.getItem('rent-match-job')||'', displayedId='', journeys=null, refreshEpoch=0;
const opened=new Set();
function distanceLabel(meters){
  if(!Number.isFinite(meters))return '待核实';
  return meters<1000?Math.round(meters)+' 米':(meters/1000).toFixed(1)+' 公里';
}
function routeLabel(route){return route.provider==='地铁估算' && route.summary.startsWith('步行至')?'步行估算':route.provider}
function stationsLabel(lead){
  const stops=lead.nearbyMetro||[];
  if(!stops.length)return '站名及距离待核实';
  return stops.map(s=>s.name+'站 · '+(s.meters==null?'距离待核实':Math.round(s.meters).toLocaleString('zh-CN')+' 米')+'（'+s.source+'）').join('；');
}
function el(tag,txt,cls){
  const n=document.createElement(tag);
  if(txt!=null)n.textContent=txt;
  if(cls)n.className=cls;
  return n;
}
const yuan=n=>n.toLocaleString('zh-CN');
function price(r){return r?(r.min===r.max?yuan(r.min):yuan(r.min)+'–'+yuan(r.max)):''}
function rows(){
  const q=$('search').value.trim().toLowerCase(), cap=Number($('budget').value), kind=$('kind').value;
  const result=state.entries.flatMap(post=>post.leads.map((lead,i)=>({post,lead,key:post.id+'_'+i}))).filter(({post,lead})=>
    lead.status!=='求租' && lead.rentLabel!=='求租帖' && (source==='all'||post.source===source) && (!kind||lead.status===kind) && (!cap||(lead.rent && lead.rent.min<=cap))
    && (!q || [post.title,lead.text,...lead.loc,...post.replies.map(r=>r.text)].join(' ').toLowerCase().includes(q)));
  if(matched){
    const map=new Map(result.map(r=>[r.key,r]));
    return matched.matches.filter(m=>map.has(m.key)).map(m=>({...map.get(m.key),match:m}));
  }
  if(source==='xhs'){
    const hasRoom=row=>Boolean(row.post.roomPhotos?.length || row.post.replies.some(r=>r.authorProof && r.roomPhotos?.length));
    result.sort((a,b)=>Number(hasRoom(b))-Number(hasRoom(a)));
  }
  return result;
}
const viewer=el('dialog',null,'viewer');
const vHead=el('header'),vTitle=el('strong'),vClose=el('button','关闭'),vImg=el('img'),vNav=el('div',null,'vnav');
const vPrev=el('button','上一张'),vNext=el('button','下一张'),vSave=el('a','保存照片');
vHead.append(vTitle,vClose);vNav.append(vPrev,vSave,vNext);viewer.append(vHead,vImg,vNav);document.body.append(viewer);
viewer.setAttribute('aria-label','查看房源配图');
let viewing=[],at=0,caption='';
function showImage(i){
  at=i;vImg.src='/photos/'+viewing[i];vImg.alt=caption+'第 '+(i+1)+' 张';
  vTitle.textContent=caption+' · '+(i+1)+' / '+viewing.length;
  vSave.href=vImg.src;vSave.download='房源配图-'+(i+1)+'.'+viewing[i].split('.').at(-1);
  vPrev.disabled=i===0;vNext.disabled=i===viewing.length-1;
}
vPrev.onclick=()=>showImage(at-1);vNext.onclick=()=>showImage(at+1);vClose.onclick=()=>viewer.close();
viewer.onkeydown=e=>{if(e.key==='ArrowLeft' && at>0)showImage(at-1);if(e.key==='ArrowRight' && at+1<viewing.length)showImage(at+1)};
viewer.onclick=e=>{if(e.target===viewer)viewer.close()};
function gallery(part,label){
  const out=el('div',null,'gallery'),files=part?.photos||[];
  if(files.length){
    out.append(el('small',label+' · '+files.length+' 张'));
    const strip=el('div',null,'strip');
    files.forEach((f,i)=>{
      const b=el('button'),img=el('img');b.type='button';img.src='/photos/'+f;
      img.loading='lazy';img.alt=label+'第 '+(i+1)+' 张，点击放大';
      b.onclick=()=>{viewing=files;caption=label;showImage(i);viewer.showModal()};
      b.append(img);strip.append(b);
    });
    out.append(strip);
  }
  if(part?.photoMisses)out.append(el('small',part.photoMisses+' 张配图读取失败。'));
  if(part?.photoLimited)out.append(el('small','本帖已达到本轮配图读取上限。'));
  if(part?.retainedPhotos)out.append(el('small','其中 '+part.retainedPhotos+' 张来自上次采集。'));
  return out;
}
function detail(post,lead){
  const d=el('div',null,'detail');
  if(post.source==='xhs' && lead.rentEvidence?.length){
    d.append(el('h4','帖主报价依据'));
    for(const q of lead.rentEvidence){
      d.append(el('small',[q.origin,q.proof,q.conversion,q.date].filter(Boolean).join(' · ')));
      if(q.question)d.append(el('p','提问：'+q.question));
      d.append(el('p',q.quote));
    }
  }else if(lead.rent)d.append(el('h4','租金原句 · '+lead.origin),el('p',lead.rent.quote));
  d.append(el('h4','原帖正文'),el('p',post.body||'原帖没有可读正文。'));
  if(lead.origin==='回复')d.append(gallery(post,'原帖配图'));
  if(post.source==='douban' && lead.origin!=='回复'){
    const other=(post.photos||[]).filter(f=>!post.roomPhotos?.includes(f));
    if(other.length)d.append(gallery({photos:other},'正文其他配图'));
  }
  if(post.source!=='wellcee'){
    d.append(el('h4','已读取的回复 · '+post.replies.length));
    if(!post.replies.length)d.append(el('p','本次读取的页面中没有可提取的回复。'));
  }
  for(const r of post.replies){
    const box=el('div',null,'reply');
    if(post.source!=='wellcee')box.append(el('small',r.authorProof?'帖主回复 · '+r.authorProof:'其他或身份未核实的留言'));
    box.append(el('p',r.text));
    box.append(gallery({photos:r.roomPhotos},r.authorProof?'帖主回复中的室内照片':'留言者提供的室内照片'));
    if(r.date)box.append(el('small',r.date));d.append(box);
  }
  if(post.note)d.append(el('p',post.note,'error'));
  d.append(el('small','采集于 '+new Date(post.seen).toLocaleString('zh-CN')));
  return d;
}
function card({post,lead,key,match}){
  const c=el('article',null,'card'), top=el('div',null,'cardtop'), tags=el('div',null,'tags');
  tags.append(el('span',names[post.source],'tag '+post.source),el('span',lead.origin==='回复'?'回复中的线索':'正文线索','tag grey'));
  if(lead.status!=='出租线索')tags.append(el('span',lead.status,'tag grey'));
  const p=el('span',lead.rent?'¥'+price(lead.rent):lead.rentLabel||'租金待确认',lead.rent?'price':'unknown');
  if(lead.rent)p.append(el('small',' / 月'));
  top.append(tags,p);
  c.append(top,el('h3',post.title||'小红书笔记'),el('p',lead.text,'snippet'));
  const facts=el('div',null,'listing-facts'), cardRoute=match?.route||journeys?.[key];
  const nearStation=lead.nearbyMetro?.[0];
  facts.append(el('span','租赁方式 · '+(match?(match.kind||'未注明'):(lead.kind||'未注明')),'tag grey'));
  facts.append(el('span','独卫 · '+(match?(match.bath?'有':'未确认'):lead.text&&bathPattern.test(lead.text)?'有':'未确认'),'tag grey'));
  facts.append(el('span','性别 · '+(match?(match.female?'限女':'未注明'):'未注明'),'tag grey'));
  if(nearStation)facts.append(el('span','地铁 · '+nearStation.name+'站','tag grey'));
  if(cardRoute)facts.append(el('span','通勤 · '+cardRoute.minutes+' 分钟','tag grey'));
  if(match?.address)facts.append(el('span','位置 · '+match.address,'tag grey'));
  c.append(facts);
  if(match?.score){
    const {score,rank}=match;
    const rating=el('div',null,'match-rating'), icons=el('span',null,'rating-stars');
    icons.setAttribute('aria-hidden','true');
    for(let i=1;i<=5;i++){
      icons.append(el('span',i<=score.stars?'★':'☆',i===score.stars+0.5?'half-star':''));
    }
    rating.append(icons,el('strong','匹配度 '+score.stars+' 星'),el('span','第 '+rank+' 名 · '+score.total+' / 100 分','rank-score'));
    rating.title='总分除以 20，四舍五入至半星';
    c.append(rating);
    const breakdown=el('details',null,'score-details');
    breakdown.append(el('summary','查看 '+score.parts.length+' 项评分与同分依据'));
    for(const part of score.parts)breakdown.append(el('div',part.label+' '+part.points+' / '+part.max+' 分 · '+part.reason,'meta'));
    if(match.tieBreak){
      const t=match.tieBreak;
      breakdown.append(el('div','同分比较 · '+t.rule+'（本次：通勤 '+t.commute+' 分钟，月租 '+(t.rent==null?'待确认':yuan(t.rent)+' 元')+'，编号 '+t.key+'）','meta'));
    }
    c.append(breakdown);
  }
  c.append(el('div','附近地铁 · '+stationsLabel(lead),'station-info'));
  if(lead.heatingNote)c.append(el('div','供暖说明 · '+lead.heatingNote,'meta'));
  const route=cardRoute;
  if(route){
    const trip=el('div',null,'trip'), link=el('a',route.fromStation?'从地铁站查看百度地图路线 ↗':'从房源查看百度地图路线 ↗');
    link.href=route.url;link.target='_blank';link.rel='noreferrer';
    trip.append(el('strong','单程 '+route.minutes+' 分钟 · '+distanceLabel(route.meters)+' · '+routeLabel(route)),el('div',route.summary),el('small',route.basis),link);
    if(match?.evidence.length)trip.append(el('small','房源依据 · '+match.evidence.join(' / ')));
    c.append(trip);
  }else c.append(el('small',journeys?'单程通勤 · 距离及用时待核实':'单程通勤 · 按需求匹配后显示距离和用时','meta'));
  if(post.source==='xhs' && lead.rent)
    c.append(el('div',lead.rentLabel+' · “'+lead.rent.quote+'”','meta'));
  else if(post.source==='xhs' && lead.rentEvidence?.length)
    c.append(el('div',lead.rentEvidence[0].origin+' · “'+lead.rentEvidence[0].quote+'”','meta'));
  const attached=lead.origin==='回复'?post.replies[lead.replyIndex]:post;
  if(post.source!=='wellcee' && lead.origin!=='回复'){
    const main=post.roomPhotos||[], fromReplies=[...new Set(post.replies.filter(r=>r.authorProof).flatMap(r=>r.roomPhotos||[]))].filter(f=>!main.includes(f));
    c.append(gallery({photos:main},'帖主正文 · 室内照片'),gallery({photos:fromReplies},'帖主回复 · 室内照片'));
    if(post.retainedPhotos)c.append(el('small',post.retainedPhotos+' 张配图沿用上次采集。','meta'));
    if(!main.length&&!fromReplies.length)c.append(el('small',post.roomPhotoError||(!post.photos?'此条旧记录尚未补采配图。':'暂未识别到帖主发布的室内照片。'),'meta'));
  }else if(lead.origin==='回复')c.append(gallery({photos:attached?.roomPhotos},'这条回复的室内照片'));
  else c.append(gallery(attached,'原帖配图'));
  const date=(lead.origin==='回复'?lead.date:post.date)||'发布时间未注明';
  c.append(el('div',[lead.loc.slice(0,3).join(' · '),lead.kind,date].filter(Boolean).join('　/　'),'meta'));
  const foot=el('div',null,'foot'), more=el('button'), link=el('a','查看原帖');
  link.href=post.url;link.target='_blank';link.rel='noreferrer';
  const toggle=()=>{
    const open=opened.has(key);
    const replyPhotos=post.replies.reduce((n,r)=>n+(r.roomPhotos?.length||0),0);
    more.textContent=open?'收起原文':'展开 '+post.replies.length+' 条回复及原文'+(replyPhotos?' · '+replyPhotos+' 张回复配图':'');
    if(post.source==='wellcee')more.textContent=open?'收起房源详情':'展开房源详情';
    more.setAttribute('aria-expanded',String(open));
    c.querySelector('.detail')?.remove();if(open)c.append(detail(post,lead));
  };
  more.onclick=()=>{if(opened.has(key))opened.delete(key);else opened.add(key);toggle()};
  foot.append(more);
  if(!post.photos || post.photoMisses || post.replies.some(r=>r.photoMisses)){
    const retry=el('button','补采配图');
    retry.onclick=async()=>{
      if(pending||state.job.busy)return;
      pending=true;notice='';status();
      try{await api('/api/collect',{sources:[post.source],urls:post.url,area:post.area||'昌平',limit:1});await refresh()}
      catch(e){notice=e.message}finally{pending=false;status()}
    };
    foot.append(retry);
  }
  foot.append(link);c.append(foot);
  const heading=el('div',null,'listing-heading'), copy=el('div',null,'listing-copy');
  const album=[...c.querySelectorAll(':scope > .gallery')].find(g=>g.querySelector('button'));
  if(album){
    album.classList.add('cover-album');
    // The cover opens the original gallery, retaining its source and full set of photos.
    album.append(el('span','实拍图','cover-badge'));
    heading.append(album);
  }
  copy.append(top,c.querySelector('h3'),c.querySelector('.station-info'),c.querySelector('.snippet'),c.querySelector('.listing-facts'));
  const rating=c.querySelector('.match-rating');
  if(rating)copy.querySelector('h3').after(rating);
  heading.append(copy);c.prepend(heading);
  toggle();return c;
}
function renderRows(){
  const data=rows();$('count').textContent=data.length;$('export').disabled=data.length===0;
  if(data.length){$('list').replaceChildren(...data.map(card));return}
  const empty=el('div',null,'empty');
  const noMatched=matched && matched.matches.length===0;
  empty.append(el('b',noMatched?'没有房源通过硬门槛':state.entries.length?'没有符合筛选条件的线索':'还没有采集到线索'));
  empty.append(el('span',noMatched?'已按当前条件核对本机房源。可放宽月租区间、通勤上限或居住条件后再试。':matched?'结果已被上方平台或关键词筛选隐藏，可切换筛选查看。':state.entries.length?'可调整关键词、来源或月租上限。':'填写目的地，点击「按需求匹配」开始抓取。'));
  $('list').replaceChildren(empty);
}
function status(){
  const busy=state.job.busy||pending;
  $('matchRun').disabled=busy;
  $('posterMatch').disabled=busy;
  $('matchRun').textContent=state.job.busy?(state.job.phase==='match'?'正在计算通勤…':'正在抓取房源…'):pending?'正在处理…':'按需求匹配';
  const lines=Object.entries(state.job.sources).map(([key,s])=>{
    const login=state.logins?.[key];
    const messages={waiting:'请在专用窗口完成登录，正在检测登录状态…',confirmed:'登录完成，请返回工作台，点击「按需求匹配」重试。',
      closed:'登录窗口已关闭，尚未确认登录。可重新打开检测，或直接重试匹配。',timeout:'登录检测已超时。可重新打开检测，或直接重试匹配。'};
    const line=el('p',names[key]+' · '+(messages[login]||s.message),s.error&&!login?'error':'');
    if(!busy && key!=='wellcee' && /要求登录|验证|打开登录/.test(s.message)){
      const button=el('button',login==='confirmed'?'重新打开登录':'打开'+names[key]+'登录','link');
      button.disabled=login==='waiting';
      button.onclick=async()=>{
        pending=true;notice='';status();
        try{await api('/api/login',{source:key});await refresh()}
        catch(e){notice=e.message}finally{pending=false;status()}
      };
      line.append(button);
    }
    return line;
  });
  if(state.job.scope){
    const {stations,districts}=state.job.scope;
    lines.unshift(el('p','本轮采集范围 · '+[districts.join('、'),stations.join('、')].filter(Boolean).join(' · ')));
  }
  if(notice)lines.push(el('p',notice));
  $('status').replaceChildren(...lines);
}
async function api(url,params){
  const res=await fetch(url,params?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(params)}:{});
  const json=await res.json();
  if(!res.ok)throw Error(json.error||'请求失败');return json;
}
api('/api/ranking-config').then(config=>{if(config?.presets)rankingConfig=config;updateWeightPreview()}).catch(()=>{});
function initFeaturedPhotos(){
  const frame=document.querySelector('.listing-feature');
  const slides=[...frame.querySelectorAll('.feature-slide')];
  if(slides.length<2)return;
  const controls=frame.querySelector('.feature-controls'), count=controls.querySelector('.feature-count');
  const play=controls.querySelector('.feature-play'), motion=matchMedia('(prefers-reduced-motion: reduce)');
  let current=0, paused=motion.matches, hovering=false, timeout;
  function schedule(){
    clearTimeout(timeout);
    if(!paused && !hovering && !document.hidden && !slides[current].matches(':focus')){
      timeout=setTimeout(()=>turn(1),6000);
    }
  }
  function turn(step){
    const hadFocus=slides[current]===document.activeElement;
    slides[current].hidden=true;
    current=(current+step+slides.length)%slides.length;
    slides[current].hidden=false;
    count.textContent=(current+1)+' / '+slides.length;
    if(hadFocus)slides[current].focus({preventScroll:true});
    schedule();
  }
  function setPaused(value){
    paused=value;
    const label=paused?'播放轮播':'暂停轮播';
    play.textContent=paused?'▶':'Ⅱ';
    play.setAttribute('aria-label',label);
    play.title=label;
    schedule();
  }
  controls.hidden=false;
  for(const button of controls.querySelectorAll('[data-turn]'))button.onclick=()=>turn(Number(button.dataset.turn));
  play.onclick=()=>setPaused(!paused);
  frame.addEventListener('keydown',event=>{
    if(!['ArrowLeft','ArrowRight'].includes(event.key))return;
    event.preventDefault();
    turn(event.key==='ArrowRight'?1:-1);
  });
  frame.addEventListener('pointerenter',event=>{if(event.pointerType==='mouse'){hovering=true;schedule()}});
  frame.addEventListener('pointerleave',()=>{hovering=false;schedule()});
  frame.addEventListener('focusin',schedule);
  frame.addEventListener('focusout',()=>queueMicrotask(schedule));
  document.addEventListener('visibilitychange',schedule);
  motion.addEventListener('change',()=>setPaused(motion.matches));
  let start=null;
  frame.addEventListener('touchstart',event=>{
    start=event.touches.length===1 && event.target.closest('.feature-slide')?event.touches[0]:null;
  },{passive:true});
  frame.addEventListener('touchcancel',()=>{start=null});
  frame.addEventListener('touchend',event=>{
    if(!start)return;
    const end=event.changedTouches[0], dx=end.clientX-start.clientX, dy=end.clientY-start.clientY;
    start=null;
    if(Math.abs(dx)<45 || Math.abs(dx)<Math.abs(dy)*1.5)return;
    event.preventDefault();
    turn(dx<0?1:-1);
  },{passive:false});
  setPaused(paused);
}
initFeaturedPhotos();

async function refresh(){
  const epoch=++refreshEpoch;
  clearTimeout(timer);
  try{
    const snapshot=await api('/api/state');
    if(epoch!==refreshEpoch)return;
    state=snapshot;
    const hash=JSON.stringify(state.entries);
    if(previous!==hash){if(previous && matched)resetMatch('房源已更新，请按当前需求重新匹配。');previous=hash;$('atlasCount').textContent='已保存 '+state.entries.length+' 篇房源原帖';renderRows()}
    const job=state.job;
    if(activeId && job.id===activeId && !job.busy && displayedId!==activeId){
      displayedId=activeId;
      if(job.result)showMatches(job.result);
      else if(job.error)resetMatch(job.error);
    }
    if(notice==='连接本机服务失败，正在重试。')notice='';
  }catch{notice='连接本机服务失败，正在重试。'}
  if(epoch!==refreshEpoch)return;
  status();timer=setTimeout(refresh,state.job.busy||Object.values(state.logins||{}).includes('waiting')?1500:6000);
}
for(const b of document.querySelectorAll('[data-source]'))b.onclick=()=>{
  source=b.dataset.source;document.querySelectorAll('[data-source]').forEach(t=>t.setAttribute('aria-pressed',String(t===b)));renderRows();
};
for(const id of ['search','budget','kind'])$(id).oninput=renderRows;
$('export').onclick=()=>{
  const grid=[['平台','原帖标题','线索来源','地点','租金下限','租金上限','租金原句','状态','线索文本','发布时间','原帖链接','已读取回复','采集时间','报价来源','附近地铁及距离','单程距离（米）','单程时间（分钟）','通勤计算方式','通勤目的地','供暖说明','匹配排名','匹配总分','通勤得分','月租得分','定位依据得分','报价依据得分','配图得分','信息时效得分']];
  for(const {post:p,lead:l,key,match} of rows()){const r=journeys?.[key];grid.push([names[p.source],p.title,l.origin,l.loc.join('、'),l.rent?.min,l.rent?.max,l.rentEvidence?.map(q=>q.quote).join('\n')||l.rent?.quote,l.status,l.text,l.origin==='回复'?l.date:p.date,p.url,p.replies.map(r=>r.text).join('\n'),p.seen,l.rentLabel||l.origin,stationsLabel(l),r?.meters,r?.minutes,r?routeLabel(r):'',r?$('dest').value:'',l.heatingNote,match?.rank,match?.score?.total,match?.score?.commute,match?.score?.rent,...['route','quote','photos','fresh'].map(k=>match?.score?.parts?.find(p=>p.key===k)?.points)]);}
  const cell=v=>{const s=String(v??'');return '"'+(/^[\s]*[=+@-]/.test(s)?"'":'')+s.replaceAll('"','""')+'"'};
  const blob=new Blob(['\uFEFF'+grid.map(r=>r.map(cell).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'});
  const url=URL.createObjectURL(blob),a=el('a');a.href=url;a.download='北京租房线索.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
};
const initialView=new URLSearchParams(location.search).get('view');
if(Object.hasOwn(names,initialView))document.querySelector('[data-source="'+initialView+'"]').click();
renderRows();refresh();

let mapSelection=null;
const demandIds=['dest','minutes','rentMin','rentMax','tenancy','gender','bath','mode','priority'];
const example={dest:'西二旗站',minutes:45,rentMin:2000,rentMax:5000,tenancy:'',gender:'',bath:'',mode:'local',priority:'balanced'};
function fillDemand(values){
  const source={...values};
  if(source.cap!=null && source.rentMax==null)source.rentMax=source.cap;
  mapSelection=source.mapSelection||(source.point?{point:source.point,label:source.dest,station:''}:null);
  if(mapSelection && (!Number.isFinite(mapSelection.point?.lat)||!Number.isFinite(mapSelection.point?.lng)))mapSelection=null;
  for(const id of demandIds)if(Object.hasOwn(source,id))$(id).value=source[id];
  if(mapSelection)setDestination(mapSelection,{restore:true});
  else showPickedPlace(null);
  modeHelp();updateWeightPreview();
}
let rankingConfig={presets:{balanced:{label:'综合优先',commute:45,rent:35},commute:{label:'通勤优先',commute:55,rent:25},budget:{label:'省钱优先',commute:30,rent:50}},noBudgetCommute:80,information:{route:6,quote:4,photos:5,fresh:5}};
function currentPreset(){
  const option=$('priority').selectedOptions[0] || $('priority').options[0];
  return rankingConfig.presets[option.value] || {label:option.textContent,commute:Number(option.dataset.commute),rent:Number(option.dataset.rent)};
}
function ruleParagraphs(hasBudget,priceFirst){
  const info=rankingConfig.information;
  return [el('p','先过硬门槛：只保留在租、未过期、位置可计算、通勤不超过上限的房源；月租区间、限女生、独卫、整租或合租必须能从原帖确认。资料不足的房源直接不返回，不会排到后面。'),
      el('p','通勤按单程用时占上限的比例计分。用掉上限的 0%、50%、80%、100% 时，分别得到该项的 100%、90%、70%、45%，中间连续计算。未填通勤上限时不做硬过滤，评分按配置的默认 60 分钟计算。'),
      el('p',hasBudget?'月租按报价上限占预算的比例计分。预算用到 70% 及以下得满分，用到 85% 得 85%，刚好用满得 55%，中间连续计算；区间报价取上限，供暖费等附加费用单列。':'未设预算时，80 分全部分给通勤；月租待确认的房源也可以入围。'),
      el('p','信息分共 20 分：定位依据 '+info.route+' 分，报价依据 '+info.quote+' 分，房源配图 '+info.photos+' 分，信息时效 '+info.fresh+' 分。每项只取一个档位，照片数量不重复加分。'),
      el('p','各项四舍五入到一位小数后相加，按总分从高到低排列。同分时'+(priceFirst?'先比月租，再比通勤':hasBudget?'先比通勤，再比月租':'只比通勤')+'；仍相同按固定房源编号排列。')];
}
function updateWeightPreview(){
  const preset=currentPreset();
  const cap=Number($('rentMax').value)>0;
  $('commuteWeight').textContent=(cap?preset.commute:rankingConfig.noBudgetCommute)+' 分';
  $('rentWeight').textContent=(cap?preset.rent:0)+' 分';
  $('previewRuleText').replaceChildren(...ruleParagraphs(cap,cap && $('priority').value==='budget'));
}
function saveDemand(){
  const values=Object.fromEntries(demandIds.map(id=>[id,$(id).value]));
  values.mapSelection=mapSelection;
  values.point=mapSelection && !mapSelection.station?mapSelection.point:null;
  try{localStorage.setItem('beijing-rent-demand',JSON.stringify(values))}catch{}
  return values;
}
function modeHelp(){
  $('chosenFilters').textContent=[$('tenancy').value,$('gender').value?'只看女生':'',$('bath').value?'独卫':'',$('mode').value==='amap'?'高德导航':''].filter(Boolean).join(' · ');
  const online=$('mode').value==='amap';
  $('keyField').hidden=!online;
  $('modeHelp').textContent=online?'高德将接收房源地址和目的地，返回公交与步行方案。Key 仅用于本次请求。':'按地铁路网估算到站时间，包含步行、候车和换乘。';
}
function resetMatch(message='',keepJourneys=false){
  activeId='';displayedId='';sessionStorage.removeItem('rent-match-job');if(!keepJourneys)journeys=null;
  matched=null;matchSeq++;
  status();
  $('resultTitle').textContent='房源线索';$('summary').textContent=message;$('summary').hidden=!message;
  $('clearMatch').hidden=true;
  if(typeof resetResultMap==='function')resetResultMap();
  renderRows();
}
try{fillDemand(JSON.parse(localStorage.getItem('beijing-rent-demand')||'{}'))}catch{modeHelp();updateWeightPreview()}
api('/api/stations').then(names=>$('stations').replaceChildren(...names.map(n=>{const o=el('option');o.value=n+'站';return o}))).catch(()=>{});
async function setDestination(selection,{restore=false}={}){
  if(!restore && mapSelection===selection)return;
  mapSelection=selection;
  const needsName=!selection.station && !selection.named;
  if(needsName)selection.label=coordinateLabel(selection.point);
  function paint(){
    $('dest').value=selection.label;
    showPickedPlace(selection);showDialogSelection(selection);saveDemand();
  }
  paint();
  if(!restore)resetMatch('已选定通勤目的地，点击「按需求匹配」查看房源。');
  if(!needsName)return;
  const {lat,lng}=selection.point;
  try{
    const result=await api('/api/place-name?'+new URLSearchParams({lat,lng}));
    if(mapSelection!==selection)return;
    selection.label=(result.label||coordinateLabel(selection.point)).slice(0,80);
    selection.basis=result.basis;
    selection.named=true;
  }catch{
    if(mapSelection!==selection)return;
    selection.basis='地名暂不可用，使用所选坐标';
  }
  paint();
}
$('posterMap').onclick=()=>$('openMap').click();
$('openMap').onclick=()=>openPlaceMap(mapSelection?.station?null:mapSelection?.point,$('dest').value,setDestination,mapSelection);
async function rerankMatches(){
  if(!matched || pending || state.job.busy)return;
  const values=saveDemand(), seq=++matchSeq;
  pending=true;notice='';status();
  try{
    const result=await api('/api/match',{dest:values.dest,point:values.point,minutes:values.minutes,rentMin:values.rentMin,rentMax:values.rentMax,kind:values.tenancy,
      female:values.gender==='female',bath:values.bath==='private',mode:values.mode,priority:values.priority,key:values.mode==='amap'?$('amapKey').value:''});
    if(seq!==matchSeq)return;
    activeId='';displayedId='';sessionStorage.removeItem('rent-match-job');
    showMatches(result);
  }catch(err){if(seq===matchSeq){resetMatch(err.message);notice=err.message}}
  finally{pending=false;status()}
}
$('demand').oninput=e=>{
  if(e.target===$('priority') || e.target===$('rentMin') || e.target===$('rentMax'))updateWeightPreview();
  if(e.target===$('dest')){mapSelection=null;showPickedPlace(null)}
  saveDemand();modeHelp();
  if(e.target===$('priority') && matched && !pending && !state.job.busy && $('mode').value==='local'){
    void rerankMatches();return;
  }
  resetMatch('条件已更改，点击「按需求匹配」更新结果。');
};
$('example').onclick=()=>{fillDemand(example);saveDemand();resetMatch('已填入西二旗示例，点击「按需求匹配」查看结果。')};
$('clearMatch').onclick=()=>resetMatch('',true);
$('demand').onsubmit=async e=>{
  e.preventDefault();
  if(pending||state.job.busy)return;
  const values=saveDemand();
  if(!String(values.dest||'').trim()){resetMatch('先填写通勤目的地，或点「地图选点」选一个北京地点。');$('summary').hidden=false;return}
  resetMatch('正在抓取北京房源，完成后按匹配分排序。');
  const seq=matchSeq;
  pending=true;notice='';status();
  try{
    const started=await api('/api/collect-match',{dest:values.dest,point:values.point,minutes:values.minutes,rentMin:values.rentMin,rentMax:values.rentMax,kind:values.tenancy,
      female:values.gender==='female',bath:values.bath==='private',mode:values.mode,priority:values.priority,key:values.mode==='amap'?$('amapKey').value:''});
    if(seq===matchSeq){
      activeId=started.id;sessionStorage.setItem('rent-match-job',activeId);
    }
    await refresh();
  }catch(err){if(seq===matchSeq){resetMatch(err.message);notice=err.message}}
  finally{pending=false;status()}
};
function showMatches(result){
    $('budget').value='';$('search').value='';$('kind').value='';document.querySelector('[data-source="all"]').click();
    matched=result;journeys=result.journeys;
    $('summary').hidden=false;
    const s=result.stats;
    $('resultTitle').textContent='通勤匹配';
    const p=result.policy;
    const budget=result.rentMax
      ?(result.rentMin?('月租 '+Number(result.rentMin).toLocaleString('zh-CN')+'–'+Number(result.rentMax).toLocaleString('zh-CN')+' 元'):('月租最高 '+Number(result.rentMax).toLocaleString('zh-CN')+' 元'))
      :(result.rentMin?('月租最低 '+Number(result.rentMin).toLocaleString('zh-CN')+' 元，未设上限'):'未设月租上限');
    const commute=result.limit?('通勤上限 '+result.limit+' 分钟'):'未设通勤上限';
    const rule=p.label+' · 通勤 '+p.commuteMax+' 分'+(result.rentMax?'，月租 '+p.rentMax+' 分':'，月租 0 分')+'，定位依据 6 分，报价依据 4 分，房源配图 5 分，信息时效 5 分。';
    $('summary').textContent='到'+result.dest+' · '+commute+' · '+budget+' · 已核对本机 '+s.total+' 条线索，其中 '+result.matches.length+' 条通过硬门槛并入围。'+rule
      +[s.policy&&s.policy+' 条条件不符或原帖依据不足',s.other&&s.other+' 条原文标为已租求租',s.stale&&s.stale+' 条超过时效',s.unknownRoute&&s.unknownRoute+' 条缺少可确认路线',s.overTime&&s.overTime+' 条超时',s.duplicates&&s.duplicates+' 条跨平台重复已合并'].filter(Boolean).join('，');
    const rules=el('details');
    rules.append(el('summary','评分、硬门槛和同分规则'),...ruleParagraphs(Boolean(result.rentMax),p.priceFirst));
    $('summary').append(rules);
    $('clearMatch').hidden=false;
    if(typeof renderResultMap==='function')renderResultMap(result);
    renderRows();
    $('summary').scrollIntoView({block:'center'});
}

const paneQuery=matchMedia('(max-width: 900px)');
function setWorkbenchPane(pane){
  const mapMode=pane==='map';
  $('listings')?.classList.toggle('map-mode',mapMode);
  document.body.classList.toggle('map-sheet-open',mapMode);
  for(const button of document.querySelectorAll('[data-pane]'))
    button.setAttribute('aria-pressed',String((button.dataset.pane==='map')===mapMode));
  if(!mapMode)return;
  const invalidate=()=>window.__znzMap?.invalidateSize();
  requestAnimationFrame(invalidate);
  setTimeout(invalidate,120);
}
for(const button of document.querySelectorAll('[data-pane]'))button.onclick=()=>setWorkbenchPane(button.dataset.pane);
paneQuery.addEventListener('change',event=>{if(!event.matches)setWorkbenchPane('list')});
document.addEventListener('keydown',event=>{
  if(event.key==='Escape' && $('listings')?.classList.contains('map-mode') && !$('mapDialog')?.open)setWorkbenchPane('list');
});
function showSplash(){
  const splash=$('splash');
  if(!splash)return;
  const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
  if(reduced){splash.remove();return}
  try{if(sessionStorage.getItem('rent-splash')){splash.remove();return}sessionStorage.setItem('rent-splash','1')}catch{}
  const connection=navigator.connection||navigator.mozConnection||navigator.webkitConnection;
  const lowPower=(navigator.hardwareConcurrency>0 && navigator.hardwareConcurrency<=4)
    ||(navigator.deviceMemory>0 && navigator.deviceMemory<=4)
    ||Boolean(connection?.saveData);
  if(lowPower)splash.classList.add('splash-quiet');
  let done=false;
  const finish=()=>{
    if(done)return;done=true;
    splash.style.pointerEvents='none';
    splash.classList.add('is-leaving');
    setTimeout(()=>splash.remove(),lowPower?200:320);
  };
  $('splashSkip')?.addEventListener('click',finish,{once:true});
  setTimeout(finish,lowPower?1000:2200);
}
showSplash();
