const zone='Asia/Shanghai';
const dayFormat=new Intl.DateTimeFormat('en-CA',{timeZone:zone,year:'numeric',month:'2-digit',day:'2-digit'});
const dateFormat=new Intl.DateTimeFormat('zh-CN',{timeZone:zone,year:'numeric',month:'long',day:'numeric',weekday:'long'});
const hourFormat=new Intl.DateTimeFormat('zh-CN',{timeZone:zone,hour:'2-digit',minute:'2-digit',hourCycle:'h23'});
const dayOf=time=>dayFormat.format(time);
const safe=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const numbered=n=>String(n).padStart(2,'0');

export function eveningPost({sample,marks,missions,chapters,topics,now=Date.now()}){
  const cityDay=dayOf(now),chapterNames=new Map(chapters.map(c=>[c.id,c.title]));
  const entries=new Map(missions.map(m=>['mission/'+m.id,{name:m.title,kind:m.type,section:chapterNames.get(m.chapter),note:m.note,mission:m}]));
  for(const topic of topics)for(const a of topic.articles)entries.set('guide/'+a.id,{name:a.title,kind:'清单',section:topic.name,note:topic.intro});
  if(sample){
    const midnight=Date.parse(cityDay+'T00:00:00+08:00');
    marks=[['mission/m2',17,8],['guide/find-clothing',18,24],['mission/m10',19,36]].map(([item,h,m])=>({item,checked:true,stamp:String(midnight+(h*60+m)*60000)+'-sample'}));
  }
  const checked=marks.filter(r=>r.checked&&entries.has(r.item));
  const completed=new Set(checked.filter(r=>r.item.startsWith('mission/')).map(r=>r.item.slice(8)));
  const today=checked.map(r=>({...entries.get(r.item),time:Number(r.stamp.split('-')[0])}))
    .filter(r=>r.time>0&&dayOf(r.time)===cityDay).sort((a,b)=>b.time-a.time);
  const latest=today.find(r=>r.mission)||today[0];
  const newIds=new Set(today.filter(r=>r.mission).map(r=>r.mission.id));
  const available=missions.filter(m=>m.type==='支线'&&!completed.has(m.id)&&m.requires.length&&m.requires.every(id=>completed.has(id))&&!(m.cutoff&&completed.has(m.cutoff)));
  const unlocked=available.filter(m=>m.requires.some(id=>newIds.has(id)));
  const next=unlocked[0]||available[0];
  const nM=today.filter(r=>r.mission).length,nG=today.length-nM;
  const headline=latest?(latest.mission?'「'+latest.name+'」收官':'清单打勾：'+latest.name):'今天的头条，等你来写';
  const lead=latest?(latest.mission?latest.note:'今天勾选了「'+latest.section+'」中的一项。'):'在章节攻略或玩法清单中勾选今天完成的事项，再回来读自己的晚报。';
  const photo=latest?.mission?'/hero.webp':'/islands.webp';
  const photoCaption=latest?.mission?'杰森与露西娅':'莱昂尼达群岛';
  const log=today.slice(0,5);
  const edition=sample?'样刊 · 示例进度':'个人游玩版';
  const logRows=log.map(r=>'<li><time>'+hourFormat.format(r.time)+'</time><span>'+safe(r.name)+'</span><small>'+safe(r.kind)+'</small></li>').join('');
  const issue='<article id="evening-issue" class="evening-issue" data-day="'+cityDay+'" data-sample="'+Boolean(sample)+'" aria-label="罪城晚报'+edition+'">'+
    '<div class="paper-mast"><div class="paper-brand"><span class="paper-english">VICE CITY EVENING POST</span><h1>罪城晚报</h1></div><div class="paper-imprint"><b>晚</b><span>JACKCUI<br>FIELD GUIDE</span></div></div>'+
    '<div class="paper-dateline"><time>'+safe(dateFormat.format(now))+'</time><b>'+edition+'</b></div>'+
    '<div class="paper-columns"><section class="paper-lead"><h2 class="paper-kicker">今日头条</h2><h3>'+safe(headline)+'</h3><p class="paper-deck">'+safe(lead)+'</p>'+
    '<figure><img alt="'+photoCaption+'，Rockstar Games 官方配图" src="'+photo+'"><figcaption>'+photoCaption+' <span>配图 / Rockstar Games</span></figcaption></figure></section>'+
    '<aside class="paper-aside"><section><h2 class="paper-kicker">进度简报</h2><div class="paper-counts"><div><b>'+numbered(nM)+'</b><span>今日任务</span></div><div><b>'+numbered(nG)+'</b><span>玩法清单</span></div></div></section>'+
    '<section><h2 class="paper-kicker">支线快讯</h2>'+(unlocked.length?'<p class="paper-side-lead">'+unlocked.length+' 条支线可跟进</p><ul>'+unlocked.slice(0,3).map(m=>'<li>'+safe(m.title)+'</li>').join('')+'</ul>'+(unlocked.length>3?'<small>另有 '+(unlocked.length-3)+' 条，详见我的进度</small>':''):'<p>今天还没有由已勾选任务新解锁的支线。</p>')+'</section>'+
    '<section class="paper-next"><h2 class="paper-kicker">下次接着玩</h2><strong>'+safe(next?next.title:'回到章节任务簿')+'</strong><p>'+safe(next?chapterNames.get(next.chapter)+' · 可跟进支线':'选一个正在做的任务，完成后勾选。')+'</p></section></aside></div>'+
    '<section class="paper-diary"><div class="paper-diary-head"><h2>今日手记</h2><small>'+ (today.length>5?'最近 5 项 / 共 '+today.length+' 项':'共 '+today.length+' 项')+'</small></div>'+(log.length?'<ol>'+logRows+'</ol>':'<p>本期尚无带日期的完成记录。</p>')+'</section>'+
    '<div class="paper-colophon"><b>莱昂尼达手册</b><span>'+ (sample?'样刊采用示例勾选，仅供预览':'根据个人勾选记录排印 · 北京时间')+'</span></div></article>';
  return '<div class="paper-page"><div class="paper-toolbar"><a href="#progress" class="paper-back">‹ 我的进度</a><div class="paper-editions" aria-label="选择报纸版本"><a href="#paper" '+(!sample?'aria-current="page"':'')+'>我的晚报</a><a href="#paper/sample" '+(sample?'aria-current="page"':'')+'>预览样刊</a></div><button class="btn primary" data-save-paper>保存长图</button></div>'+issue+
    '<div class="paper-foot-actions"><a href="#chapters">去章节攻略 ↗</a>'+(next&&!sample?'<button data-detail="'+safe(next.id)+'">查看「'+safe(next.title)+'」攻略 ↗</button>':'')+'</div></div>';
}

let library;
function getRenderer(){
  if(!library)library=new Promise((resolve,reject)=>{
    const script=document.createElement('script');script.src='/html2canvas.min.js';
    script.onload=()=>resolve(window.html2canvas);script.onerror=()=>{library=null;script.remove();reject(Error('load'))};
    document.head.append(script);
  });
  return library;
}
export async function saveEveningPost(button){
  if(button.disabled)return;
  const issue=document.getElementById('evening-issue');
  if(!issue)return;
  button.disabled=true;button.textContent='正在排印…';
  try{
    const render=await getRenderer();
    await Promise.all([...issue.querySelectorAll('img')].map(img=>img.decode()));
    if(document.fonts)await document.fonts.ready;
    const scale=Math.min(3,1440/issue.getBoundingClientRect().width);
    const canvas=await render(issue,{scale,backgroundColor:'#f4efdf',logging:false,allowTaint:false,
      ignoreElements:e=>e.tagName==='SCRIPT'});
    const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));if(!blob)throw Error('export');
    const url=URL.createObjectURL(blob),a=document.createElement('a');
    a.href=url;a.download='罪城晚报-'+issue.dataset.day+(issue.dataset.sample==='true'?'‑样刊':'')+'.png';
    document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),60000);
  }finally{button.disabled=false;button.textContent='保存长图'}
}
