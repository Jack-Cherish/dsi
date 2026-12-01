const guideIndexes=[
  {url:'https://www.3dmgame.com/games/gta6/',label:'3DM'},
  ...['gl','gl_2','gl_3','gl_4','gl_11','gl_12'].map(page=>({url:'https://www.3dmgame.com/games/gta6/'+page+'/',label:'3DM'})),
  {url:'https://www.gamersky.com/handbook/Special/gta6/',label:'游民星空'}
];
function indexText(s){return s.replace(/<[^>]+>/g,'').replace(/&nbsp;|&#160;/gi,' ').replace(/&amp;/gi,'&').replace(/&quot;/gi,'"').replace(/\s+/g,' ').trim()}
export async function fetchGuideIndex(index){
  const response=await fetch(index.url,{signal:AbortSignal.timeout(5000)});
  if(!response.ok)throw Error('Index HTTP '+response.status);
  const html=await response.text();
  const rows=new Map(),origin=new URL(index.url);
  for(const a of html.matchAll(/<a\b([^>]*?)>([\s\S]*?)<\/a\s*>/gi)){
    const href=a[1].match(/\bhref\s*=\s*["']([^"']+)["']/i)?.[1];
    if(!href)continue;
    let u;try{u=new URL(href,origin)}catch{continue}
    if(u.hostname!==origin.hostname||!/^\/(?:gl\/\d+(?:_\d+)?\.html|handbook\/\d{6}\/\d+(?:_\d+)?\.shtml)$/.test(u.pathname))continue;
    const title=indexText(a[1].match(/\btitle\s*=\s*["']([^"']+)["']/i)?.[1]||a[2]);
    if(title.length<4||title.length>160)continue;
    const link='https://'+u.hostname+u.pathname;
    if(!rows.has(link))rows.set(link,{title,url:link,source:index.label,summary:''});
  }
  if(!rows.size)throw Error('No published guides');
  return [...rows.values()];
}
export async function fetchGuidePages(){return Promise.all(guideIndexes.map(async index=>{
  try{return {url:index.url,rows:await fetchGuideIndex(index),at:Date.now()}}catch{return null}
}))}
const indexAge=4*3600000;
let activeGuideRefresh,indexMemory;
async function cloudIndex(bucket,ctx){
  if(indexMemory&&Date.now()-indexMemory.at<indexAge)return indexMemory.pages;
  let previous=indexMemory;
  if(!previous&&bucket){
    try{const entry=await bucket.get('guide-web-index-v1');if(entry)previous=await entry.json()}catch{}
  }
  if(!previous)previous={at:0,pages:JSON.parse(assets['/guide-index.json'].body)};
  indexMemory=previous;
  if(Date.now()-previous.at>=indexAge&&!activeGuideRefresh){
    activeGuideRefresh=(async()=>{
      const updates=await fetchGuidePages();
      const byPage=new Map(previous.pages.map(p=>[p.url,p]));
      for(const page of updates)if(page)byPage.set(page.url,page);
      const fresh=updates.some(Boolean);
      indexMemory={at:fresh?Date.now():Date.now()-indexAge+60000,pages:[...byPage.values()]};
      if(fresh&&bucket)await bucket.put('guide-web-index-v1',JSON.stringify(indexMemory));
    })().catch(()=>{}).finally(()=>{activeGuideRefresh=null});
    if(ctx?.waitUntil)ctx.waitUntil(activeGuideRefresh);
  }
  return previous.pages;
}
function rankGuides(q,pages){
  const term=q.toLowerCase().replace(/grand theft auto (?:6|vi)|gta\s*(?:6|vi)|攻略|怎么|如何|有哪些|哪里|方法|[？?]/gi,' ').trim();
  const terms=new Set(term?[term]:[]);
  for(const part of new Intl.Segmenter('zh',{granularity:'word'}).segment(term))
    if(part.isWordLike&&part.segment.length>1)terms.add(part.segment);
  const groups=[['买车','购车','载具','注册车','车库','座驾'],['赚钱','挣钱','致富','刷钱','赚钱方法','现金'],
    ['穿搭','服装','服饰','衣服','造型'],['支线','可选任务','可错过'],['第一章','第1章']];
  for(const group of groups)if(group.some(x=>term.includes(x)))for(const w of group)terms.add(w);
  const unique=new Map();
  for(const page of pages)for(const row of page.rows){
    const title=row.title.toLowerCase();
    const score=[...terms].reduce((sum,w)=>sum+(title.includes(w)?(w===term?15:2):0),0);
    if(score&&!unique.has(row.url))unique.set(row.url,{score,row});
  }
  return [...unique.values()].sort((a,b)=>b.score-a.score).slice(0,8).map(x=>({...x.row,channel:'攻略索引'}));
}
async function searchPublisher(q){
  const url=new URL('https://so.gamersky.com/');
  url.searchParams.set('s',(/gta/i.test(q)?'':'GTA6 ')+q);
  const res=await fetch(url,{signal:AbortSignal.timeout(3000)});
  if(!res.ok)return [];
  const html=await res.text(),rows=[],seen=new Set();
  for(const li of html.matchAll(/<div\b[^>]*class=["']tit["'][^>]*>([\s\S]*?)<\/div>/gi)){
    const hit=li[1].match(/<a\b[^>]*href=["'](https?:\/\/www\.gamersky\.com\/handbook\/\d{6}\/\d+(?:_\d+)?\.shtml)["'][^>]*>([\s\S]*?)<\/a>/i);
    if(!hit||seen.has(hit[1]))continue;
    const title=indexText(hit[2]);if(!/GTA\s*(6|VI)|侠盗猎车/i.test(title))continue;
    seen.add(hit[1]);rows.push({title,url:hit[1].replace(/^http:/,'https:'),source:'游民星空',channel:'实时检索',summary:''});
    if(rows.length===6)break;
  }
  return rows;
}
async function searchFromCloud(request,bucket,ctx){
  const q=(new URL(request.url).searchParams.get('q')||'').trim();
  if(!q||q.length>120)return searchGuideWeb(request);
  const pages=await cloudIndex(bucket,ctx),indexed=rankGuides(q,pages);
  const live=searchGuideWeb(request).then(r=>r.json()).catch(()=>null);
  const publisher=searchPublisher(q).catch(()=>[]);
  const [finished,published]=await Promise.all([indexed.length?Promise.race([live,new Promise(resolve=>setTimeout(()=>resolve(null),2500))]):live,publisher]);
  if(!finished&&ctx?.waitUntil)ctx.waitUntil(live);
  const rows=[...published],seen=new Set(rows.map(x=>x.url));
  for(const x of indexed)if(!seen.has(x.url)){rows.push(x);seen.add(x.url)}
  for(const x of finished?.items||[])if(!seen.has(x.url)){rows.push({...x,channel:finished.provider});seen.add(x.url)}
  return Response.json({query:finished?.query||'GTA6 '+q+' 攻略',provider:'云端检索',available:!!(finished?.available||rows.length),
    items:rows.slice(0,16)},{headers:{'Cache-Control':'no-store'}});
}
