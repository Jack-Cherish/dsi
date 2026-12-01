// Look up public result pages on submission; only original article URLs are returned.
const webSearchMemo=new Map();
async function searchGuideWeb(request){
  const q=(new URL(request.url).searchParams.get('q')||'').trim().replace(/\s+/g,' ');
  if(!q||q.length>120)return Response.json({error:'请输入 1 到 120 个字。'},{status:400});
  const key=q.toLowerCase(),hit=webSearchMemo.get(key);
  if(hit&&Date.now()-hit.at<180000)return Response.json(hit.data);
  const query=(/gta\s*[- ]?(?:6|vi)\b|grand theft auto (?:vi|6)|侠盗猎车(?:手)?[六6]/i.test(q)?'':'GTA6 ')+q+(/攻略|指南|walkthrough|guide/i.test(q)?'':' 攻略');
  const items=[],seen=new Set();
  function add(title,rawUrl,summary,publisher){
    let u;try{u=new URL(plainText(rawUrl))}catch{return}
    if(!['http:','https:'].includes(u.protocol)||u.username||u.password||!u.hostname.includes('.'))return;
    if(/(^|\.)(so\.com|bing\.com|douyin\.com|bilibili\.com|youtube\.com|youtu\.be)$/.test(u.hostname))return;
    u.hash='';const addr=u.href;
    const name=plainText(title),description=plainText(summary);
    if(!name||seen.has(addr)||!/(?:gta[\s:-]*(?:6|vi)\b|grand theft auto\s*(?:vi|6)|俠盜獵車手|侠盗猎车|侠盗飞车|給他愛[6六])/i.test(name+' '+description+' '+addr))return;
    seen.add(addr);items.push({title:name,url:addr,source:publisher||u.hostname.replace(/^www\./,''),summary:description.slice(0,145)});
  }
  let provider='360 搜索',available=false;
  try{
    const url=new URL('https://www.so.com/s');url.searchParams.set('q',query);
    const res=await fetch(url,{signal:AbortSignal.timeout(5500)});
    if(res.ok){
      const html=await res.text();
      available=/data-result-pos=|class=["']res-list|没有找到/.test(html);
      for(const li of html.matchAll(/<li\b[^>]*class=["'][^"']*\bres-list\b[^"']*["'][^>]*>([\s\S]*?)<\/li>/gi)){
        const a=li[1].match(/<h3\b[^>]*>\s*<a\b([^>]*)>([\s\S]*?)<\/a>/i);
        const href=a?.[1].match(/\bdata-mdurl=["']([^"']+)["']/i)?.[1];
        if(!href)continue;
        const snippet=li[1].match(/<span\b[^>]*data-result-summary[^>]*>([\s\S]*?)<\/span>/i);
        add(a[2],href,snippet?.[1]||'');
        if(items.length>=10)break;
      }
    }
  }catch{}
  if(!items.length){
    provider='Google 新闻';
    try{
      const url=new URL('https://news.google.com/rss/search');
      url.search=new URLSearchParams({q:query,hl:'zh-CN',gl:'CN',ceid:'CN:zh-Hans'});
      const res=await fetch(url,{signal:AbortSignal.timeout(6000)});
      if(res.ok){
        const xml=await res.text();if(/<rss\b/i.test(xml))available=true;
        for(const m of xml.matchAll(/<item>([\s\S]*?)<\/item>/gi)){
          const field=tag=>m[1].match(new RegExp('<'+tag+'(?:\\s[^>]*)?>([\\s\\S]*?)</'+tag+'>','i'))?.[1]||'';
          const publisher=plainText(field('source'));
          const href=field('link');
          if(!href.startsWith('https://news.google.com/')||/bilibili|哔哩哔哩|抖音|YouTube/i.test(publisher))continue;
          add(field('title'),href,'',publisher);
          if(items.length>=10)break;
        }
      }
    }catch{}
  }
  if(!items.length){
    provider='必应';
    try{
      const url=new URL('https://www.bing.com/search');url.searchParams.set('format','rss');url.searchParams.set('q',query);
      const res=await fetch(url,{signal:AbortSignal.timeout(5000)});
      if(res.ok){
        const xml=await res.text();
        if(/<rss\b/i.test(xml))available=true;
        for(const m of xml.matchAll(/<item>([\s\S]*?)<\/item>/gi)){
          const field=tag=>m[1].match(new RegExp('<'+tag+'>([\\s\\S]*?)</'+tag+'>','i'))?.[1]||'';
          add(field('title'),field('link'),field('description'));
          if(items.length>=10)break;
        }
      }
    }catch{}
  }
  if(provider==='必应'){
    const subject=q.toLowerCase().replace(/gta\s*(?:6|vi)|攻略|指南|怎么|如何|哪些|游戏|侠盗猎车手/gi,' ');
    const words=Array.from(new Intl.Segmenter('zh',{granularity:'word'}).segment(subject))
      .filter(x=>x.isWordLike&&x.segment.length>=2).map(x=>x.segment);
    if(subject.trim().length>=2)words.push(subject.trim());
    if(words.length)for(let i=items.length-1;i>=0;i--){
      const text=(items[i].title+' '+items[i].summary).toLowerCase().replace(/侠盗猎车手|侠盗猎车/g,'');
      if(!words.some(word=>text.includes(word)))items.splice(i,1);
    }
  }
  const data={query,provider,items,available};
  if(items.length){
    if(webSearchMemo.size>=128)webSearchMemo.delete(webSearchMemo.keys().next().value);
    webSearchMemo.set(key,{at:Date.now(),data});
  }
  return Response.json(data,{headers:{'Cache-Control':'no-store'}});
}
