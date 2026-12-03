import {request} from 'playwright-core';
import {parse} from 'node-html-parser';
import {setTimeout as delay} from 'node:timers/promises';
import {cachePhotos} from './photos.mjs';
import {clean,seeksHome} from './model.mjs';

const origin='https://www.wellcee.com';
const listURL=origin+'/cn/rent-apartment/beijing/list';
export function wellceeURL(raw){
  const url=new URL(raw,origin);
  if(url.origin!==origin || url.username || url.password || !/^\/cn\/rent-apartment\/\d+\/?$/.test(url.pathname))throw Error('请使用 Wellcee 中文房源详情页链接。');
  return origin+url.pathname.replace(/\/$/,'');
}
async function documentAt(client,url){
  const res=await client.get(url,{timeout:16000,maxRedirects:0});
  try{
    if(res.status()!==200)throw Error('Wellcee 返回 HTTP '+res.status());
    return parse(await res.text(),{blockTextElements:{script:true,style:false,pre:true}});
  }finally{await res.dispose()}
}
function listing(doc,url){
  const spans=doc.querySelectorAll('span');
  const rate=spans.map(s=>s.text.trim()).find(t=>/^[\d,]+(?:\.\d+)?\s*RMB\s*\/\s*月$/.test(t));
  if(!rate)throw Error('详情页未显示可识别的公开月租。');
  const rent=Number.parseFloat(rate.replaceAll(',',''));
  const fields={};
  for(const s of spans){
    const key=s.text.trim();
    if(['押金','类型','房间','楼层','面积','地铁'].includes(key))fields[key]=s.nextElementSibling?.text.trim()||'';
  }
  const headings=doc.querySelectorAll('h2');
  const section=k=>headings.find(h=>h.text.trim()===k)?.nextElementSibling?.text.trim()||'';
  const images=doc.querySelectorAll('img[src]').filter(img=>
    /^北京\s+\S+\s*[|｜].+_\d+$/.test(img.getAttribute('alt')||'') ||
    (img.parentNode?.classList?.contains('overflow-hidden') && img.parentNode.parentNode?.classList?.contains('cursor-pointer') &&
     /^https:\/\/(?:hv|hp)\.wellcee\.com\//.test(img.getAttribute('src'))));
  const location=clean(section('地图')||images[0]?.getAttribute('alt')?.replace(/_\d+$/,'').replace(/[|｜]/,' ')||'');
  let schema={};
  for(const script of doc.querySelectorAll('script[type="application/ld+json"]')){
    try{const item=JSON.parse(script.rawText);if(item.address?.streetAddress){schema=item;break}}catch{}
  }
  if(schema.address?.addressLocality!=='北京' && !/^北京\s+/.test(location))throw Error('无法确认房源位于北京。');
  const district=schema.address?.addressRegion||location.split(/\s+/)[1]||'';
  const address=schema.address?.streetAddress||location.split(/\s+/).slice(2).join(' ');
  const lat=Number(schema.geo?.latitude),lng=Number(schema.geo?.longitude);
  const geo=lat>39 && lat<42 && lng>115 && lng<118?{lat,lng}:null;
  const tags=doc.querySelectorAll('div').filter(n=>n.classList.contains('bg-[#eef9f9]') && n.text.trim().length<20).map(n=>n.text.trim());
  const title=[address||'北京'+district,fields['类型'],fields['面积']].filter(Boolean).join(' · ');
  const info=Object.entries(fields).filter(([,v])=>v).map(([k,v])=>k+' '+v);
  const body=clean([location,'月租 '+rate,...info,tags.join(' · '),section('描述')].filter(Boolean).join('\n'));
  return {id:'wellcee:'+url.split('/').at(-1),source:'wellcee',url,area:district,address:'北京'+district+address,geo,title,body,date:schema.datePosted||'',seen:new Date().toISOString(),replies:[],
    photoCandidates:images.map(img=>img.getAttribute('src')).filter(Boolean),
    leads:[{origin:'正文',text:body,loc:[district,address].filter(Boolean),kind:fields['类型']||'',status:'出租线索',rent:{min:rent,max:rent,quote:rate}}]};
}
// Wellcee publishes the district names and IDs in the filter data embedded in its public list.
export function districtPages(doc,names){
  const script=doc.querySelector('script#__NUXT_DATA__');
  if(!script)return [];
  let table;
  try{table=JSON.parse(script.rawText)}catch{return []}
  if(!Array.isArray(table))return [];
  const index=table.find(row=>row && typeof row==='object' && Object.keys(row).some(k=>k.startsWith('house-filter-type:')));
  const key=Object.keys(index||{}).find(k=>k.startsWith('house-filter-type:'));
  if(!key)return [];
  const filter=table[table[index[key]]?.data];
  const rows=table[filter?.district];
  if(!Array.isArray(rows))return [];
  const wanted=new Set(names.map(n=>n.replace(/区$/,'')));
  return rows.flatMap(i=>{
    const row=table[i],name=table[row?.name],id=table[row?.id];
    if(typeof name!=='string' || !wanted.has(name.replace(/区$/,'')) || !/^\d+$/.test(id))return [];
    return [listURL+'?districtIds='+id];
  });
}
export async function collectWellcee(options,dir,progress,save,hideUpdatedPost){
  let client,read=0,added=0,updated=0,photos=0,skipped=0,misses=0,issue='',notice='';
  try{
    client=await request.newContext();
    progress('读取 Wellcee 北京公开房源列表…');
    let urls=options.direct.wellcee;
    if(!urls.length){
      const city=await documentAt(client,listURL);
      const districts=options.districts || (options.area==='北京'?[]:[options.area]);
      const pages=districtPages(city,districts);
      const docs=[];
      for(const url of pages)docs.push(await documentAt(client,url));
      if(!docs.length){
        docs.push(city);
        if(districts.length)notice='平台未提供对应区入口，已使用北京全市列表。';
      }
      const cards=docs.flatMap(doc=>doc.querySelectorAll('a[href]').filter(a=>/^\/cn\/rent-apartment\/\d+\/?$/.test(a.getAttribute('href'))));
      const score=a=>{
        const cost=a.text.match(/([\d,]+)\s*RMB\s*\/\s*月/i);
        const inBudget=cost && (!options.cap||Number(cost[1].replaceAll(',',''))<=options.cap);
        const id='wellcee:'+a.getAttribute('href').split('/').filter(Boolean).at(-1);
        return (options.stations?.some(s=>a.text.includes(s))?8:0)+(inBudget?4:0)+(options.lastSeen && !options.lastSeen(id)?2:0);
      };
      if(options.lastSeen)cards.sort((a,b)=>score(b)-score(a));
      urls=[...new Set(cards.map(a=>wellceeURL(a.getAttribute('href'))))];
    }
    urls=urls.slice(0,options.limit);
    if(!urls.length)throw Error('公开列表未返回可读取的房源链接。');
    for(const [i,url] of urls.entries()){
      progress('读取北京房源及照片 '+(i+1)+' / '+urls.length+'…');
      let post;
      try{post=listing(await documentAt(client,url),url)}
      catch(e){
        if(/HTTP (401|403|429)/.test(e.message))throw e;
        skipped++;issue=e.message.split('\n')[0];continue;
      }
      read++;
      if(seeksHome(post.title,post.body)){hideUpdatedPost?.(post);continue}
      await cachePhotos(post,client,new Map(),dir);
      photos+=post.photos.length;misses+=post.photoMisses;
      if(save(post))added++;else updated++;
      if(i+1<urls.length)await delay(350);
    }
  }catch(e){issue=e.message.split('\n')[0]}finally{await client?.dispose()}
  return {read,added,updated,photos,skipped,error:!!issue,message:
    '新增 '+added+' 套，刷新已有 '+updated+' 套，本轮读取 '+photos+' 张照片。'+
    notice+(misses?' 有 '+misses+' 张照片未能读取。':'')+(issue?' '+(skipped?'跳过 '+skipped+' 套。':'')+issue:'')};
}
