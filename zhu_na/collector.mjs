import {chromium} from 'playwright-core';
import path from 'node:path';
import {assemble,terms,seeksHome} from './model.mjs';
import {findPhotoCandidates,cachePhotos,photoURL} from './photos.mjs';
import {wellceeURL} from './wellcee.mjs';
import {identifyRooms} from './room-photos.mjs';
import {watchLogin} from './login-check.mjs';

export const groupURL='https://www.douban.com/group/35417/';
const home={xhs:'https://www.xiaohongshu.com/explore',douban:'https://www.douban.com/group/35417/'};
const sessions=new Map();
export class Gate extends Error {}
function validate(raw,source,kind) {
  const u=new URL(raw);
  const host=source==='xhs'?'www.xiaohongshu.com':'www.douban.com';
  const route=source==='xhs'?/^\/(?:explore|search_result)\/[a-f0-9]{16,32}\/?$/i:
    kind==='group'?/^\/group\/(?!topic\/)[\w-]+\/(?:discussion\/?)?$/:/^\/group\/topic\/\d+\/?$/;
  if(u.origin!=='https://'+host || u.username || u.password || !route.test(u.pathname))
    throw new Error('请输入对应平台的完整网页链接。');
  u.hash='';
  return u.href;
}
export function parseOptions(data) {
  const area=String(data.area??'北京').trim() || '北京';
  if(area.length>30) throw Error('地点最多 30 个字。');
  const sources=['douban','xhs','wellcee'].filter(k=>data.sources?.includes(k));
  if(!sources.length) throw Error('请选择至少一个平台。');
  const group=sources.includes('douban')?validate(data.group || groupURL,'douban','group'):groupURL;
  const urls=String(data.urls || '').split(/\s+/).filter(Boolean);
  if(urls.length>12) throw Error('一次最多填写 12 个原帖链接。');
  const direct={xhs:[],douban:[],wellcee:[]};
  for(const raw of urls){
    const source={'www.xiaohongshu.com':'xhs','www.douban.com':'douban','www.wellcee.com':'wellcee'}[new URL(raw).hostname];
    if(!sources.includes(source)) throw Error('请勾选原帖链接对应的平台。');
    direct[source].push(source==='wellcee'?wellceeURL(raw):validate(raw,source,'post'));
  }
  return {area,sources,group,direct,limit:Math.min(12,Math.max(1,Number.parseInt(data.limit,10)||6))};
}
async function browser(source,dir,visible=false) {
  const current=sessions.get(source);
  if(current && (!visible || current.visible)) return current.ctx;
  if(current) await current.ctx.close();
  let last;
  for(const channel of ['chrome','msedge']) {
    try {
      const ctx=await chromium.launchPersistentContext(path.join(dir,'profiles',source),{
        channel,headless:!visible,locale:'zh-CN',viewport:{width:1280,height:900},
        args:['--no-first-run','--disable-default-apps']
      });
      sessions.set(source,{ctx,visible});
      ctx.on('close',()=>{if(sessions.get(source)?.ctx===ctx) sessions.delete(source)});
      return ctx;
    } catch(e){last=e}
  }
  throw Error('无法启动专用浏览器。请确认已安装 Chrome 或 Edge，并关闭占用同一应用配置的窗口。'+(last?.message?.includes('Executable')?' 未找到浏览器。':''));
}
export async function openLogin(source,dir){
  const ctx=await browser(source,dir,true);
  const p=ctx.pages()[0] || await ctx.newPage();
  await p.goto(home[source],{waitUntil:'domcontentloaded',timeout:25000});
  await p.bringToFront();
  void watchLogin(source,ctx);
}
export async function closeBrowsers(){await Promise.allSettled([...sessions.values()].map(s=>s.ctx.close()))}
async function check(page) {
  const url=new URL(page.url());
  const message=(await page.title())+' '+(await page.locator('body').innerText({timeout:4000})).slice(0,220);
  if (/accounts\.douban|sec\.douban/.test(url.hostname) || /\/login|\/website-login/.test(url.pathname) ||
    /安全验证|访问异常|异常请求|验证后继续|登录后查看|登录后搜索|登录后浏览|扫码登录|请点击下方按钮继续浏览|你访问豆瓣的方式有点像机器人/.test(message) ||
    await page.locator('.login-modal:visible,.login-container .qrcode:visible').count())
    throw new Gate('平台要求登录或验证。请点「打开登录」，在专用窗口完成后重新采集。');
}
async function visit(page,url,selector){
  const res=await page.goto(url,{waitUntil:'domcontentloaded',timeout:22000});
  if([401,403,418,429].includes(res?.status())) throw new Gate('平台限制了本次访问（HTTP '+res.status()+'）。可打开登录窗口检查平台提示，稍后重试。');
  if(res && res.status()>=400) throw Error('原页返回 HTTP '+res.status());
  await page.locator(selector).first().waitFor({state:'attached',timeout:7500}).catch(()=>{});
  await check(page);
}
async function discover(page,source,o) {
  if(o.direct[source].length) return o.direct[source];
  const locations=o.stations?.length?o.stations:o.districts||[];
  if(locations.length){
    const lists=[];
    for(const name of locations)lists.push(await discoverPage(page,source,{...o,focusStation:name}));
    const merged=new Map();
    for(let i=0;i<Math.max(...lists.map(x=>x.length));i++){
      for(const list of lists){
        const url=list[i];if(!url)continue;
        const id=new URL(url).pathname.split('/').filter(Boolean).at(-1);
        if(!merged.has(id))merged.set(id,url);
      }
    }
    return [...merged.values()];
  }
  return discoverPage(page,source,o);
}
async function discoverPage(page,source,o){
  const isDouban=source==='douban';
  const selector=isDouban?'a[href*="/group/topic/"]':'section a[href*="/explore/"], section a[href*="/search_result/"]';
  const groupId=new URL(o.group).pathname.split('/')[2];
  const groupSearch=new URL('https://www.douban.com/group/search');
  groupSearch.search=new URLSearchParams({group:groupId,cat:'1013',q:o.focusStation||''});
  const u=isDouban?(o.focusStation?groupSearch.href:o.group):'https://www.xiaohongshu.com/search_result?keyword='+encodeURIComponent((o.focusStation?'北京 '+o.focusStation+'附近':o.area.startsWith('北京')?o.area:'北京 '+o.area)+' 出租 转租');
  await visit(page,u,selector);
  const links=await page.locator(selector).evaluateAll(nodes=>nodes.map(a=>({url:a.href,label:a.title||a.textContent})));
  if(!links.length && o.focusStation)return [];
  if(!links.length) throw Error('页面未读到帖子列表，请检查原页或使用指定原帖链接。');
  const unique=new Map();
  for(const a of links) {
    let url;
    try{url=validate(a.url,source,'post')}catch{continue}
    const id=new URL(url).pathname.split('/').filter(Boolean).at(-1);
    const prev=unique.get(id);
    if(!prev || (!isDouban && url.includes('xsec_token='))) unique.set(id,{label:a.label?.trim()||prev?.label||'',url});
  }
  const rank=a=>(o.lastSeen && !o.lastSeen(source+':'+new URL(a.url).pathname.split('/').filter(Boolean).at(-1))?8:0)+(o.focusStation && a.label?.includes(o.focusStation)?4:0)+(terms(o.area).some(t=>a.label?.includes(t))?1:0)+(!isDouban && /出租|直租|转租|实拍|主卧|次卧/.test(a.label)?3:0);
  return [...unique.values()].sort((a,b)=>rank(b)-rank(a)).map(a=>a.url);
}
const dbBody='#link-report .topic-richtext, #link-report .topic-content, .topic-doc #link-report, .topic-doc .topic-richtext, .topic-doc .topic-content, .topic-doc #horizontal-root';
const xBody='#detail-desc, .note-content .desc, .note-content .note-text';
async function detail(p,source,url){
  const d=source==='douban', bodySel=d?dbBody:xBody;
  await visit(p,url,bodySel);
  const titleSel=d?'#content h1':'#detail-title,.note-content .title';
  const body=await p.locator(bodySel).first().innerText({timeout:2000}).catch(()=>'');
  const title=(await p.locator(titleSel).first().textContent({timeout:1500}).catch(()=>''))?.trim() || '';
  let [photoCandidates]=await p.evaluate(findPhotoCandidates,{source,comments:false});
  if(!body && (!title || (d && !photoCandidates.length))) throw Error('原帖正文未能读取，可能已删除或页面结构已变。');
  const dateSel=d?'.topic-doc .create-time, .topic-doc .color-green, .topic-doc time':'.note-content .date,.bottom-container .date';
  const date=await p.locator(dateSel).first().textContent({timeout:500}).catch(()=>'');
  const replies=[],keys=new Set(), note=[];
  const add=async()=>{
    const list=await p.evaluate(findPhotoCandidates,{source,comments:true});
    for(const r of list){
      if(!r.text && !r.photoCandidates.length)continue;
      const key=r.commentId||[r.authorProof,r.text,r.date,...r.photoCandidates].join('|');
      if(!keys.has(key)&&replies.length<40){keys.add(key);replies.push(r)}
    }
  };
  await add();
  if(!d){
    const expand=p.locator('.comments-container .reply-container .show-more').filter({hasText:/展开.*回复|查看更多回复/});
    for(let i=0;i<8 && replies.length<40;i++){
      const more=expand.first();
      if(!await more.count())break;
      const before=await p.locator('.comments-container .comment-item').count();
      try{await more.click({timeout:1700});await p.waitForFunction(n=>document.querySelectorAll('.comments-container .comment-item').length>n,before,{timeout:2500})}
      catch{break}
      await add();
    }
    const panel=p.locator('.note-scroller,.comments-container').first();
    if(await panel.count()){
      for(let i=0;i<2 && replies.length<40;i++){
        await panel.evaluate(el=>el.scrollBy(0,el.clientHeight));
        await p.waitForTimeout(650);
        await add();
      }
    }
    const [ready]=await p.evaluate(findPhotoCandidates,{source,comments:false});
    if(ready.length)photoCandidates=ready;
  }else{
    const next=await p.locator('.paginator .next a').first().getAttribute('href',{timeout:250}).catch(()=>null);
    if(next && replies.length<40){
      const href=new URL(next,url);
      if(href.origin===new URL(url).origin && href.pathname===new URL(url).pathname){
        try{await visit(p,href.href,'#comments');await add()}catch(e){if(e instanceof Gate) note.push(e.message);else note.push('后续回复页未读到。')}
      }
    }
  }
  const id=source+':'+new URL(url).pathname.split('/').filter(Boolean).at(-1);
  return {id,source,url,title,body:body.slice(0,10000),date:date?.trim()||'',replies,photoCandidates,note:note.join(' ')};
}
function errorText(e){return /timeout|Timeout/.test(e.message)?'页面读取超时。':e.message.split('\n')[0].slice(0,190)}
export async function collect(source,o,dir,onStatus,save,hideUpdatedPost){
  let p,read=0,hits=0,photos=0,rooms=0,skipped=0,firstError='',warning='';
  try{
    p=await (await browser(source,dir)).newPage();
    onStatus('查找相关帖子…');
    const urls=(await discover(p,source,o)).slice(0,o.limit);
    const responses=new Map();
    p.on('response',r=>{if(r.request().resourceType()==='image' && photoURL(r.url(),source))responses.set(r.url(),r)});
    if(!urls.length) throw Error('未找到可读取的帖子链接。');
    for(const [i,url] of urls.entries()){
      onStatus('正在读取 '+(i+1)+' / '+urls.length+' 篇及其回复…');
      let raw;
      responses.clear();
      try{raw=await detail(p,source,url)}catch(e){if(e instanceof Gate || p.isClosed())throw e;skipped++;firstError ||= errorText(e);continue}
      read++;
      const local=(o.stations||[]).find(s=>(raw.title+'\n'+raw.body).includes(s));
      const entry=assemble(raw,o.area)||(local && assemble(raw,local));
      if(entry){
        onStatus('正在保存第 '+(i+1)+' 篇的配图…');
        await cachePhotos(entry,p.context().request,responses,dir);
        onStatus('筛选第 '+(i+1)+' 篇的室内照片…');
        await identifyRooms(entry,dir);
        rooms+=new Set([entry,...entry.replies.filter(r=>r.authorProof)].flatMap(r=>r.roomPhotos||[])).size;
        photos+=new Set([entry,...entry.replies].flatMap(part=>part.photos)).size;
        save(entry);hits++;
      }else if(seeksHome(raw.title,raw.body)){hideUpdatedPost?.(raw)}
      if(raw.note){warning=raw.note;break}
      if(i+1<urls.length)await p.waitForTimeout(850);
    }
    return {read,hits,photos,rooms,skipped,message:'读到 '+read+' 篇，匹配 '+hits+' 篇，保存 '+photos+' 张配图。帖主室内照片 '+rooms+' 张。'+(skipped?' 另有 '+skipped+' 篇读取失败：'+firstError:'')+warning};
  }catch(e){return {read,hits,skipped,error:true,message:errorText(e)+(read?' 已保留本轮读到的结果。':'')}}
  finally{await p?.close().catch(()=>{});const s=sessions.get(source);if(s && !s.visible)await s.ctx.close().catch(()=>{})}
}
