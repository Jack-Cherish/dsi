import './car-catalog.js';
import {eveningPost,saveEveningPost} from './evening-post.js';
import {createProgressSync} from './progress-sync.js';
import { topics, topicSources } from "./play-guides.js";

import { douyinPicks } from "./douyin-picks.js";
(async function guideApp(){
const $=id=>document.getElementById(id);
const app=$("app"),detail=$("detail"),search=$("search-dialog"),input=$("q");
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const paths={search:'<circle cx="10" cy="10" r="6.5"/><path d="m15 15 5 5"/>',book:'<path d="M3 5q5-2 9 1 4-3 9-1v14q-5-2-9 1-4-3-9-1zM12 6v14"/>',list:'<path d="m3 6 1.6 1.7L7.5 4M10 6h11M3 12h3m4 0h11M3 18h3m4 0h11"/>',map:'<path d="m2 5 6-2 8 3 6-2v15l-6 2-8-3-6 2zM8 3v15m8-12v15"/>',tick:'<path d="m4 12 5 5L20 6"/>',clock:'<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 2"/>',sync:'<path d="M4 9a8 8 0 0 1 14-3l2 3m0-5v5h-5M20 15a8 8 0 0 1-14 3l-2-3m0 5v-5h5"/>',flag:'<path d="M5 21V3q4-2 8 0t7 0v10q-3 2-7 0t-8 0"/>',pin:'<path d="M19 10c0 5-7 11-7 11S5 15 5 10a7 7 0 0 1 14 0z"/><circle cx="12" cy="10" r="2"/>'};
const icon=n=>`<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${paths[n]||""}</svg>`;
document.querySelectorAll("[data-ico]").forEach(el=>el.innerHTML=icon(el.dataset.ico));
const [catalog,snapshot]=await Promise.all(["/missions.json","/feed.json"].map(async u=>{const r=await fetch(u);if(!r.ok)throw Error(u);return r.json()}));
const speechCatalog=await fetch('/speech-catalog.json').then(r=>r.json()).catch(()=>({parts:{}}));
const {chapters,missions}=catalog,byId=new Map(missions.map(m=>[m.id,m])), chapterName=id=>chapters.find(c=>c.id===id)?.title||"";
let lastProgressView='';
const progress=createProgressSync(()=>{
  done=readDone();
  const view=JSON.stringify([[...done].sort(),[...progress.read('guide')].sort(),progress.status().message,route().tab,route().tab==="paper"?progress.records().map(r=>r.stamp):null]);
  if(view===lastProgressView||route().tab==="cars")return;
  lastProgressView=view;
  if(!speechDialog.open&&!search.open){render();if(detail.open)openMission(detail.dataset.id)}
},new Set([...missions.map(m=>'mission/'+m.id),...topics.flatMap(t=>t.articles.map(a=>'guide/'+a.id))]));
function readDone(){return progress.read('mission')}
let done=readDone(),feed=snapshot,feedCategory="热门攻略",filter="全部",hideDone=false, fetching=false, toastTimer;
const risk=m=>m.missable||Boolean(m.cutoff);
const eligible=m=>m.type==="支线"&&!done.has(m.id)&&m.requires.length>0&&m.requires.every(id=>done.has(id))&&!(m.cutoff&&done.has(m.cutoff));
const unlocked=()=>missions.filter(eligible);
const pageInfo={home:"总览",chapters:"章节攻略",lists:"分类清单",progress:"我的进度",map:"收集地图",cars:"选车手册",paper:"罪城晚报",feed:"攻略与资讯"};
function route(){const [tab,param]=location.hash.slice(1).split("/");return {tab:pageInfo[tab]?tab:"home",param:decodeURIComponent(param||"")}}
function note(s){let toast=document.querySelector(".toast");if(!toast){toast=document.createElement("div");toast.className="toast";toast.setAttribute("role","status");document.body.append(toast)}toast.textContent=s;clearTimeout(toastTimer);toastTimer=setTimeout(()=>toast.remove(),3100)}
const empty=s=>`<div class="empty">${esc(s)}</div>`;
function title(en,cn,desc=""){return `<div class="page-head"><div><div class="section-tag">${en}</div><h1>${cn}</h1><p>${desc}</p></div></div>`}
function progressBox(){const count=done.size;return `<div class="home-progress"><div class="pro-head"><strong>${icon("flag")} 我的进度</strong><span class="progress-count">${count} / ${missions.length}</span></div><div class="track"><div style="width:${100*count/missions.length}%"></div></div><div class="row-top"><small>${esc(progress.status().message)}</small><a class="quiet" href="#progress">查看支线提醒</a></div></div>`}
const cats=["热门攻略","最新攻略","游戏资讯"];
const networks={
  bilibili:{name:"B 站",hosts:["bilibili.com","b23.tv"]},
  douyin:{name:"抖音精选",hosts:["douyin.com","iesdouyin.com"]},
  xiaohongshu:{name:"小红书",hosts:["xiaohongshu.com","xhslink.com"]}
};
let socialData=null,socialUnavailable=false,socialSelected=null;
function publicLink(value,hosts){
  if(typeof value!=="string"||!value)return "";
  try{
    const u=new URL(value);
    if(u.protocol!=="https:"||u.username||u.password)return "";
    if(hosts&&!hosts.some(host=>u.hostname===host||u.hostname.endsWith("."+host)))return "";
    return u.href;
  }catch{return ""}
}
function localTime(value){
  if(!value)return "";
  const d=new Date(value);
  return Number.isNaN(+d)?"":d.toLocaleString("zh-CN",{year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"});
}
function socialPanel(){
  const groups=socialData?.platforms||{};
  const key=socialSelected||Object.keys(networks).find(k=>groups[k]?.items?.length)||"bilibili";
  const curated=key==="douyin";
  const group=curated?douyinPicks:(groups[key]||{}),network=networks[key];
  const items=Array.isArray(group.items)?group.items.filter(post=>post?.title&&publicLink(post.url,network.hosts)):[];
  const last=localTime(group.lastSuccess),attempt=localTime(group.lastAttempt);
  let status=last?"最近成功采集 "+last:"尚无成功采集记录";
  if(attempt&&group.lastAttempt!==group.lastSuccess)status+=" · 最近尝试 "+attempt;
  if(socialUnavailable)status+=" · 本次未能读取采集文件";
  if(curated)status="公开网页精选 · 最近人工核对 "+group.verifiedOn;
  if(group.source==="redfox")status="红狐热门笔记 · 最近检索 "+last;
  const cards=items.slice(0,10).map(post=>{
    const href=publicLink(post.url,network.hosts);
    const id=curated&&new URL(href).pathname.match(/^\/video\/(\d+)$/)?.[1];
    const cover=id?`/dy-${id}.webp`:publicLink(post.cover);
    const meta=[post.topic,post.author,post.date].filter(Boolean).map(esc).join(" · ");
    const action=post.linkKind==="search"?"搜同名笔记 ↗":(key==="xiaohongshu"?"看笔记 ↗":"看视频 ↗");
    const videoId=new URL(href).pathname.match(/^\/video\/(BV[A-Za-z0-9]{10}|\d{12,24})\/?$/)?.[1];
    const parts=speechCatalog.parts[videoId]||[];
    const select=parts.length>1?`<select class="speech-part" aria-label="选择要提取的分集">${parts.map((name,i)=>`<option value="${i+1}">P${i+1} · ${esc(name)}</option>`).join("")}</select>`:"";
    const scriptButton=key==="xiaohongshu"||!videoId?"":`<div class="speech-actions">${select}<button type="button" class="speech-link" data-speech="${esc(videoId)}" aria-haspopup="dialog">提取口播稿</button></div>`;
    return `<li class="social-entry"><a class="social-row" href="${esc(href)}" target="_blank" rel="noopener noreferrer">${cover?`<img class="social-thumb" referrerpolicy="no-referrer" loading="lazy" alt="${curated?"视频首帧":""}" src="${esc(cover)}">`:""}<span class="social-row-copy"><b>${esc(post.title)}</b>${meta?`<small>${meta}</small>`:""}</span><span class="social-action">${action}</span></a>${scriptButton}</li>`;
  }).join("");
  const message=group.message?String(group.message):"";
  const noResults=!socialData&&!socialUnavailable?"正在读取本机采集结果…":socialUnavailable&&!socialData?"尚未取得采集文件。":last&&!message?"本轮搜索没有可展示的作品。":"等待本机导出该平台的公开搜索结果。";
  return `<div class="section-head"><div><div class="section-tag">COMMUNITY / DISCOVERY</div><h2>三平台攻略</h2></div><div class="chips" role="group" aria-label="选择来源平台">${Object.entries(networks).map(([k,n])=>`<button class="chip ${k===key?"on":""}" data-social="${k}" aria-pressed="${k===key}">${n.name}</button>`).join("")}</div></div>${cards?`<ol class="social-list">${cards}</ol>`:`<div class="social-empty">${esc(message||noResults)}</div>`}${cards&&message?`<p class="feed-meta">${esc(message)}</p>`:""}<div class="social-foot"><small>${esc(status)}</small></div>`;
}
function updateSocialPanel(){
  const panel=$("social-panel");
  if(!panel)return;
  const focusKey=panel.contains(document.activeElement)?document.activeElement.dataset.social:null;
  panel.innerHTML=socialPanel();
  if(panel.querySelector('[data-social="bilibili"][aria-pressed="true"]')&&['127.0.0.1','localhost'].includes(location.hostname)){
    const btn=document.createElement('button');btn.className='chip';btn.textContent=manualCollect?'正在采集…':'立即本机采集';btn.disabled=manualCollect;
    btn.onclick=async()=>{
      manualCollect=true;updateSocialPanel();
      try{
        const r=await fetch('/api/local-collect',{method:'POST'});
        if(r.status===429)note('请稍后再刷新。');else if(!r.ok)throw Error();
      }catch{note('本机采集服务暂不可用。')}
      finally{manualCollect=false;await refreshSocial();}
    };
    panel.querySelector('.social-foot')?.append(btn);
  }
  if(focusKey)panel.querySelector(`[data-social="${focusKey}"]`)?.focus({preventScroll:true});
}
let manualCollect=false;
const speechDialog=$("speech-dialog");
let speechRequest;
const timecode=seconds=>[Math.floor(seconds/60),Math.floor(seconds%60).toString().padStart(2,"0")].join(":");
async function openSpeech(button){
  const id=button.dataset.speech;
  const link=button.closest("li").querySelector("a.social-row");
  const controller=new AbortController();
  speechRequest?.abort();speechRequest=controller;
  $("speech-heading").textContent=link.querySelector("b").textContent;
  const part=Number(button.closest("li").querySelector(".speech-part")?.value||1);
  const url=new URL(link.href);
  if(id.startsWith("BV"))url.searchParams.set("p",part);
  const sourceLabel=id.startsWith("BV")?"B 站 · P"+part:"抖音";
  const original=`<a class="external" href="${esc(url.href)}" target="_blank" rel="noopener noreferrer">对照原视频 ↗</a>`;
  $("speech-meta").innerHTML=sourceLabel+" · "+original;
  const body=$("speech-body");
  body.textContent="正在提交提取请求…";
  if(!speechDialog.open)speechDialog.showModal();
  speechDialog.scrollTop=0;
  const retry=message=>{
    body.textContent=message+" ";
    const again=document.createElement("button");again.type="button";again.className="speech-link";
    again.textContent="重新提取";again.onclick=()=>openSpeech(button);body.append(again);
  };
  try{
    const endpoint="/api/speech-jobs/"+id+"-p"+part;
    let method="POST";
    const opened=Date.now();
    while(!controller.signal.aborted){
      const response=await fetch(endpoint,{method,signal:controller.signal,cache:"no-store"});
      if(!response.ok)throw Error();
      const data=await response.json();
      if(controller.signal.aborted)return;
      if(data.state==="ready"){
        const result=data.result;
        $("speech-meta").innerHTML=`${sourceLabel} · ${esc(result.method)} · ${timecode(result.duration)} · ${original}`;
        body.innerHTML=result.segments.length?`<small>按原声语言转写，时间戳对应当前视频。</small><ol class="speech-lines">${result.segments.map(([start,line])=>`<li><time>${timecode(start)}</time><p>${esc(line)}</p></li>`).join("")}</ol>`:"已处理完整段音频，未识别到清晰人声。";
        return;
      }
      if(data.state==="failed"){retry("本次提取失败，请检查原视频能否播放后重试。");return}
      const labels={queued:"已排队，等待本机转写服务接单。",loading:"正在读取原视频音频…",transcribing:"Whisper 正在转写整段音频…"};
      const message=labels[data.state]||"正在查询任务…";
      body.textContent=message+(Date.now()-opened>45000&&data.state==="queued"?" 请确认运行转写服务的电脑在线。":"")+" 关闭窗口后仍会继续。";
      method="GET";
      await new Promise(resolve=>setTimeout(resolve,2500));
    }
  }catch{if(!controller.signal.aborted)retry("无法连接转写服务。")}
}
speechDialog.addEventListener("close",()=>speechRequest?.abort());
speechDialog.addEventListener("click",e=>{if(e.target===speechDialog){const r=speechDialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)speechDialog.close()}});
async function refreshSocial(){
  try{
    const response=await fetch("/social.json",{cache:"no-store",signal:AbortSignal.timeout(10000)});
    if(!response.ok)throw Error();
    const payload=await response.json();
    if(!payload.platforms||typeof payload.platforms!=="object")throw Error();
    socialData=payload;socialUnavailable=false;
  }catch{socialUnavailable=true}
  updateSocialPanel();
}
app.addEventListener("error",e=>{if(e.target.matches?.(".social-thumb"))e.target.remove()},true);
function feedControls(){return `<div class="chips">${cats.map(s=>`<button class="chip ${s===feedCategory?"on":""}" data-feed="${s}" aria-pressed="${s===feedCategory}">${s}</button>`).join("")}</div>`}
function filteredFeed(){return feed.items.filter(i=>(i.categories||[i.category]).includes(feedCategory))}
function feedRows(n){const arr=filteredFeed().slice(0,n);return arr.map((i,j)=>`<a class="feedline" href="${esc(i.url)}" target="_blank" rel="noopener"><span class="rank">${String(j+1).padStart(2,"0")}</span><b>${esc(i.title)}</b><time>${esc(i.date?.slice(5)||"推荐")}</time></a>`).join("")||empty("当前分类暂无来源记录。")}
function feedStamp(){const dt=new Date(feed.fetchedAt);const time=Number.isFinite(+dt)?dt.toLocaleString("zh-CN",{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"}):"未知";const status=feed.partial?"部分来源暂不可达":({live:"来源已更新",cached:"来源缓存",snapshot:"上次采集快照"}[feed.status]||"上次采集");return `<div class="feed-meta"><span class="fresh">${status}</span> · ${esc(time)} · 游民星空</div>`}
const entries=[["chapters","book","chapters.webp","章节攻略","按剧情顺序查看"],["lists","list","lists.webp","分类清单","穿搭、买车、赚钱与寻宝"],["map","map","islands.webp","收集地图","按地点追踪收藏品"]];
function home(){return `<section class="hero"><img src="/hero.webp" alt="Rockstar 官方游戏画面，杰森与露西娅"><div class="hero-copy"><div class="eyebrow">JACKCUI / FIELD GUIDE</div><h1><b>GTA VI</b>中文攻略站</h1><p>按章节推进剧情，追踪支线，查找莱昂尼达的收集地点。</p><div class="actions"><a href="#chapters" class="btn primary">${icon("book")} 浏览章节</a><a href="#progress" class="btn">${icon("flag")} 我的进度</a></div></div><span class="credit">ROCKSTAR GAMES · OFFICIAL SCREENSHOT</span></section>
<section class="social-panel" id="social-panel" aria-label="三平台攻略">${socialPanel()}</section><div class="dashboard"><section><div class="section-head"><div><div class="section-tag">FIELD INDEX</div><h2>攻略索引</h2></div></div><div class="entries">${entries.map(([url,i,img,t,s])=>`<a class="entry" href="#${url}"><div class="entry-img"><img src="/${img}" alt=""><span class="glyph">${icon(i)}</span></div><div class="entry-info"><b>${t}</b><small>${s}</small></div></a>`).join("")}</div>${progressBox()}</section><section class="feedpanel"><div class="section-head"><div><div class="section-tag">LIVE DESK</div><h2>攻略快讯</h2></div><a href="#feed" class="more">查看全部</a></div>${feedControls()}${feedRows(4)}${feedStamp()}</section></div>`}
function missionRow(m,reason=""){const marked=done.has(m.id);return `<div class="mission"><button class="check ${marked?"done":""}" data-toggle="${esc(m.id)}" aria-pressed="${marked}" aria-label="${marked?"取消完成":"标记完成"}：${esc(m.title)}">${marked?icon("tick"):""}</button><button class="mission-content" data-detail="${esc(m.id)}"><strong>${esc(m.title)}</strong><span class="badge">${esc(m.type)}</span>${risk(m)?'<span class="badge risk">留意时限</span>':""}<p>${esc(m.note)}</p>${reason?`<div class="hint">${esc(reason)}</div>`:""}</button></div>`}
const typeTabs=["全部","主线","支线","易错过"];
function matchesType(m,f){return f==="全部"||m.type===f||(f==="易错过"&&risk(m))}
function sourceLinks(links){return links.map(([label,url])=>`<a class="external" href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(label)} ↗</a>`).join("")}
function stepsList(steps){return `<ol class="guide-steps">${steps.map(step=>`<li>${esc(step)}</li>`).join("")}</ol>`}
function sideNav(items,selected,tab){return `<aside class="side" aria-label="选择分类">${items.map(([id,name,n])=>`<button class="${id===selected?"on":""}" aria-pressed="${id===selected}" data-go="${tab}/${esc(id)}">${esc(name)}<small>${n}</small></button>`).join("")}</aside>`}
function chapterPage(id){
  const c=chapters.find(c=>c.id===id)||chapters[1];
  const base=missions.filter(m=>m.chapter===c.id);
  const shown=base.filter(m=>matchesType(m,filter)&&(!hideDone||!done.has(m.id)));
  const nav=chapters.map(c=>[c.id,c.title,missions.filter(m=>m.chapter===c.id).length]);
  return `<div class="page">${title("STORY / CHAPTERS","章节攻略","按剧情顺序查看任务步骤、可选目标和容易错过的节点。")}<div class="workspace">${sideNav(nav,c.id,"chapters")}<section class="sheet"><header class="chapter-brief"><small>${esc(c.title)} · ${base.length} 项</small><h2>${esc(c.focus)}</h2><p>${esc(c.summary)}</p><div class="chips">${c.pins.map(id=>`<button class="chip" data-detail="${id}">${esc(byId.get(id).title)} ›</button>`).join("")}</div></header><div class="listbar"><h3>任务流程</h3><div class="filters">${typeTabs.map(t=>`<button data-filter="${t}" class="filter ${filter===t?"on":""}">${t}</button>`).join("")}<button data-undone class="filter ${hideDone?"on":""}" aria-pressed="${hideDone}">只看未完成</button></div></div>${shown.map(m=>missionRow(m)).join("")||empty("没有符合当前筛选的任务。")}</section></div></div>`
}
function playChecks(){return progress.read('guide')}
function playPage(id){
  const topic=topics.find(x=>x.id===id)||topics[0], checks=playChecks();
  const nav=topics.map(x=>[x.id,x.name,x.articles.length]);
  const cards=topic.articles.map(article=>{
    const m=byId.get(article.mission), marked=checks.has(article.id);
    return `<article class="play-card" id="guide-${article.id}"><header><button class="check ${marked?"done":""}" data-play-check="${article.id}" aria-pressed="${marked}" aria-label="${marked?"取消完成":"标记完成"}：${esc(article.title)}">${marked?icon("tick"):""}</button><h3>${esc(article.title)}</h3></header>${stepsList(article.steps)}<div class="guide-sources">${sourceLinks(topicSources(article,m))}</div>${m?`<button class="chip related-guide" data-detail="${m.id}">${esc(chapterName(m.chapter))} · ${esc(m.title)} ›</button>`:""}${article.map?'<a class="chip related-guide" href="#map">打开收集地图 ›</a>':""}</article>`;
  }).join("");
  return `<div class="page">${title("GUIDE / CHECKLISTS","分类清单","按想做的事找攻略，勾选后，可在「我的进度」查看同步状态。")}<div class="workspace">${sideNav(nav,topic.id,"lists")}<section class="sheet"><header class="chapter-brief"><small>已完成 ${topic.articles.filter(a=>checks.has(a.id)).length} / ${topic.articles.length}</small><h2>${esc(topic.name)}</h2><p>${esc(topic.intro)}</p>${topic.id==="cars"?'<a href="#cars" class="external">打开选车手册，比较两辆车 ↗</a>':""}</header>${cards}</section></div></div>`;
}
function progressPage(){
const available=unlocked(), passed=missions.filter(m=>m.cutoff&&done.has(m.cutoff)&&!done.has(m.id)), finished=missions.filter(m=>done.has(m.id));
const grouped=new Map();for(const m of available){const label=m.requires.map(id=>byId.get(id)?.title||id).join("、");if(!grouped.has(label))grouped.set(label,[]);grouped.get(label).push(m)}
return `<div class="page">${title("PLAYER / PROGRESS","我的进度","手动记录任务进度，根据已完成的前置事项提示可跟进支线。")}${progressBox()}<div class="sync-bar"><a class="external" href="#paper">生成我的《罪城晚报》 ↗</a><small>任务和玩法清单可随同一账号跨设备同步。</small>${progress.status().signedOut?'<a class="external" href="/signin?return_to=%2F%23progress" target="_top">登录同步</a>':'<button class="chip" data-sync>立即同步</button>'}</div><div class="blocks spacer"><section class="block"><div class="pro-head"><h2>${icon("flag")} 可跟进的支线</h2><span class="progress-count">${available.length}</span></div>${available.length?[...grouped].map(([label,items])=>`<h3 class="subhead">完成「${esc(label)}」后</h3>${items.map(m=>missionRow(m)).join("")}`).join(""):`<p class="empty">勾选有后续分支的任务后，提醒会出现在这里。比如第一章的「风水」。</p><button class="btn" data-detail="m10">查看「风水」</button>`}</section>${passed.length?`<section class="block"><h2 class="warn">已到截止节点，需核对</h2><p>你已勾选对应的截止任务。尚未勾选的支线请对照实际存档。</p>${passed.map(m=>missionRow(m,"截止参考："+byId.get(m.cutoff).title)).join("")}</section>`:""}<section class="block"><h2>已完成事项</h2>${finished.map(m=>missionRow(m,chapterName(m.chapter))).join("")||empty("还没有完成记录。可以在章节攻略中勾选任务。")}</section></div></div>`}
function feedPage(){return `<div class="page">${title("EDITORIAL / LIVE DESK","攻略与资讯","热门取自游民星空编辑推荐，最新攻略与资讯按来源列表排列。")}<div class="sheet"><div class="listbar">${feedControls()}<button class="btn" data-refresh ${fetching?"disabled":""}>${icon("sync")} ${fetching?"更新中":"检查更新"}</button></div><div class="news-grid">${feedRows(100)}</div>${feedStamp()}<p class="source-note">页面打开期间每五分钟检查一次来源。来源暂不可达时保留最近一次采集内容。</p></div></div>`}
function render(){const {tab,param}=route();document.querySelectorAll("nav a").forEach(a=>{const active=a.hash==="#"+tab;a.classList.toggle("active",active);if(active)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current")});document.title=pageInfo[tab]+" · GTA VI 中文攻略站";app.innerHTML=tab==="cars"?`<car-catalog pair="${esc(param||"")}"></car-catalog>`:tab==="paper"?eveningPost({sample:param==="sample",marks:progress.records(),missions,chapters,topics}):tab==="chapters"?chapterPage(param):tab==="lists"?playPage(param):tab==="progress"?progressPage():tab==="feed"?feedPage():tab==="map"?`<div class="page">${title("ATLAS / COLLECTIBLES","收集地图","选择收藏品类别或搜索地点，点开地图标记可追查现场图。")}<iframe title="莱昂尼达收集地点交互地图" class="mapframe" src="/map.html"></iframe></div>`:home()}
function openMission(id){const m=byId.get(id);if(!m)return;if(search.open)search.close();const next=missions.filter(x=>x.requires.includes(id)), group=(s,ids)=>ids.length?`<h3 class="subhead">${s}</h3><div class="chips">${ids.map(k=>`<button class="chip" data-detail="${esc(k)}">${esc(byId.get(k)?.title||k)}</button>`).join("")}</div>`:"";
$("detail-inner").innerHTML=`<div class="dialog-top"><span class="section-tag">${esc(chapterName(m.chapter))} / ${esc(m.type)}</span><button data-close aria-label="关闭">×</button></div><h2>${esc(m.title)}</h2><p class="dialog-info">${esc(m.character)} ${risk(m)?" · 留意时限":""}</p><p>${esc(m.note)}</p><h3 class="subhead">怎么完成</h3>${stepsList(m.steps)}${group("前置事项",m.requires)}${group("关联支线",next.map(v=>v.id))}${m.cutoff?group("时限参考",[m.cutoff]):""}<div class="actions"><button class="btn primary" data-toggle="${esc(id)}">${icon("tick")} ${done.has(id)?"取消完成":"标记完成"}</button><a class="external" href="${esc(m.url)}" target="_blank" rel="noopener">${m.url.includes("powerpyx")?"PowerPyx 图文流程":"游民星空任务表"} ↗</a>${m.catalogUrl&&m.catalogUrl!==m.url?`<a class="external" href="${esc(m.catalogUrl)}" target="_blank" rel="noopener">游民星空中文目录 ↗</a>`:""}${m.extraSource?sourceLinks([m.extraSource]):""}</div>`;detail.dataset.id=id;if(!detail.open)detail.showModal();detail.scrollTop=0}
function toggle(id){if(!byId.has(id))return;const before=new Set(unlocked().map(m=>m.id));done=readDone();if(done.has(id))done.delete(id);else done.add(id);try{progress.mark('mission',id,done.has(id))}catch{note("浏览器未能保存进度");}const count=unlocked().filter(m=>!before.has(m.id)).length;render();if(detail.open)openMission(detail.dataset.id);if(count)note(`发现 ${count} 项可跟进支线，可在「我的进度」查看。`)}
function results(){const q=input.value.trim().toLowerCase();if(!q){$("results").innerHTML=empty("输入中文任务名、角色，或玩法或资讯关键词。");return}const matched=missions.filter(m=>[m.title,m.note,m.character,chapterName(m.chapter)].join(" ").toLowerCase().includes(q));const playMatches=topics.flatMap(t=>t.articles.filter(a=>[t.name,a.title,...a.steps].join(" ").includes(q)).map(a=>`<button class="result" data-find-play="${a.id}" data-topic="${t.id}">${esc(a.title)} <small>${esc(t.name)}</small></button>`));const articles=feed.items.filter(i=>i.title.toLowerCase().includes(q));$("results").innerHTML=playMatches.join("")+matched.slice(0,32).map(m=>`<button class="result" data-detail="${m.id}">${esc(m.title)} <small>${chapterName(m.chapter)} · ${esc(m.type)}</small></button>`).join("")+articles.slice(0,12).map(i=>`<a class="result" target="_blank" rel="noopener" href="${esc(i.url)}">${esc(i.title)} <small>${esc(i.source)}</small></a>`).join("")||empty("没有匹配结果。试试任务名或更短的关键词。")}
let searchMode="web",webController;
const webPrompt=()=>{ $("results").innerHTML=empty("输入任务名或想解决的问题，按回车搜索全网攻略。") };
function chooseSearchMode(mode){
  webController?.abort();searchMode=mode;
  for(const key of ["web","local"]){
    const btn=$("mode-"+key);btn.classList.toggle("on",key===mode);btn.setAttribute("aria-pressed",String(key===mode));
  }
  if(mode==="local")results();else if(input.value.trim())void performSearch();else webPrompt();
  input.focus();
}
function indexedGuideLinks(q,liveUrls){
  const words=Array.from(new Intl.Segmenter("zh",{granularity:"word"}).segment(q.toLowerCase()))
    .filter(x=>x.isWordLike&&x.segment.length>=2&&!["攻略","怎么","哪些","gta6","gta","如何"].includes(x.segment)).map(x=>x.segment);
  const phrase=q.trim().toLowerCase();if(phrase.length>=2)words.push(phrase);
  if(!words.length)return "";
  const picks=new Map(),add=(label,url,text)=>{
    if(!publicLink(url)||liveUrls.has(url))return;
    const score=words.reduce((sum,w)=>sum+(label.toLowerCase().includes(w)?4:0)+(text.toLowerCase().includes(w)?1:0),0);
    if(score>(picks.get(url)?.score||0))picks.set(url,{label,url,score});
  };
  for(const t of topics)for(const article of t.articles){
    for(const [label,url] of topicSources(article))add(label,url,t.name+" "+article.title);
  }
  for(const m of missions)add(m.title,m.url,chapterName(m.chapter)+" "+m.type+" "+m.note);
  const rows=Array.from(picks.values()).sort((a,b)=>b.score-a.score).slice(0,4);
  return rows.length?`<h3 class="subhead">已收录的站外攻略</h3>${rows.map(x=>`<a class="result" href="${esc(x.url)}" target="_blank" rel="noopener noreferrer">${esc(x.label)} ↗ <small>${esc(new URL(x.url).hostname)}</small></a>`).join("")}`:"";
}
async function performSearch(){
  if(searchMode==="local"){results();return}
  webController?.abort();
  const q=input.value.trim();if(!q){webPrompt();input.focus();return}
  const controller=new AbortController();webController=controller;
  const out=$("results");out.textContent="正在搜索全网攻略…";
  const fallback=(query)=>{
    const baidu="https://www.baidu.com/s?wd="+encodeURIComponent(query);
    const so="https://www.so.com/s?q="+encodeURIComponent(query);
    return `<div class="search-more"><span>继续全网搜索</span><a class="external" href="${esc(baidu)}" target="_blank" rel="noopener noreferrer">百度 ↗</a><a class="external" href="${esc(so)}" target="_blank" rel="noopener noreferrer">360 搜索 ↗</a></div>`;
  };
  try{
    const r=await fetch("/api/web-search?q="+encodeURIComponent(q),{signal:controller.signal});
    if(!r.ok)throw Error();
    const data=await r.json();if(controller.signal.aborted)return;
    const rows=data.items.filter(item=>publicLink(item.url));
    out.innerHTML=(rows.length?`<small class="search-count">${esc(data.provider)} · ${rows.length} 条网页结果</small>`+rows.map(item=>`<a class="result web-hit" href="${esc(item.url)}" target="_blank" rel="noopener noreferrer"><small>${esc(item.source)}${item.channel?" · "+esc(item.channel):""}</small><strong>${esc(item.title)} ↗</strong>${item.summary?`<p>${esc(item.summary)}</p>`:""}</a>`).join(""):empty(data.available?"没有找到相关攻略网页，试试更短的任务名。":"网页搜索暂时没有响应，可以用下面的入口继续查。"))+indexedGuideLinks(q,new Set(rows.map(r=>r.url)))+fallback(data.query);
  }catch{if(!controller.signal.aborted)out.innerHTML=empty("网页搜索暂时没有响应。")+indexedGuideLinks(q,new Set())+fallback("GTA6 "+q)}
}
function openSearch(){if(detail.open)detail.close();if(!search.open)search.showModal();input.value="";chooseSearchMode("web")}
$("search-open").onclick=openSearch;
$("mode-web").onclick=()=>chooseSearchMode("web");$("mode-local").onclick=()=>chooseSearchMode("local");
$("guide-search").onsubmit=e=>{e.preventDefault();void performSearch()};
input.oninput=()=>{if(searchMode==="local")results();else{webController?.abort();webPrompt()}};
search.addEventListener("close",()=>webController?.abort());
document.addEventListener("click",e=>{const b=e.target.closest("button");if(!b)return;const d=b.dataset;
if("savePaper" in d){void saveEveningPost(b).catch(()=>note("长图生成失败，请重试。"));return}
if("sync" in d){void progress.refresh();return}
if(d.speech){openSpeech(b);return}
if(d.playCheck){
 const checks=playChecks();checks.has(d.playCheck)?checks.delete(d.playCheck):checks.add(d.playCheck);
 try{progress.mark('guide',d.playCheck,checks.has(d.playCheck));render();app.querySelector(`[data-play-check="${d.playCheck}"]`)?.focus({preventScroll:true})}catch{note("浏览器未能保存勾选")}
 return;
}
if(d.findPlay){
 search.close();
 const target="lists/"+d.topic+"/"+d.findPlay;
 if(location.hash.slice(1)===target)scrollToGuide();else location.hash=target;
 return;
}
if(d.social&&Object.hasOwn(networks,d.social)){socialSelected=d.social;updateSocialPanel();return}
if("toggle" in d)toggle(d.toggle);else if("detail" in d)openMission(d.detail);else if("close" in d)b.closest("dialog").close();else if("go" in d)location.hash=d.go;else if("filter" in d){filter=d.filter;render()}else if("undone" in d){hideDone=!hideDone;render()}else if("feed" in d){feedCategory=d.feed;render()}else if("refresh" in d)refreshFeed(true)});
for(const el of [search,detail])el.addEventListener("click",e=>{if(e.target===el){const r=el.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)el.close()}});
window.addEventListener("keydown",e=>{if(e.key==="/"&&!search.open&&!detail.open&&!/INPUT|TEXTAREA/.test(document.activeElement.tagName)){e.preventDefault();openSearch()}});
function scrollToGuide(){
 const [tab,,article]=location.hash.slice(1).split("/");
 if(tab==="lists"&&article){const el=document.getElementById("guide-"+article);if(el){el.scrollIntoView({block:"start"});return}}
 window.scrollTo(0,0);
}
window.addEventListener("hashchange",()=>{if(detail.open)detail.close();if(search.open)search.close();filter="全部";hideDone=false;render();scrollToGuide()});
async function refreshFeed(manual=false){if(fetching)return;fetching=true;if(manual)render();try{const r=await fetch("/api/feed",{cache:"no-store",signal:AbortSignal.timeout(25000)});if(!r.ok)throw Error();const data=await r.json();if(!Array.isArray(data.items))throw Error();feed=data}catch{feed={...feed,status:feed===snapshot?"snapshot":"cached",partial:true}}finally{fetching=false;if(["home","feed"].includes(route().tab))render();if(search.open&&searchMode==="local")results()}}
render();void progress.refresh();if(route().tab==="lists")scrollToGuide();refreshFeed();refreshSocial();setInterval(()=>{if(!document.hidden){refreshFeed();refreshSocial()}},300000)
})().catch(()=>{document.getElementById('app').innerHTML='<p class="loading">攻略数据未能载入，请刷新重试。</p>'});
