import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {collect,parseOptions,openLogin,closeBrowsers} from './collector.mjs';
import {heatingNote} from './rent-context.mjs';
import {loginStates,clearLoginChecks} from './login-check.mjs';
import {assemble,seeksHome} from './model.mjs';
import {mime} from './photos.mjs';
import {collectWellcee} from './wellcee.mjs';

import {randomUUID} from 'node:crypto';
import {match,demandOptions,geocodePlace} from './match.mjs';
import {rankingConfig} from './ranking.mjs';
import {placeName,searchPlaces} from './place-name.mjs';
import {stationNames,mapNetwork,annotateStations,searchStations,districtsFor} from './metro.mjs';

const base=path.dirname(fileURLToPath(import.meta.url));
const dir=process.env.RENT_DATA_DIR || path.join(process.env.LOCALAPPDATA||os.homedir(),'NearbyRentLocal');
fs.mkdirSync(dir,{recursive:true});
const db=path.join(dir,'beijing-posts.json');
const legacy=path.join(dir,'posts.json');
const readPosts=file=>fs.existsSync(file)?JSON.parse(fs.readFileSync(file,'utf8')):{};
let entries=readPosts(db);
for(const [id,post] of Object.entries(readPosts(legacy))){
  if(!entries[id] || entries[id].seen<post.seen)entries[id]=post;
}
// Preserve archived posts while deriving the user-visible listings from their current text.
let archive={...entries};
let archiveChanged=false;
for(const [id,old] of Object.entries(entries)){
  if(old.excluded==='seeking'){delete entries[id];continue}
  if(seeksHome(old.title,old.body)){
    archive[id]={id,seen:old.seen,excluded:'seeking'};
    delete entries[id];archiveChanged=true;continue;
  }
  if(old.source==='wellcee')continue;
  const parsed=assemble(old,old.area||'北京');
  if(parsed){
    entries[id]={...parsed,seen:old.seen};
    if(old.leads?.some(l=>l.status==='求租'||l.rentLabel==='求租帖') ||
       parsed.replies.length!==old.replies.length){
      archive[id]=entries[id];archiveChanged=true;
    }
  }else{
    if(old.replies.some(r=>seeksHome('',r.text))){
      archive[id]={id,seen:old.seen,excluded:'seeking'};
      archiveChanged=true;
    }
    delete entries[id];
  }
}
if(archiveChanged)writeArchive(archive);
function annotate(post){
  annotateStations(post);
  for(const lead of post.leads){
    const note=heatingNote(lead.text);
    if(note)lead.heatingNote=note;
    else delete lead.heatingNote;
  }
}
for(const post of Object.values(entries))annotate(post);
let job={busy:false,sources:{}}, opening=false;
const port=Number(process.env.RENT_PORT||48762);
const origin='http://127.0.0.1:'+port;
function writeArchive(posts){
  fs.writeFileSync(db+'.tmp',JSON.stringify(posts),'utf8');
  fs.renameSync(db+'.tmp',db);
}
function persist(post){
  const updated={...archive,[post.id]:post};
  writeArchive(updated);
  archive=updated;
}
function hideUpdatedPost(raw){
  if(!archive[raw.id] || archive[raw.id].excluded==='seeking')return;
  persist({id:raw.id,seen:new Date().toISOString(),excluded:'seeking'});
  delete entries[raw.id];
}
function save(post){
  annotate(post);
  const prior=entries[post.id];
  const retain=(part,older)=>{
    const absentAlbum=post.source==='douban' && part===post && !part.photos?.length;
    if(older?.photos?.length && (part.photoMisses||part.photoLimited||absentAlbum)){
      const previous=older.photos.filter(file=>!part.photos.includes(file));
      part.photos.push(...previous);
      if(Array.isArray(part.roomPhotos))part.roomPhotos.push(...previous.filter(file=>older.roomPhotos?.includes(file)&&!part.roomPhotos.includes(file)));
      part.retainedPhotos=previous.length;
    }
  };
  retain(post,prior);
  if(prior)for(const r of post.replies){
    if(r.text)retain(r,prior.replies.find(old=>old.text===r.text && old.date===r.date));
  }
  persist(post);
  entries={...entries,[post.id]:post};
  return !prior;
}
async function run(o,demand=null){
  clearLoginChecks(o.sources);
  job={id:randomUUID(),busy:true,phase:'collect',area:o.area,sources:Object.fromEntries(o.sources.map(s=>[s,{message:'等待采集…'}]))};
  try{
    let endpoint=null;
    if(demand){
      const {destStation,dest,limit,online,key}=demandOptions(demand);
      o.stations=searchStations(destStation,limit);
      o.districts=districtsFor(o.stations);
      if(online && !destStation){
        const place=await geocodePlace(dest,key);
        if(!place)throw Error('高德未能唯一定位目的地，请补充区、街道和门牌号。');
        endpoint=place.location;
        if(typeof place.district==='string' && place.district)o.districts=[place.district];
      }
      o.focusStation=o.stations[0];
      job.scope={stations:o.stations,districts:o.districts};
    }
    for(const s of o.sources){
      const progress=message=>{job.sources[s]={message}};
      try{
        job.sources[s]=s==='wellcee'?await collectWellcee(o,dir,progress,save,hideUpdatedPost):await collect(s,o,dir,progress,save,hideUpdatedPost);
      }catch{job.sources[s]={error:true,message:'本轮读取失败，已保留此前保存的房源。'}}
    }
    if(demand){
      job.phase='match';
      job.result=await match(Object.values(entries),demand,endpoint);
    }
  }catch(e){job.error=e.message.split('\n')[0].slice(0,200)}
  finally{job.busy=false;job.phase='done'}
}
const assets={'/':['index.html','text/html'],'/app.js':['app.js','text/javascript'],'/map.js':['map.js','text/javascript'],
  '/leaflet.js':['../node_modules/leaflet/dist/leaflet.js','text/javascript'],'/leaflet.css':['../node_modules/leaflet/dist/leaflet.css','text/css'],'/style.css':['style.css','text/css']};
const server=http.createServer(async(req,res)=>{
  const json=(code,obj)=>{res.writeHead(code,{'Content-Type':'application/json; charset=utf-8'});res.end(JSON.stringify(obj))};
  res.setHeader('Cache-Control','no-store');
  res.setHeader('X-Content-Type-Options','nosniff');
  res.setHeader('Content-Security-Policy',"default-src 'self'; style-src 'self'; img-src 'self' data: https://tile.openstreetmap.org; object-src 'none'; frame-ancestors 'none'; base-uri 'none'");
  if(req.headers.host!==new URL(origin).host) return json(403,{error:'请通过本机地址访问。'});
  try {
    const route=new URL(req.url,origin).pathname;
    const photo=route.match(/^\/photos\/([a-f0-9]{64}\.(jpg|png|webp|avif|gif))$/);
    if(req.method==='GET' && photo){
      const bundled=path.join(base,'public','featured-photos',photo[1]);
      const file=fs.existsSync(bundled)?bundled:path.join(dir,'photos',photo[1]);
      if(!fs.existsSync(file))return json(404,{error:'本机没有这张照片。'});
      res.writeHead(200,{'Content-Type':mime[photo[2]],'Content-Length':fs.statSync(file).size,'Cross-Origin-Resource-Policy':'same-origin'});
      fs.createReadStream(file).on('error',()=>res.destroy()).pipe(res);return;
    }
    if(req.method==='GET' && Object.hasOwn(assets,route)){
      const [file,type]=assets[route];
      res.writeHead(200,{'Content-Type':type+'; charset=utf-8'});
      res.end(fs.readFileSync(path.join(base,'public',file)));return;
    }
    if(req.method==='GET' && route==='/api/place-name'){
      const params=new URL(req.url,origin).searchParams;
      return json(200,placeName(Number(params.get('lat')),Number(params.get('lng'))));
    }
    if(req.method==='GET' && route==='/api/place-search'){
      const query=String(new URL(req.url,origin).searchParams.get('q')||'').trim();
      if(!query || query.length>40)return json(400,{error:'请输入 1–40 个字的地点名称。'});
      return json(200,{places:searchPlaces(query,8)});
    }
    if(req.method==='GET' && route==='/api/map-network')return json(200,mapNetwork);
    if(req.method==='GET' && route==='/api/stations')return json(200,stationNames);
    if(req.method==='GET' && route==='/api/ranking-config')return json(200,rankingConfig);
    if(req.method==='GET' && route==='/api/job')return json(200,{app:'NearbyRent',job});
    if(req.method==='GET' && route==='/api/state')return json(200,{app:'NearbyRent',job,logins:loginStates(),entries:Object.values(entries).sort((a,b)=>b.seen.localeCompare(a.seen))});
    if(req.method!=='POST' || !['/api/collect','/api/login','/api/match','/api/collect-match'].includes(route))return json(404,{error:'找不到此页面。'});
    if(req.headers.origin!==origin || !req.headers['content-type']?.startsWith('application/json'))return json(403,{error:'请求需要来自本机应用。'});
    let raw='';
    for await(const chunk of req){raw+=chunk;if(raw.length>12000)return json(413,{error:'输入太长。'})}
    const data=JSON.parse(raw);
    if(route==='/api/match')return json(200,await match(Object.values(entries),data));
    if(job.busy || opening)return json(409,{error:'当前操作尚未结束。'});
    if(route==='/api/collect-match'){
      const demand=demandOptions(data);
      const options=parseOptions({area:'北京',sources:['wellcee','douban','xhs'],limit:12});
      options.sources.sort((a,b)=>Number(b==='wellcee')-Number(a==='wellcee'));
      options.cap=demand.rentMax||undefined;
      options.lastSeen=id=>entries[id]?.seen||'';
      void run(options,data);
      return json(202,{id:job.id});
    }
    if(route==='/api/collect'){
      const options=parseOptions(data);
      run(options).catch(e=>{job.message=e.message});
      return json(202,{ok:true});
    }
    if(!['douban','xhs'].includes(data.source))return json(400,{error:'未知平台。'});
    opening=true;
    try{await openLogin(data.source,dir)}finally{opening=false}
    return json(200,{ok:true});
  }catch(e){json(400,{error:e.message.split('\n')[0].slice(0,200)})}
});
function show(){if(process.argv.includes('--open')) {
  const proc=spawn('rundll32.exe',['url.dll,FileProtocolHandler',origin],{detached:true,stdio:'ignore',windowsHide:true});proc.unref();
}}
server.on('error',async e=>{
  if(e.code==='EADDRINUSE' && process.argv.includes('--open')){
    try{if((await (await fetch(origin+'/api/state')).json()).app==='NearbyRent'){show();return}}catch{}
  }
  console.error(e.message);process.exitCode=1;
});
server.listen(port,'127.0.0.1',()=>{console.log('NearbyRent '+origin);show()});
process.on('SIGINT',async()=>{await closeBrowsers();server.close();process.exit(0)});
