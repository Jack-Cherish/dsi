import {parseArgs} from 'node:util';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';
import {demandOptions} from './match.mjs';

const usage='node collect.mjs --dest "地铁站名" --minutes 45 --budget 3500 [--priority balanced|commute|budget] [--kind 合租] [--female] [--bath]';
const port=Number(process.env.RENT_PORT || 48762);
const origin='http://127.0.0.1:'+port;

async function request(route,body){
  const res=await fetch(origin+route,body?{method:'POST',headers:{origin,'content-type':'application/json'},body:JSON.stringify(body)}:{});
  if(!res.ok){
    if(res.status===404 && route==='/api/job')throw Error('请关闭旧版本的启动窗口，再运行新版采集脚本。');
    const failure=await res.json().catch(()=>({}));
    throw Error(failure.error||'本机服务返回 HTTP '+res.status);
  }
  return res.json();
}

async function serviceReady(){
  try{
    const state=await request('/api/job');
    if(state.app!=='NearbyRent')throw Error('端口已被其他服务占用，可用 RENT_PORT 更换端口。');
    return true;
  }catch(e){
    if(e.cause?.code==='ECONNREFUSED')return false;
    throw e;
  }
}

async function main(){
  const {values:o}=parseArgs({options:{dest:{type:'string'},minutes:{type:'string'},budget:{type:'string'},
    priority:{type:'string'},kind:{type:'string'},female:{type:'boolean'},bath:{type:'boolean'},help:{type:'boolean'}}});
  if(o.help){console.log(usage);return}
  if(!o.dest || !o.minutes || o.budget==null)throw Error(usage);
  const demand={dest:o.dest,minutes:Number(o.minutes),cap:Number(o.budget),priority:o.priority,kind:o.kind||'',female:!!o.female,bath:!!o.bath,mode:'local'};
  demandOptions(demand);
  if(!await serviceReady()){
    const child=spawn(process.execPath,[fileURLToPath(new URL('./server.mjs',import.meta.url))],{detached:true,stdio:'ignore',windowsHide:true});
    await new Promise((resolve,reject)=>{child.once('spawn',resolve);child.once('error',reject)});
    child.unref();
    let ready=false;
    for(let i=0;i<50 && !ready;i++){await delay(200);ready=await serviceReady()}
    if(!ready)throw Error('本机服务启动失败。请运行 start.cmd 查看启动错误。');
  }
  const {id}=await request('/api/collect-match',demand);
  console.error('已开始采集 '+id+'，进度也可在 '+origin+' 查看。');
  let previous='';
  for(;;){
    const {job}=await request('/api/job');
    if(job.id!==id)throw Error('此轮任务状态已被其他任务替换。');
    const progress=Object.entries(job.sources).map(([s,v])=>s+' '+v.message).join('\n');
    if(progress!==previous){console.error(progress);previous=progress}
    if(!job.busy){
      if(job.error)throw Error(job.error);
      const {entries}=await request('/api/state');
      const posts=new Map(entries.map(p=>[p.id,p]));
      const matches=job.result.matches.map(m=>{
        const post=posts.get(m.key.slice(0,m.key.lastIndexOf('_')));
        return {rank:m.rank,score:m.score,title:post?.title,url:post?.url,rent:m.rent,minutes:m.route.minutes,meters:m.route.meters,route:m.route.summary};
      });
      console.log(JSON.stringify({destination:job.result.dest,policy:job.result.policy,scope:job.scope,sources:job.sources,stats:job.result.stats,matches},null,2));
      if(Object.values(job.sources).every(s=>s.error && !s.read))process.exitCode=2;
      return;
    }
    await delay(1000);
  }
}
main().catch(e=>{console.error(e.message);process.exitCode=1});

