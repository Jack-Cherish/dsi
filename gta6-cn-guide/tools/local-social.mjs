import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root=fileURLToPath(new URL('../',import.meta.url));
const deps=process.env.GUIDE_LOCAL_WORK || path.join(root,'.local');
const runner=process.env.SOCIAL_PYTHON||path.join(deps,'social-python','Scripts','python.exe');
const env={
  ...process.env, PYTHONIOENCODING:'utf-8',
  YICHEN_SKILLS_ROOT:process.env.YICHEN_SKILLS_ROOT||path.join(deps,'yichen-skills'),
  OPENCLI_BIN:process.env.OPENCLI_BIN||path.join(deps,'social-cli','node_modules','.bin','opencli.cmd'),
  BILI_BIN:process.env.BILI_BIN||path.join(deps,'social-python','Scripts','bili.exe')
};
export const socialFile=path.join(root,'src','social.json');
export const speechCache=path.join(deps,'speech-cache');
export const siteOrigin=(process.env.GUIDE_SITE_ORIGIN || '').replace(/\/$/,'');
export async function readLink() {
  if(!process.argv.includes('--link-stdin'))return null;
  if(!siteOrigin)throw Error('请设置 GUIDE_SITE_ORIGIN');
  if(!process.stdin.isTTY){
    let input='';for await(const chunk of process.stdin)input+=chunk;
    const data=JSON.parse(input);if(!data.access||!data.proof)throw Error('Invalid site connection');return data;
  }
  process.stdin.setRawMode(true);process.stdin.setEncoding('utf8');process.stdin.resume();
  console.log('Ready for private Site connection (input hidden).');
  return new Promise((resolve,reject)=>{
    let buffer='';
    function receive(chunk){
      buffer+=chunk;
      if(!/[\r\n]/.test(buffer))return;
      process.stdin.off('data',receive);process.stdin.setRawMode(false);process.stdin.pause();
      try{const data=JSON.parse(buffer.trim());if(!data.access||!data.proof)throw Error();resolve(data)}catch{reject(Error('Invalid site connection'))}
    }
    process.stdin.on('data',receive);
  });
}
export async function uploadCurrent(link){
  if(!link||!existsSync(socialFile))return;
  const payload=await readFile(socialFile,'utf8');
  const r=await fetch(siteOrigin+'/api/social-export',{method:'PUT',redirect:'manual',signal:AbortSignal.timeout(18000),headers:{
    'Content-Type':'application/json','Authorization':'Bearer '+link.access,'X-Export-Proof':link.proof
  },body:payload});
  if(!r.ok)throw Error('Site export HTTP '+r.status);
  const result=await r.json();if(result.updatedAt!==JSON.parse(payload).updatedAt)throw Error('Site export not confirmed');
}
export function startCollector(link){
  let running=false;
  const enabled=existsSync(runner)&&existsSync(env.YICHEN_SKILLS_ROOT);
  async function cycle(){
    if(running||!enabled)return;
    running=true;
    try{
      await new Promise((resolve,reject)=>{
        const child=spawn(runner,['tools/collect-social.py'],{cwd:root,env,windowsHide:true,stdio:'ignore'});
        const limit=setTimeout(()=>child.kill(),240000);
        child.once('error',e=>{clearTimeout(limit);reject(e)});
        child.once('close',code=>{clearTimeout(limit);if(code===0||existsSync(socialFile))resolve();else reject(Error('Collector exit '+code))});
      });
      await uploadCurrent(link);
    }catch(e){console.warn('Social export: '+e.message)}finally{running=false}
  }
  if(enabled){setInterval(cycle,30*60*1000).unref();if(!existsSync(socialFile))void cycle();}
  if(link&&existsSync(socialFile))void uploadCurrent(link).catch(e=>console.warn('Site export: '+e.message));
  return cycle;
}
