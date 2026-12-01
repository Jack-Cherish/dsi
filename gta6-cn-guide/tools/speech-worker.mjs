import { mkdir, readFile, writeFile, rename, readdir, rm } from 'node:fs/promises';
import { randomUUID } from 'node:crypto';
import { createInterface } from 'node:readline';
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { speechCache,siteOrigin,socialFile } from './local-social.mjs';

const root=fileURLToPath(new URL('../',import.meta.url));
const directory=path.join(speechCache,'jobs');
const keyFile=key=>path.join(directory,key.replace('/','_'));
export const localSpeechStore={
  async get(key){
    try{
      const body=await readFile(key==='social.json'?socialFile:keyFile(key),'utf8');
      return {body,json:()=>JSON.parse(body)};
    }catch(e){if(e.code!=='ENOENT')throw e; if(/^full\/(BV[A-Za-z0-9]{10}|[0-9]{12,24})-p[0-9]+$/.test(key)){try{const body=await readFile(path.join(root,'transcripts',key.replace('/','_')),'utf8');return {body,json:()=>JSON.parse(body)}}catch(err){if(err.code!=='ENOENT')throw err}}return null}
  },
  async put(key,body){
    await mkdir(directory,{recursive:true});
    const stage=keyFile(key)+'.'+randomUUID();
    await writeFile(stage,body);await rename(stage,keyFile(key));
  },
  async delete(key){await rm(keyFile(key),{force:true})},
  async list({prefix}){
    await mkdir(directory,{recursive:true});
    return {objects:(await readdir(directory)).filter(f=>f.startsWith(prefix.replace('/','_'))&&!f.includes('.')).map(f=>({key:f.replace('_','/')}))};
  }
};
const localJobs={
  async list(){return (await localSpeechStore.list({prefix:'queue/'})).objects.map(x=>x.key.slice(6))},
  async update(key,state,result){
    if(result)await localSpeechStore.put('full/'+key,JSON.stringify(result));
    await localSpeechStore.put('status/'+key,JSON.stringify({state}));
    if(['ready','failed'].includes(state))await localSpeechStore.delete('queue/'+key);
  }
};
function remoteJobs(link){
  async function call(suffix,body){
    const res=await fetch(siteOrigin+'/api/speech-worker'+suffix,{
      method:body?'PUT':'GET',redirect:'manual',signal:AbortSignal.timeout(20000),
      headers:{'Content-Type':'application/json','Authorization':'Bearer '+link.access,'X-Export-Proof':link.proof},
      body:body&&JSON.stringify(body)
    });
    if(!res.ok)throw Error('Speech queue HTTP '+res.status);
    return body?null:res.json();
  }
  return {list:()=>call(''),update:(key,state,result)=>call('/'+key,{state,result})};
}
async function extract(key,jobs){
  const python=path.resolve(speechCache,'../transcribe-env/Scripts/python.exe');
  await jobs.update(key,'loading');
  const child=spawn(python,['tools/transcribe-bili.py',key],{cwd:root,windowsHide:true,stdio:['ignore','pipe','ignore'],env:{...process.env,PYTHONIOENCODING:'utf8'}});
  let progress=Promise.resolve();
  createInterface({input:child.stdout}).on('line',line=>{
    if(line==='transcribing')progress=jobs.update(key,'transcribing').catch(()=>{});
  });
  let result;
  try{
    const code=await new Promise((resolve,reject)=>{child.once('error',reject);child.once('close',resolve)});
    if(code!==0)throw Error('Transcription failed');
    result=JSON.parse(await readFile(path.join(speechCache,'full-'+key+'.json'),'utf8'));
  }catch{
    await progress;await jobs.update(key,'failed');return;
  }
  await progress;await jobs.update(key,'ready',result);
}
export function startSpeechWorker(link){
  let running=false;
  const queues=link?[localJobs,remoteJobs(link)]:[localJobs];
  async function cycle(){
    if(running)return;
    running=true;
    try{
      for(const jobs of queues){
        try{
          const [key]=await jobs.list();
          if(key&&/^(BV[A-Za-z0-9]{10}|\d{12,24})-p[1-9]\d{0,3}$/.test(key))await extract(key,jobs);
        }catch(e){console.warn('Speech worker:',e.message)}
      }
    }finally{running=false}
  }
  void cycle();setInterval(cycle,6000).unref();
}
