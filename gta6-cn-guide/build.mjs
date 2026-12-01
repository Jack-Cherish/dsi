import {topics} from './src/play-guides.js';
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
const src = new URL('./src/',import.meta.url);
const media = {html:'text/html; charset=utf-8', js:'text/javascript; charset=utf-8', css:'text/css; charset=utf-8', json:'application/json; charset=utf-8', svg:'image/svg+xml', webp:'image/webp'};
const assets = {};
for (const file of await readdir(src)) {
  const ext=path.extname(file).slice(1);
  if (!(ext in media) || file.startsWith('spoken-')) continue;
  const bytes=await readFile(new URL(file,src));
  assets['/'+file]={type:media[ext],body:bytes.toString(ext==='webp'?'base64':'utf8'),binary:ext==='webp'};
}
assets['/html2canvas.min.js']={type:media.js,binary:false,body:await readFile(new URL('./node_modules/html2canvas/dist/html2canvas.min.js',import.meta.url),'utf8')};
const snapshot=JSON.parse(assets['/feed.json'].body);
const feedSource=(await readFile(new URL('feed.mjs',src),'utf8')).replace(/^import snapshot[^\n]+\n/,'')
  .replace('export async function getFeed','async function getFeed');
const socialRuntime=await readFile(new URL('social-store.mjs',src),'utf8');
const speechRuntime=await readFile(new URL('speech-jobs.mjs',src),'utf8');
const webSearchSource=await readFile(new URL('web-search.mjs',src),'utf8');
const cloudSearchSource=(await readFile(new URL('guide-index.mjs',src),'utf8')).replace(/^export /gm,'');
const progressSource=await readFile(new URL('progress-api.mjs',src),'utf8');
const progressKeys=[...JSON.parse(assets['/missions.json'].body).missions.map(m=>'mission/'+m.id),...topics.flatMap(t=>t.articles.map(a=>'guide/'+a.id))];
const handler = `export default {
  async fetch(request,env={},ctx) {
    const path=new URL(request.url).pathname;
    if(path.startsWith('/api/speech-jobs/')||path==='/api/speech-worker'||path.startsWith('/api/speech-worker/'))return speechJobs(request,env.SOCIAL_DATA,path,env.EXPORT_PROOF_SHA256);
    const speechUpload=path.match(/^\\/api\\/speech-export\\/(BV[A-Za-z0-9]{10})$/);
    if(speechUpload)return saveSocial(request,env.SOCIAL_DATA,speechUpload[1],env.EXPORT_PROOF_SHA256);
    if(env.SOCIAL_DATA && path==='/social.json' && request.method==='GET'){
      const entry=await env.SOCIAL_DATA.get('social.json');
      if(entry)return new Response(entry.body,{headers:{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store'}});
    }
    if(path==='/api/progress')return progressAPI(request,env.PROGRESS_DB,env.authenticatedUserId);
    if(path==='/api/social-export')return saveSocial(request,env.SOCIAL_DATA,undefined,env.EXPORT_PROOF_SHA256);
    if(!['GET','HEAD'].includes(request.method))return new Response('Method not allowed',{status:405,headers:{Allow:'GET, HEAD'}});
    const url=new URL(request.url);
    if(url.pathname==='/api/web-search')return searchFromCloud(request,env.SOCIAL_DATA,ctx);
    if(url.pathname==='/api/feed'){
      const data=await getFeed();
      return new Response(request.method==='HEAD'?null:JSON.stringify(data),{headers:{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store'}});
    }
    const asset=assets[url.pathname==='/'?'/index.html':url.pathname];
    if(!asset && env.SOCIAL_DATA && /^\\/spoken-BV[A-Za-z0-9]{10}\\.json$/.test(path)){
      const speech=await env.SOCIAL_DATA.get(path.slice(1));
      if(speech)return new Response(request.method==='HEAD'?null:speech.body,{headers:{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-cache'}});
    }
    if(!asset)return new Response('Not found',{status:404});
    const body=asset.binary?Uint8Array.from(atob(asset.body),c=>c.charCodeAt(0)):asset.body;
    return new Response(request.method==='HEAD'?null:body,{headers:{'Content-Type':asset.type,'X-Content-Type-Options':'nosniff','Cache-Control':asset.binary?'public, max-age=86400':'no-cache'}});
  }
}`;
await mkdir('dist/server',{recursive:true});
await writeFile('dist/server/index.js','const assets='+JSON.stringify(assets)+';\nconst snapshot='+JSON.stringify(snapshot)+';\n'+feedSource+'\n'+socialRuntime+'\n'+speechRuntime+'\n'+webSearchSource+'\n'+cloudSearchSource+'\nconst allowedProgressItems=new Set('+JSON.stringify(progressKeys)+');\n'+progressSource+'\n'+handler);
console.log('Built server with '+Object.keys(assets).length+' assets.');
