import {catalog} from './tools/catalog.mjs';
import {previewDB} from './tools/preview-db.mjs';
import {localSpeechStore,startSpeechWorker} from './tools/speech-worker.mjs';
import http from 'node:http';
import { access,readFile } from 'node:fs/promises';
import { readLink,startCollector,socialFile,speechCache } from './tools/local-social.mjs';
import path from 'node:path';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
process.chdir(fileURLToPath(new URL('.',import.meta.url)));
try{await access('dist/server/index.js')}catch{
  const build=spawn(process.execPath,['build.mjs'],{stdio:'inherit'});const [code]=await once(build,'exit');if(code!==0)process.exit(code);
}
const {default:worker}=await import('./dist/server/index.js');
const port=Number(process.env.PORT||4187);
const connection=await readLink();
const collect=startCollector(connection);
startSpeechWorker(connection);

let lastManual=0;
http.createServer(async(req,res)=>{
  try {
    if(req.method==='GET'&&req.url==='/api/local-catalog'){res.setHeader('Content-Type','application/json; charset=utf-8');res.end(JSON.stringify(await catalog()));return;}
    if(req.url==='/api/progress'){
      const origin='http://'+req.headers.host;
      if(!['http://localhost:'+port,'http://127.0.0.1:'+port].includes(origin)||
         (req.method==='POST'&&req.headers.origin&&req.headers.origin!==origin)){res.writeHead(403);res.end();return}
      let body='';for await(const chunk of req){body+=chunk;if(body.length>50000){res.writeHead(413);res.end();return}}
      const headers={'Content-Type':req.headers['content-type']||''};
      const request=new Request(origin+req.url,{method:req.method,headers,body:req.method==='POST'?body:undefined});
      const result=await worker.fetch(request,{PROGRESS_DB:previewDB,authenticatedUserId:'local-preview'});
      res.writeHead(result.status,Object.fromEntries(result.headers));res.end(await result.text());return;
    }
    if(req.url.startsWith('/api/speech-jobs/')){
      if(req.method==='POST'&&req.headers.origin&&!['http://127.0.0.1:'+port,'http://localhost:'+port].includes(req.headers.origin)){res.writeHead(403);res.end();return}
      const result=await worker.fetch(new Request(new URL(req.url,'http://127.0.0.1:'+port),{method:req.method}),{SOCIAL_DATA:localSpeechStore});
      res.writeHead(result.status,Object.fromEntries(result.headers));res.end(await result.text());return;
    }
    if(req.url==='/api/local-collect'&&req.method==='POST'){
      if(req.headers.origin!=='http://127.0.0.1:'+port&&req.headers.origin!=='http://localhost:'+port){
        res.writeHead(403);res.end();return;
      }
      if(Date.now()-lastManual<60000){res.writeHead(429);res.end();return;}
      lastManual=Date.now();await collect();res.writeHead(204);res.end();return;
    }
    if(req.method==='GET'&&req.url.split('?')[0]==='/social.json'){
      try{
        const data=await readFile(socialFile);
        res.writeHead(200,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store'});res.end(data);return;
      }catch(e){if(e.code!=='ENOENT')throw e}
    }
    const speech=req.url.split('?')[0].match(/^\/(spoken-BV[A-Za-z0-9]{10}\.json)$/);
    if(speech&&req.method==='GET'){
      try{
        const text=await readFile(path.join(speechCache,speech[1]));
        res.writeHead(200,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-cache'});res.end(text);return;
      }catch(e){if(e.code!=='ENOENT')throw e}
    }
    const response=await worker.fetch(new Request(new URL(req.url,'http://127.0.0.1:'+port),{method:req.method}));
    res.writeHead(response.status,Object.fromEntries(response.headers));res.end(Buffer.from(await response.arrayBuffer()));
  }catch{res.writeHead(500);res.end('Request failed');}
}).listen(port,'127.0.0.1',()=>console.log('http://127.0.0.1:'+port));
