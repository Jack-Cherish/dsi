import net from 'node:net';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {spawn} from 'node:child_process';
const root=path.dirname(fileURLToPath(import.meta.url));
process.chdir(root);
process.env.GUIDE_LOCAL_WORK ||= path.join(root,'.local');
process.env.GUIDE_PREVIEW_DB ||= path.join(root,'.local','preview-data','progress.sqlite');
async function available(port){
  const probe=net.createServer();
  return new Promise(resolve=>{
    probe.once('error',()=>resolve(false));
    probe.listen(port,'127.0.0.1',()=>probe.close(()=>resolve(true)));
  });
}
let port=Number(process.env.PORT || 4287);
while(!(await available(port)))port++;
process.env.PORT=String(port);
await import('./server.mjs');
const address='http://127.0.0.1:'+port;
console.log('攻略站首页 '+address+'/');
console.log('攻略站数据目录 '+address+'/data-directory.html');
if(process.platform==='win32'&&!process.env.GUIDE_NO_BROWSER)spawn('explorer.exe',[address+'/'],{windowsHide:true}).unref();
