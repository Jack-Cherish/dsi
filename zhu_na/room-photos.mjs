import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';

const run=promisify(execFile);
const script=fileURLToPath(new URL('./vision/room_photos.py',import.meta.url));
export async function identifyRooms(post,dir){
  const groups=[post,...post.replies];
  const names=[...new Set(groups.flatMap(part=>part.photos||[]))].filter(f=>/^[a-f0-9]{64}\.(jpg|png|webp|avif|gif)$/.test(f));
  let selected={};
  if(names.length){
    try{
      const {stdout}=await run('python',[script,path.join(dir,'photos'),...names],{windowsHide:true,timeout:65000});
      selected=JSON.parse(stdout);
    }catch{
      post.roomPhotoError='室内图像筛选未完成。请检查本机 Python 和 vision/requirements.txt 中的依赖。';
    }
  }
  for(const part of groups)part.roomPhotos=(part.photos||[]).filter(f=>selected[f]===true);
}
