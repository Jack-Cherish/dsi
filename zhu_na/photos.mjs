import {createHash,randomUUID} from 'node:crypto';
import {mkdir,writeFile,rename,stat,rm} from 'node:fs/promises';
import path from 'node:path';

const maxBytes=12*1024*1024;
export const mime={jpg:'image/jpeg',png:'image/png',webp:'image/webp',avif:'image/avif',gif:'image/gif'};
export function photoURL(raw,source){
  try{
    const u=new URL(raw);
    const domain={xhs:'xhscdn.com',douban:'doubanio.com',wellcee:'wellcee.com'}[source];
    if(!domain)return '';
    if(!['https:','http:'].includes(u.protocol)||u.port||u.username||u.password||!(u.hostname===domain||u.hostname.endsWith('.'+domain))) return '';
    u.hash='';
    return u.href;
  }catch{return ''}
}
export function imageExtension(b){
  if(b.length<16)return '';
  if(b.subarray(0,3).equals(Buffer.from([255,216,255])))return 'jpg';
  if(b.subarray(0,8).equals(Buffer.from([137,80,78,71,13,10,26,10])))return 'png';
  if(b.toString('ascii',0,4)==='RIFF' && b.toString('ascii',8,12)==='WEBP')return 'webp';
  if(['GIF87a','GIF89a'].includes(b.toString('ascii',0,6)))return 'gif';
  if(b.toString('ascii',4,8)==='ftyp' && /avif|avis/.test(b.toString('ascii',8,32)))return 'avif';
  return '';
}

// This function runs inside the page. Only look inside the post or a single reply.
export function findPhotoCandidates({source,comments}){
  const d=source==='douban';
  const scope='.comment-item,.sub-comment-item';
  const profileId=link=>link?.getAttribute('href')?.match(/\/user\/profile\/([a-z\d]+)(?:[/?#]|$)/i)?.[1];
  const ownerId=comments&&!d?profileId([...document.querySelectorAll('#noteContainer .author-wrapper .info a.name[href*="/user/profile/"],.note-container > .author a.name[href*="/user/profile/"],.author-container .author-wrapper .info a.name[href*="/user/profile/"]')].find(a=>!a.closest(scope))):null;
  const items=comments?[...document.querySelectorAll(d?'#comments .comment-item,ul.topic-reply li.comment-item':'.comments-container .comment-item,.comments-container .sub-comment-item,.comment-list .comment-item')]:[document];
  const selectors=comments?(d?'.reply-doc .image-container img,.reply-doc .reply-content img,.reply-doc > p img,.reply-doc .reply-image img,.reply-doc .reply-img img':'.comment-picture img,.comment-image img,.comment-pictures img,.comment-img img,.content img'):
    (d?'#link-report img,.topic-richtext img,.topic-doc #horizontal-root .photo-img img':'.note-slider-img,.note-slider .swiper-slide img,.media-container .swiper-slide img,.note-container .swiper-slide img,.note-container .media-container img,.note-image-container img');
  return items.map(root=>{
    const result=[];
    for(const n of root.querySelectorAll(selectors)){
      if(n.closest('.avatar,.author,.emoji,.sticker,blockquote,.reply-quote,.quote,.swiper-slide-duplicate') || /emoji|avatar|emoticon/i.test(n.className||'') || /表情|头像/.test(n.alt||''))continue;
      if(comments && n.closest('.comment-item,.sub-comment-item')!==root)continue;
      const bg=n.style.backgroundImage || (n.tagName!=='IMG'?getComputedStyle(n).backgroundImage:'');
      const bgUrl=bg?.match(/url\(["']?(.*?)["']?\)/)?.[1];
      const choices=d?[n.currentSrc,n.getAttribute('data-original'),n.getAttribute('data-src'),n.getAttribute('src')]:[n.getAttribute('data-original'),n.getAttribute('data-src'),n.getAttribute('data-lazy-src'),n.currentSrc,n.getAttribute('src'),bgUrl];
      for(const raw of choices){
        if(!raw || /^data:|^blob:/i.test(raw))continue;
        let u;try{u=new URL(raw,document.baseURI)}catch{continue}
        if(!/^(https?:)$/.test(u.protocol)||/\/avatar\/|\/icon\/|\/emoji\/|\/emoticons?\/|\/smilies\/|spacer\.gif|blank\.gif/i.test(u.pathname))continue;
        if(!result.includes(u.href))result.push(u.href);
        break;
      }
    }
    if(!result.length && !comments && !d){
      for(const m of document.querySelectorAll('meta[property="og:image"]')){
        if(m.content&&!result.includes(m.content))result.push(m.content);
      }
    }
    if(!comments)return result;
    const content=root.querySelector(d?'.reply-content,.reply-doc > p':'.comment-inner-container .content,.content');
    const clone=content?.cloneNode(true);
    clone?.querySelectorAll('blockquote,.reply-quote,.quote,.pubtime,.reply-to').forEach(n=>n.remove());
    const row={text:(clone?.textContent||'').trim().slice(0,2200),date:root.querySelector(d?'.pubtime,.pub-date,time':'.date,time')?.textContent.trim()||'',photoCandidates:result};
    if(d){
      const peopleId=a=>a?.getAttribute('href')?.match(/\/people\/([^/?#]+)/)?.[1];
      const owner=peopleId(document.querySelector('.topic-doc h3 a[href*="/people/"],#topic-content .user-face a[href*="/people/"]'));
      const writer=peopleId(root.querySelector('.reply-doc h4 a[href*="/people/"],.user-face a[href*="/people/"]'));
      row.authorProof=owner && owner===writer?'主页一致':'';
    }else{
      const own=sel=>[...root.querySelectorAll(sel)].find(n=>n.closest(scope)===root);
      const writer=profileId(own('.author a.name[href*="/user/profile/"],.avatar a[href*="/user/profile/"]'));
      const badge=own('.author .xhs-tag-author')?.textContent.trim()==='作者';
      row.authorProof=ownerId && writer ? (ownerId===writer?'主页一致':'') : badge?'平台作者标记':'';
      row.commentId=root.id||'';
      const parent=root.closest('.parent-comment')?.querySelector('.comment-item');
      // A thread root is a direct parent only when the reply does not address another user.
      if(parent && parent!==root && !own('.content a,.reply-to') && !/^回复/.test(row.text))
        row.question=parent.querySelector('.comment-inner-container .content,.content')?.textContent.trim().slice(0,160)||'';
    }
    return row;
  });
}

export async function cachePhotos(post,client,responses,dir){
  const folder=path.join(dir,'photos');await mkdir(folder,{recursive:true});
  const resolved=new Map();let requests=0;
  const referer=new URL(post.url).origin+'/';
  async function load(url){
    const response=responses.get(url);
    let fetched;
    try{
      let r=response,b;
      if(r){
        if(!r.ok() || Number(r.headers()['content-length'])>maxBytes)return '';
        b=await r.body().catch(()=>null);
      }
      if(!b)r=fetched=await client.get(url,{headers:{Referer:referer},timeout:5500,maxRedirects:0});
      if(!r.ok() || Number(r.headers()['content-length'])>maxBytes || !/^image\//i.test(r.headers()['content-type']||''))return '';
      b??=await r.body();
      const ext=imageExtension(b);
      if(!ext||b.length>maxBytes)return '';
      const file=createHash('sha256').update(b).digest('hex')+'.'+ext;
      const dest=path.join(folder,file);
      if((await stat(dest).catch(()=>null))?.size!==b.length){
        const tmp=dest+'.'+randomUUID()+'.tmp';
        try{await writeFile(tmp,b,{flag:'wx'});await rename(tmp,dest)}
        finally{await rm(tmp,{force:true})}
      }
      return file;
    }catch{return ''}finally{await fetched?.dispose()}
  }
  for(const item of [post,...post.replies]){
    item.photos=[];item.photoMisses=0;
    for(const raw of new Set(item.photoCandidates||[])){
      const url=photoURL(raw,post.source);
      if(!url)continue;
      if(!resolved.has(url)){
        if(requests>=24){item.photoLimited=true;break}
        requests++;resolved.set(url,await load(url));
      }
      const file=resolved.get(url);
      if(!file)item.photoMisses++;
      else if(!item.photos.includes(file))item.photos.push(file);
    }
    delete item.photoCandidates;
  }
}
