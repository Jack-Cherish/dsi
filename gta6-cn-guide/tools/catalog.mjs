import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {readFile,readdir} from 'node:fs/promises';
import {DatabaseSync} from 'node:sqlite';
import {fileURLToPath} from 'node:url';
import {cars} from '../src/car-data.js';
import {topics,topicSources} from '../src/play-guides.js';
import {douyinPicks} from '../src/douyin-picks.js';
const src=new URL('../src/',import.meta.url),work=pathToFileURL(path.resolve(process.env.GUIDE_LOCAL_WORK || '.local') + path.sep);
const read=(base,name)=>readFile(new URL(name,base),'utf8'), json=async(base,name)=>JSON.parse(await read(base,name));
const site='http://127.0.0.1:'+(process.env.PORT||4187);
export async function catalog(){
 const sets=[]; function add(name,place,note,rows=[],href=''){sets.push({name,place,note,rows,href})}
 const missions=await json(src,'missions.json'), guides=await json(src,'guide-index.json'), snap=await json(src,'feed.json'), mapped=new Map(missions.missions.map(m=>[m.id,m]));
 const unique=new Map();for(const page of guides)for(const row of page.rows){if(!unique.has(row.url))unique.set(row.url,{...row,目录页:page.url})}
 add('全网攻略搜索索引','src/guide-index.json → R2 / guide-web-index-v1','这里列出随站发布的去重索引，来自 3DM 和游民星空。线上索引按需刷新，缓存期 4 小时。', [...unique.values()],site+'/guide-index.json');
 add('站内搜索','浏览器内存 · missions.json / play-guides.js / 当前快讯','按任务名、角色、章节、玩法步骤与资讯标题匹配。下方对应数据集可以检索原记录。',[],site+'/#home');
 add('全网搜索接口','/api/web-search?q=… · 服务进程内存','合并攻略索引、游民星空站内检索和外部搜索结果；外部查询结果在进程内短期缓存。页面上方可输入关键词并选择「搜全网攻略」。',[],site+'/api/web-search?q='+encodeURIComponent('车库'));
 let feed;try{const r=await fetch(site+'/api/feed',{signal:AbortSignal.timeout(14000)});if(r.ok)feed=await r.json()}catch{}
 add('热门攻略、最新攻略与资讯','/api/feed · 内存缓存','游民星空专题；成功抓取后缓存 5 分钟。此次接口状态：'+(feed?.status||'暂不可用')+'。',feed?.items||[],site+'/api/feed');
 add('首页快讯备用数据','src/feed.json','随版本保存的快照，供首页首次加载和采集失败时使用。',snap.items,site+'/feed.json');
 add('章节目录','src/missions.json → chapters','章节摘要和重点任务。',missions.chapters,site+'/missions.json');
 add('章节任务与支线提醒','src/missions.json → missions','主线、支线、步骤、前置条件和攻略出处。',missions.missions.map(x=>({...x,章节:missions.chapters.find(c=>c.id===x.chapter)?.title})),site+'/missions.json');
 add('玩法分类清单','src/play-guides.js','穿搭、买车、赚钱等清单及参考攻略。',topics.flatMap(t=>t.articles.map(a=>({...a,分类:t.name,来源:topicSources(a,mapped.get(a.mission))}))),site+'/#lists');
 add('车型与选车攻略','src/car-data.js / src/car-*.webp','车辆、版本、登记费、储物和实机图片。',cars.map(c=>({...c,title:c.name,图片:site+'/car-'+c.id+'.webp'})),site+'/#cars');
 const map=JSON.parse((await read(src,'map.html')).match(/<script id="map-data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
 add('地图收集点与底图','src/map.html → map-data','点位数据含地图坐标。底图另含陆地、道路和区域几何数据。',map.points.map(([id,kind,x,y,title,district,note])=>({id,title,类别:map.kinds[kind],x,y,district,note,url:'https://fbritoferreira.github.io/gta6/l/'+id+'/'})),site+'/#map');
 const social=await json(src,'social.json');for(const [platform,title] of Object.entries({douyin:'抖音',bilibili:'B 站',xiaohongshu:'小红书'})){
 const p=social.platforms[platform];add(title+'采集结果','src/social.json → '+platform,'本机采集导出；云端使用 R2 / social.json。采集状态：'+p.status+'。',p.items,site+'/social.json')}
 add('抖音推荐清单','src/douyin-picks.js','人工整理的公开视频链接与日期。',douyinPicks.items);
 const speech=await json(src,'speech-catalog.json');add('口播稿分集目录','src/speech-catalog.json','分集是可请求转写的条目。已有转写内容另列。',[...Object.entries(speech.parts).flatMap(([id,titles])=>titles.map((title,i)=>({id,title,分集:i+1}))),...speech.douyin.map(id=>({id,title:'抖音 '+id,分集:1}))],site+'/speech-catalog.json');
 for(const [base,label,location,pattern] of [[src,'随站转写文件','src/spoken-*.json',/^spoken-.*\.json$/],[new URL('speech-cache/',work),'本机转写结果','work/speech-cache/',/^(full-|spoken-).*\.json$/]]){
 const entries=[];for(const file of await list(base)){if(!pattern.test(file))continue;const s=await json(base,file);entries.push({title:file,时长:s.duration,分段数:s.segments?.length||0,文本:s.segments,来源:s.source})}
 add(label,location,'按文件列出，可搜已转写的文字。空分段保留原样。',entries)}
 const jobs=new URL('speech-cache/jobs/',work), names=await list(jobs);
 const jr=[];for(const n of names.filter(x=>/^(queue_|status_|full_)/.test(x))){const val=await json(jobs,n);jr.push({title:n,状态:val.state,分段数:val.segments?.length})}
 add('转写队列、状态与结果对象','work/speech-cache/jobs/ · R2 / queue/、status/、full/','下表是本机任务对象；R2 对同类对象使用前缀分组。',jr);
 const older=[];for(const n of names.filter(x=>x.startsWith('web-hits_'))){const p=await json(jobs,n);for(const hit of p.data?.items||[])older.push({...hit,查询:p.data.query,缓存文件:n})}
 add('本机历史搜索缓存','work/speech-cache/jobs/web-hits_*','本机已有的旧版搜索缓存文件。当前搜索优先读取攻略索引。',older);
 const db=new DatabaseSync(process.env.GUIDE_PREVIEW_DB || path.resolve('.local/preview-data/progress.sqlite'),{readOnly:true});try{add('本机玩家进度','SQLite / work/preview-data/progress.sqlite / progress_marks','每次打开目录时读取本机数据库。',db.prepare("select substr(owner,1,8)||'…' owner,item,checked,stamp from progress_marks").all(),site+'/#progress')}finally{db.close()}
 add('浏览器玩家进度与待同步修改','攻略站来源下的 localStorage','第一版将进度保存在浏览器；升级版还保存待同步修改和本地副本。不同浏览器和站点地址分别保存。',[],site+'/#progress');
 add('线上对象存储','Cloudflare R2 / SOCIAL_DATA','按程序实际读写的键列出用途；这是键名目录，未枚举线上桶内的全部文件。',[{title:'guide-web-index-v1',用途:'云端搜索索引'},{title:'social.json',用途:'三平台采集结果'},{title:'spoken-*.json',用途:'已上传的口播稿'},{title:'queue/、status/、full/',用途:'按分集生成的转写任务与结果'}]);
 return sets;
}

async function list(dir){try{return await readdir(dir)}catch(e){if(e.code==='ENOENT')return [];throw e}}
