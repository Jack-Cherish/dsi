import fs from 'node:fs';
import path from 'node:path';

export const WATCH_SOURCES=['wellcee','douban','xhs'];
export const WATCH_LIMITS=Object.freeze({
  defaultIntervalMinutes:5,
  minIntervalMinutes:5,
  maxIntervalMinutes:30,
  maxJitterMs:45000,
  platformMinGapMs:4*60*1000,
  platformMaxPerHour:12,
  failureBaseMs:15*60*1000,
  blockedBaseMs:60*60*1000,
  failureMaxMs:6*60*60*1000,
  blockedMaxMs:12*60*60*1000,
  alertLimit:50
});
const HOUR=60*60*1000;
const sourceNames={wellcee:'Wellcee',douban:'豆瓣小组',xhs:'小红书'};

export const platformName=source=>sourceNames[source]||source;
export const watchCaveat='监听只在本地服务运行期间生效；关闭应用或本机服务后会自动停止，不会在后台常驻。';

export function normalizeIntervalMinutes(value){
  const n=Number(value);
  if(!Number.isFinite(n))return WATCH_LIMITS.defaultIntervalMinutes;
  return Math.min(WATCH_LIMITS.maxIntervalMinutes,Math.max(WATCH_LIMITS.minIntervalMinutes,Math.round(n)));
}
export function nextCheckDelay(minutes,random=Math.random){
  const base=normalizeIntervalMinutes(minutes)*60000;
  const jitter=Math.round((random()*2-1)*Math.min(base*.08,WATCH_LIMITS.maxJitterMs));
  return Math.max(WATCH_LIMITS.minIntervalMinutes*60000,base+jitter);
}
export function failureMode(message=''){
  return /登录|登陆|验证码|验证|访问异常|访问受限|频繁|限制访问|机器人|HTTP\s*(?:401|403|418|429)/i.test(String(message))?'blocked':'error';
}
export function backoffDelay({failures=1,blocked=false,random=Math.random}={}){
  const base=blocked?WATCH_LIMITS.blockedBaseMs:WATCH_LIMITS.failureBaseMs;
  const cap=blocked?WATCH_LIMITS.blockedMaxMs:WATCH_LIMITS.failureMaxMs;
  const exp=Math.max(0,(Number(failures)||1)-1);
  const delay=Math.min(cap,base*2**exp);
  return Math.round(delay*(1+random()*.15));
}
export function platformGate(state={},now=Date.now()){
  if(Number(state.nextAllowedAt)>now)
    return {ok:false,reason:'平台退避中，暂不重试。'};
  if(Number(state.lastAttemptAt) && now-Number(state.lastAttemptAt)<WATCH_LIMITS.platformMinGapMs)
    return {ok:false,reason:'距该平台上次读取不足 4 分钟。'};
  const attempts=(Array.isArray(state.attempts)?state.attempts:[]).filter(t=>Number.isFinite(t) && t>now-HOUR);
  if(attempts.length>=WATCH_LIMITS.platformMaxPerHour)
    return {ok:false,reason:'该平台本小时已达 '+WATCH_LIMITS.platformMaxPerHour+' 次读取上限。'};
  return {ok:true};
}
function matchIdentities(match){
  const groupKey=typeof match?.groupKey==='string' && match.groupKey?match.groupKey:null;
  const key=typeof match?.key==='string' && match.key?match.key:null;
  return {group:groupKey?'g:'+groupKey:null,key:key?'k:'+key:null,groupKey,key};
}
export function isNewMatch(match,seen){
  const ids=matchIdentities(match);
  if(!ids.key && !ids.group)return false;
  if(ids.key && seen.has(ids.key))return false;
  if(ids.group && seen.has(ids.group))return false;
  return true;
}
export function absorbMatch(match,seen){
  const {group,key}=matchIdentities(match);
  if(group)seen.add(group);
  if(key)seen.add(key);
}
export function alertFromMatch(match,now=Date.now()){
  const {group,key,groupKey}=matchIdentities(match);
  return {
    id:group||key||('t:'+now),groupKey,key,
    postId:match.key?String(match.key).replace(/_\d+$/,''):'',
    title:match.title||'未命名房源',source:match.source||'',url:match.url||'',
    rentMin:Number.isFinite(match.rentMin)?match.rentMin:Number.isFinite(match.rent)?match.rent:null,
    rentMax:Number.isFinite(match.rentMax)?match.rentMax:Number.isFinite(match.rent)?match.rent:null,
    rentQuote:match.rentQuote||'',kind:match.kind||'',address:match.address||'',
    minutes:Number.isFinite(match.route?.minutes)?match.route.minutes:null,
    meters:Number.isFinite(match.route?.meters)?match.route.meters:null,
    routeSummary:match.route?.summary||'',score:Number.isFinite(match.score?.total)?match.score.total:null,
    stars:Number.isFinite(match.score?.stars)?match.score.stars:null,rank:Number.isFinite(match.rank)?match.rank:null,
    createdAt:new Date(now).toISOString(),read:false
  };
}
function cleanAlert(a){
  if(!a || typeof a!=='object' || typeof a.id!=='string' || !a.id)return null;
  const rent=n=>Number.isFinite(n)?n:null;
  return {id:a.id.slice(0,300),groupKey:typeof a.groupKey==='string'?a.groupKey.slice(0,220):null,
    key:typeof a.key==='string'?a.key.slice(0,220):null,postId:typeof a.postId==='string'?a.postId.slice(0,220):'',
    title:String(a.title||'未命名房源').slice(0,240),source:String(a.source||'').slice(0,20),url:String(a.url||'').slice(0,500),
    rentMin:rent(a.rentMin),rentMax:rent(a.rentMax),rentQuote:String(a.rentQuote||'').slice(0,200),kind:String(a.kind||'').slice(0,20),
    address:String(a.address||'').slice(0,200),minutes:rent(a.minutes),meters:rent(a.meters),routeSummary:String(a.routeSummary||'').slice(0,300),
    score:rent(a.score),stars:rent(a.stars),rank:rent(a.rank),
    createdAt:Number.isFinite(Date.parse(a.createdAt))?new Date(a.createdAt).toISOString():new Date().toISOString(),
    read:Boolean(a.read)};
}
function readStore(file){
  if(!file)return {};
  try{const value=JSON.parse(fs.readFileSync(file,'utf8'));return value && typeof value==='object'?value:{}}catch{return{}}
}
function writeStore(file,value){
  if(!file)return '';
  try{
    fs.mkdirSync(path.dirname(file),{recursive:true});
    fs.writeFileSync(file+'.tmp',JSON.stringify(value),'utf8');
    fs.renameSync(file+'.tmp',file);
    return '';
  }catch(e){return e.message.split('\n')[0].slice(0,160)}
}
const iso=value=>Number.isFinite(Number(value))?new Date(Number(value)).toISOString():null;

export class WatchEngine{
  constructor({storeFile=null,now=Date.now,random=Math.random}={}){
    this.storeFile=storeFile;this.now=now;this.random=random;
    const saved=readStore(storeFile);
    this.seen=new Set((Array.isArray(saved.seen)?saved.seen:[]).filter(v=>typeof v==='string' && v.length<=300));
    this.alerts=(Array.isArray(saved.alerts)?saved.alerts:[]).map(cleanAlert).filter(Boolean).slice(0,WATCH_LIMITS.alertLimit);
    for(const alert of this.alerts){
      if(alert.groupKey)this.seen.add('g:'+alert.groupKey);
      if(alert.key)this.seen.add('k:'+alert.key);
    }
    this.intervalMinutes=normalizeIntervalMinutes(saved.intervalMinutes);
    this.lastBaselineAt=saved.lastBaselineAt||null;
    this.lastCycleAt=saved.lastCycleAt||null;
    this.cycleCount=Number(saved.cycleCount)||0;
    this.enabled=false;this.status='paused';this.nextCheckAt=null;
    this.platforms={};
    for(const source of WATCH_SOURCES)this.platforms[source]={state:'idle',message:'尚未读取',attempts:[],failures:0,
      lastAttemptAt:0,lastSuccessAt:0,nextAllowedAt:0,skipReason:''};
    this.storeError='';
  }
  save(){
    this.storeError=writeStore(this.storeFile,{version:1,seen:[...this.seen],alerts:this.alerts,intervalMinutes:this.intervalMinutes,
      lastBaselineAt:this.lastBaselineAt,lastCycleAt:this.lastCycleAt,cycleCount:this.cycleCount});
  }
  start(matches,{intervalMinutes=this.intervalMinutes,now=this.now()}={}){
    this.intervalMinutes=normalizeIntervalMinutes(intervalMinutes);
    this.status='listening';this.enabled=true;this.lastBaselineAt=iso(now);
    for(const match of matches||[])absorbMatch(match,this.seen);
    this.save();
  }
  stop(now=this.now()){
    this.enabled=false;this.status='paused';this.nextCheckAt=null;
    this.lastStoppedAt=iso(now);
  }
  evaluate(matches,{now=this.now()}={}){
    const fresh=[];
    for(const match of matches||[]){
      if(isNewMatch(match,this.seen))fresh.push(alertFromMatch(match,now));
      absorbMatch(match,this.seen);
    }
    if(fresh.length)this.alerts=[...fresh,...this.alerts].slice(0,WATCH_LIMITS.alertLimit);
    this.save();
    return fresh;
  }
  markCycle(now=this.now()){
    this.cycleCount++;this.lastCycleAt=iso(now);this.save();
  }
  unread(){return this.alerts.reduce((n,a)=>n+(a.read?0:1),0)}
  markRead(ids){
    const wanted=Array.isArray(ids)?new Set(ids):null;
    let changed=0;
    for(const alert of this.alerts){
      if((!wanted || wanted.has(alert.id)) && !alert.read){alert.read=true;changed++}
    }
    if(changed)this.save();
    return changed;
  }
  canUsePlatform(source,now=this.now()){
    return platformGate(this.platforms[source],now);
  }
  beginPlatform(source,now=this.now()){
    const s=this.platforms[source]||(this.platforms[source]={state:'idle',message:'',attempts:[],failures:0,
      lastAttemptAt:0,lastSuccessAt:0,nextAllowedAt:0,skipReason:''});
    s.state='running';s.message='正在读取…';s.lastAttemptAt=now;s.skipReason='';
    s.attempts=[...(s.attempts||[]).filter(t=>t>now-HOUR),now];
  }
  finishPlatform(source,result,now=this.now()){
    const s=this.platforms[source];
    if(!s)return;
    s.skipReason='';
    const message=String(result?.message||'').split('\n')[0].slice(0,180);
    if(result?.error){
      s.failures=(s.failures||0)+1;
      s.mode=failureMode(message);
      s.state=s.mode==='blocked'?'blocked':'error';
      s.message=message||'本轮读取失败。';
      s.nextAllowedAt=now+backoffDelay({failures:s.failures,blocked:s.mode==='blocked',random:this.random});
    }else{
      s.failures=0;s.state='ok';s.message=message||'读取完成。';s.nextAllowedAt=0;s.lastSuccessAt=now;
    }
  }
  markSkipped(source,reason,now=this.now()){
    const s=this.platforms[source];
    if(!s)return;
    s.skipReason=String(reason||'').slice(0,160);
    s.skippedAt=iso(now);
  }
  clearBackoff(source){
    const s=this.platforms[source];
    if(!s)return;
    s.nextAllowedAt=0;s.failures=0;s.state='idle';s.message='已打开平台登录窗口，等待完成登录。';s.skipReason='';
  }
  platformsPublic(now=this.now()){
    const out={};
    for(const source of WATCH_SOURCES){
      const s=this.platforms[source]||{};
      let state=s.state||'idle',message=s.message||'尚未读取';
      if(s.state!=='running' && Number(s.nextAllowedAt)>now){
        state=s.state==='blocked'?'blocked':'backoff';
        message=(s.state==='blocked'?'平台要求登录或验证，已自动退避。':'读取失败，已自动退避。')+' '+(s.message||'');
      }
      out[source]={state,message:message.slice(0,220),skipReason:s.skipReason||'',
        lastAttemptAt:iso(s.lastAttemptAt),lastSuccessAt:iso(s.lastSuccessAt),nextAllowedAt:iso(s.nextAllowedAt),
        failures:s.failures||0};
    }
    return out;
  }
}
