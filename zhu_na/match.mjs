import {rankingPolicy,scoreListing,rankMatches,listingDay,rankingConfig} from './ranking.mjs';
import {stationFor,pathsTo,estimate,accessOptions,nearestStation,distance} from './metro.mjs';

const female=/(?:只(?:限|招|找|租给|接受|考虑)|仅(?:限|招|租给|接受)|限租?|室友要求[：: ]*)\s*(?:女生|女性|女孩)|全女(?:生|性|合租|室友)|女生合租|限女(?:生|性)?/;
const femaleConflict=/不限女|不限男女|男女不限|性别不限|不限性别|男女均可|女生优先|不(?:限定?|要求|只限?|仅限)女生|男生也可|仅限男|限男/;
const bath=/(?:独立|独享|单独|专用)(?:的)?(?:卫生间|卫浴)|独卫|卫生间(?:独用|独享)/;
const bathConflict=/公卫|共(?:用|享).{0,6}(?:卫生间|卫浴|浴室)|(?:卫浴|卫生间).{0,5}(?:共用|公用)|(?:无|没有|不带|非|不是|不含|不配).{0,3}(?:独卫|独立卫)/;
const words=(text,pattern)=>text.split(/[\n。；;！!]/).map(s=>s.trim()).find(s=>pattern.test(s))?.slice(0,140);
export function details(post,lead) {
  const reply=lead.origin==='回复';
  const text=reply?lead.text:[post.title,lead.text].join('\n');
  const typed=post.source==='wellcee'?lead.kind:text;
  const whole=/整租/.test(typed),shared=/合租/.test(typed)||(!whole && /(?:主卧|次卧)/.test(typed));
  const kind=whole===shared?'':whole?'整租':'合租';
  const mixedRooms=/主卧/.test(text) && /次卧/.test(text) && kind!=='整租';
  const sharedBath=bathConflict.test(text);
  let bathQuote=!sharedBath && !mixedRooms && words(text,bath);
  if(!bathQuote && !sharedBath && kind==='整租')bathQuote=words(text,/[1-9]\d*\s*洗手间/);
  return {text,kind,genderQuote:!femaleConflict.test(text) && words(text,female),bathQuote};
}
function housingAddress(post,lead){
  if(lead.origin!=='回复' && post.source==='wellcee'){
    const location=post.address||lead.loc?.join(' ');
    if(location && lead.loc?.length>1)return location;
  }
  const text=lead.origin==='回复'?lead.text:post.title+'\n'+lead.text;
  // A dedicated address field is preferable to sending a whole post to a map service.
  const address=text.match(/(?:小区名称|小区名|小区|地址|位置)[：:]\s*([\u4e00-\u9fff\w·\-（）()]{3,36})/)?.[1]?.replace(/[（(][^）)]*$/, '');
  if(address && !/^(?:附近|北京[市]?|昌平区?)$/.test(address))return address;
  return '';
}
async function amap(path,params,key){
  const url=new URL('https://restapi.amap.com/v3/'+path);
  url.search=new URLSearchParams({...params,key});
  let data;
  try{
    const res=await fetch(url,{signal:AbortSignal.timeout(8000)});
    if(!res.ok)throw Error();
    data=await res.json();
  }catch{throw Error('高德地图连接失败，请稍后重新匹配。')}
  if(data.status!=='1')throw Error('高德地图返回 '+String(data.infocode||'未知错误')+'，请检查 Web 服务 Key、权限或配额。');
  return data;
}
export async function geocodePlace(place,key){
  const res=await amap('geocode/geo',{address:place.startsWith('北京')?place:'北京市'+place,city:'北京'},key);
  const hits=(res.geocodes||[]).filter(p=>String(p.adcode).startsWith('11') && p.level && !['省','市','区县','乡镇','街道','未知'].includes(p.level) && /^\d+\.\d+,\d+\.\d+$/.test(p.location));
  return hits.length===1?hits[0]:null;
}
async function geocode(place,key){
  return (await geocodePlace(place,key))?.location || null;
}
async function transit(origin,destination,key){
  const result=await amap('direction/transit/integrated',{origin,destination,city:'010',cityd:'010',strategy:'0'},key);
  const list=(result.route?.transits||[]).filter(t=>Number(t.duration)>0).sort((a,b)=>Number(a.duration)-Number(b.duration));
  if(!list.length)return null;
  const t=list[0];
  const legs=(t.segments||[]).flatMap(s=>(s.bus?.buslines||[]).slice(0,1).map(l=>l.name?.split('(')[0])).filter(Boolean);
  const meters=t.distance!=null && String(t.distance).trim()!=='' && Number.isFinite(Number(t.distance))?Number(t.distance):null;
  return {provider:'高德公交导航',meters,minutes:Math.ceil(Number(t.duration)/60),summary:legs.join(' → ')||'步行接驳',basis:'按高德本次返回方案计算，含步行接驳'};
}
function mapLink(from,to,point){
  const url=new URL('https://api.map.baidu.com/direction');
  url.search=new URLSearchParams({origin:from,destination:to,mode:'transit',region:'北京',output:'html',src:'webapp.nearbyrent.local'});
  if(point){url.searchParams.set('destination','latlng:'+point.lat+','+point.lng+'|name:'+to);url.searchParams.set('coord_type','wgs84')}
  return url.href;
}
function optionalNumber(value){
  if(value==null || String(value).trim()==='')return null;
  const n=Number(value);
  return Number.isFinite(n)?n:NaN;
}
export function demandOptions(params){
  const dest=String(params.dest||'').trim();
  if(!dest || dest.length>80)throw Error('请先选择或填写北京通勤目的地。');
  const rawMinutes=optionalNumber(params.minutes);
  const limit=rawMinutes==null?null:rawMinutes;
  if(limit!=null && (!Number.isInteger(limit) || limit<1 || limit>240))throw Error('通勤上限请填写 1–240 分钟，或留空表示不限。');
  const rawMin=optionalNumber(params.rentMin ?? params.minRent ?? params.priceMin);
  const rawMax=optionalNumber(params.rentMax ?? params.maxRent ?? params.priceMax ?? params.cap);
  if(Number.isNaN(rawMin) || Number.isNaN(rawMax))throw Error('月租请填写数字，留空表示不限。');
  const rentMin=rawMin==null?null:rawMin;
  const rentMax=rawMax==null||rawMax<=0?null:rawMax;
  if((rentMin!=null && rentMin<0) || (rentMax!=null && rentMax<0))throw Error('月租区间不能是负数。');
  if(rentMin!=null && rentMax!=null && rentMin>rentMax)throw Error('月租最低不能高于最高。');
  const cap=rentMax??0;
  const kind=params.kind??'';
  if(!['','合租','整租'].includes(kind))throw Error('请选择有效的租住方式。');
  const mode=params.mode||'local';
  if(!['local','amap'].includes(mode))throw Error('请选择有效的导航方式。');
  const online=mode==='amap', key=String(params.key||process.env.AMAP_WEB_KEY||'').trim();
  const point=params.point;
  if(point!=null && (!Number.isFinite(point.lat)||!Number.isFinite(point.lng)||point.lat<39.40||point.lat>41.08||point.lng<115.4||point.lng>117.55))throw Error('请在北京范围内选点。');
  const near=point?nearestStation(point):null;
  const destStation=near?.station||stationFor(dest);
  if(!online && near?.meters>2500)throw Error('选点距最近地铁站超过 2.5 公里。可改选地点，或切换高德公交导航。');
  if(online && !key)throw Error('高德公交导航需要 Web 服务 Key，请填写后匹配。');
  if(!online && !destStation)throw Error('本地估算需要北京地铁站名。可选择办公地点附近的站，或切换高德公交导航填写办公地址。');
  return {dest,limit,rentMin,rentMax,cap,female:!!params.female,bath:!!params.bath,kind,online,key,point,near,destStation,policy:rankingPolicy(params.priority||'balanced',cap)};
}
function listingAgeDays(post,lead,now){
  const date=listingDay(lead.origin==='回复'?lead.date:post.date,post.seen);
  return date==null?null:Math.floor((now+8*3600000)/86400000)-date;
}
function rentFits(lead,rentMin,rentMax){
  if(rentMin==null && rentMax==null)return true;
  if(!lead.rent)return false;
  if(rentMin!=null && lead.rent.min<rentMin)return false;
  if(rentMax!=null && lead.rent.max>rentMax)return false;
  return true;
}
function mapPointFor(post,lead){
  if(post.geo && Number.isFinite(post.geo.lat) && Number.isFinite(post.geo.lng)){
    return {lat:post.geo.lat,lng:post.geo.lng,precision:'exact',label:post.address||post.title};
  }
  const stop=(lead.nearbyMetro||[]).find(s=>Number.isFinite(s.meters)) || (lead.nearbyMetro||[])[0];
  const station=stop?stationFor(stop.name):null;
  if(station?.coordinate)return {lat:station.coordinate.lat,lng:station.coordinate.lng,precision:'station',label:stop.name+'站'};
  return null;
}
const adminOnly=/^(?:北京市?|东城区?|西城区?|朝阳区?|海淀区?|丰台区?|石景山区?|门头沟区?|房山区?|通州区?|顺义区?|昌平区?|大兴区?|怀柔区?|平谷区?|密云区?|延庆区?)$/;
function normalizedPlace(post,lead){
  const address=String(post.address||'').replace(/^北京市?/,'').replace(/^(?:东城|西城|朝阳|海淀|丰台|石景山|门头沟|房山|通州|顺义|昌平|大兴|怀柔|平谷|密云|延庆)(?:区)?/,'').replace(/[\s·•\-—|｜]+/g,'');
  if(address.length>=2)return address;
  const loc=(lead.loc||[]).map(v=>String(v).replace(/站$/,'')).filter(v=>v && !adminOnly.test(v));
  return loc[0]||'';
}
export function dedupeKey(candidate){
  const rent=candidate.lead.rent?.max;
  if(!Number.isFinite(rent))return null;
  const place=normalizedPlace(candidate.post,candidate.lead);
  if(place.length<2)return null;
  return place+'|'+Math.round(rent/100)+'|'+(candidate.info.kind||'');
}
function fieldCompleteness(candidate){
  let n=0;
  if(candidate.post.address)n+=2;
  if(candidate.post.geo)n+=2;
  if(candidate.lead.rent)n++;
  if(candidate.post.photos?.length || candidate.post.roomPhotos?.length)n++;
  if(candidate.lead.nearbyMetro?.length)n++;
  if(candidate.info.kind)n++;
  if(candidate.route?.provider)n++;
  if(candidate.post.body)n++;
  return n;
}
function dedupeCandidates(candidates){
  const groups=new Map(), singles=[];
  for(const candidate of candidates){
    const key=dedupeKey(candidate);
    if(!key){singles.push(candidate);continue}
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(candidate);
  }
  const out=[...singles];
  for(const group of groups.values()){
    const sources=new Set(group.map(c=>c.post.source));
    if(sources.size<2){out.push(...group);continue}
    out.push(group.slice().sort((a,b)=>fieldCompleteness(b)-fieldCompleteness(a) || b.score.total-a.score.total || a.key.localeCompare(b.key,'en'))[0]);
  }
  return out;
}
export async function match(posts,params,resolvedEndpoint=null){
  const {dest,limit,rentMin,rentMax,cap,female,bath,kind,online,key,point,near,destStation,policy}=demandOptions(params);
  const now=Date.now();
  const stationLabel=point?dest:destStation?destStation.nameZh+'地铁站':dest;
  let endpoint=null;
  if(online)endpoint=resolvedEndpoint || (point?(await amap('assistant/coordinate/convert',{locations:point.lng.toFixed(6)+','+point.lat.toFixed(6),coordsys:'gps'},key)).locations:await geocode(stationLabel,key));
  if(online && !endpoint)throw Error('高德未能唯一定位目的地，请补充区、街道和门牌号。');
  const tree=online?null:pathsTo(destStation), cache=new Map(), candidates=[], journeys={};
  const stats={total:0,other:0,policy:0,stale:0,unknownRoute:0,overTime:0,duplicates:0};
  const maxAge=rankingConfig.hardFilters.maxListingAgeDays;
  for(const post of posts)for(const [i,lead] of post.leads.entries()){
    stats.total++;
    if(lead.status!=='出租线索'){stats.other++;continue}
    const info=details(post,lead);
    const age=listingAgeDays(post,lead,now);
    if(age!=null && age>maxAge){stats.stale++;continue}
    if(!rentFits(lead,rentMin,rentMax) || (kind && kind!==info.kind) || (female && !info.genderQuote) || (bath && !info.bathQuote)){
      stats.policy++;continue;
    }
    let address=housingAddress(post,lead);
    const fromReply=lead.origin==='回复';
    let approach;
    if(online && !address){
      approach=accessOptions(post,info.text,fromReply)[0];
      if(approach)address=approach.station.nameZh+'地铁站';
    }
    let route;
    if(online && address){
      if(!cache.has(address)){
        const start=await geocode(address,key);
        cache.set(address,start===endpoint?{provider:'高德位置匹配',minutes:0,meters:0,summary:'地图起终点重合',basis:'起终点定位到同一位置'}:start?await transit(start,endpoint,key):null);
      }
      route=cache.get(address);
      if(route && approach)route={...route,minutes:route.minutes+approach.walk,meters:route.meters==null?null:route.meters+approach.walkMeters,provider:'高德公交＋进站估算',accessEvidence:approach.accessEvidence,basis:approach.basis+'，约'+approach.walk+'分钟；从'+address+'起使用高德导航'};
    }else if(!online)route=estimate(post,info.text,fromReply,destStation,tree);
    if(!online && point){
      const walk=Math.ceil(near.meters*1.3/75);
      if(route)route={...route,minutes:route.minutes+walk,meters:route.meters+Math.round(near.meters*1.3),summary:route.summary+' → 地图选点',basis:route.basis+'；从'+destStation.nameZh+'站步行至选点约'+walk+'分钟'};
      if(!fromReply && post.geo){
        const direct=Math.ceil(distance(post.geo,point)*1.3/75);
        if(direct<=35 && (!route||direct<route.minutes))route={minutes:direct,meters:Math.round(distance(post.geo,point)*1.3),provider:'步行估算',summary:'房源 → 地图选点',basis:'按两点位置及步行绕行系数估算',origin:address};
      }
    }
    if(!route){stats.unknownRoute++;continue}
    if(limit!=null && route.minutes>limit){stats.overTime++;continue}
    const matchKey=post.id+'_'+i;
    journeys[matchKey]={...route,url:mapLink(address||route.origin,stationLabel,point),fromStation:!!approach||!address};
    const rent=lead.rent?.max??null;
    candidates.push({key:matchKey,post,lead,route:journeys[matchKey],address:post.address||lead.loc.join(' · '),
      evidence:[info.kind,female&&info.genderQuote,bath&&info.bathQuote].filter(Boolean),
      info,mapPoint:mapPointFor(post,lead),rent,score:scoreListing(post,lead,route,limit,cap,policy,now)});
  }
  const unique=dedupeCandidates(candidates);
  stats.duplicates=candidates.length-unique.length;
  rankMatches(unique,policy);
  const destPoint=point?{...point,precision:'exact',label:dest}:destStation?.coordinate?{lat:destStation.coordinate.lat,lng:destStation.coordinate.lng,precision:'station',label:destStation.nameZh+'站'}:null;
  return {
    matches:unique.map(c=>({key:c.key,rank:c.rank,tieBreak:c.tieBreak,title:c.post.title,source:c.post.source,url:c.post.url,
      rent:c.rent,rentMin:c.lead.rent?.min??null,rentMax:c.lead.rent?.max??null,rentQuote:c.lead.rent?.quote||'',
      kind:c.info.kind,female:Boolean(c.info.genderQuote),bath:Boolean(c.info.bathQuote),address:c.address,
      mapPoint:c.mapPoint,route:c.route,evidence:c.evidence,score:c.score})),
    journeys:Object.fromEntries(unique.map(c=>[c.key,c.route])),stats,dest:stationLabel,mode:online?'amap':'local',
    limit,rentMin,rentMax,cap,policy,destPoint
  };
}
