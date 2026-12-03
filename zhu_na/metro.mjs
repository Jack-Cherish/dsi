import {readFileSync} from 'node:fs';

const network = JSON.parse(readFileSync(new URL('./data/beijing-network.json', import.meta.url)));
const stations = network.stations.filter(s => s.status === 'open');
const byName = new Map(stations.map(s => [s.nameZh, s]));
export const stationNames = [...byName.keys()].sort((a,b) => a.localeCompare(b,'zh-CN'));
const districtNames = new Map(network.districts.filter(d => d.provinceNameZh === '北京市').map(d => [d.id, d.nameZh]));
export function districtsFor(names) {
  return [...new Set(names.flatMap(name => (byName.get(name)?.districtIds || []).map(id => districtNames.get(id))).filter(Boolean))];
}
export const stationFor = name => byName.get(name) || byName.get(name.replace(/(?:地铁)?站$/, ''));
const nodes = new Map();
const atStation = new Map();
const lineNames = new Map(network.lines.map(l => [l.id,l.nameZh]));
for (const n of network.lineStations.filter(s => s.status === 'open')) {
  nodes.set(n.id, {...n, edges:[]});
  if (!atStation.has(n.stationId)) atStation.set(n.stationId, []);
  atStation.get(n.stationId).push(n.id);
}
function connect(a,b,cost,meters=0) {
  if (!nodes.has(a) || !nodes.has(b)) return;
  nodes.get(a).edges.push([b,cost,meters]);
  nodes.get(b).edges.push([a,cost,meters]);
}
for (const s of network.segments.filter(s => s.status === 'open')) {
  connect(s.fromLineStationId,s.toLineStationId,s.distanceM / 650 + 0.55,s.distanceM);
}
for (const t of network.transferLinks) connect(t.fromLineStationId,t.toLineStationId,5);
for (const t of network.throughServices) {
  const ends=(atStation.get(t.connectionStationId)||[]).filter(id=>t.lineIds.includes(nodes.get(id).lineId));
  if(ends.length===2) connect(ends[0],ends[1],0);
}

export function searchStations(dest,minutes){
  if(!dest)return [];
  const adjacent=new Map();
  for(const id of atStation.get(dest.id)||[]){
    for(const [next,time,meters] of nodes.get(id).edges){
      if(!meters || time+6>minutes)continue;
      const stationId=nodes.get(next).stationId;
      adjacent.set(stationId,Math.min(meters,adjacent.get(stationId)??Infinity));
    }
  }
  const names=[...adjacent].sort((a,b)=>a[1]-b[1]).slice(0,2).map(([id])=>stations.find(s=>s.id===id)?.nameZh).filter(Boolean);
  return [dest.nameZh,...names];
}
// One shortest-path tree serves every listing for the same workplace station.
export function pathsTo(dest) {
  const costs=new Map(), lengths=new Map(), next=new Map(), remaining=new Set(nodes.keys());
  for(const id of atStation.get(dest.id)||[]) costs.set(id,0);
  while(remaining.size) {
    let best, cost=Infinity;
    for(const id of remaining) if((costs.get(id)??Infinity)<cost){best=id;cost=costs.get(id)}
    if(best===undefined) break;
    remaining.delete(best);
    for(const [id,edge,meters] of nodes.get(best).edges) {
      if(cost+edge >= (costs.get(id)??Infinity)) continue;
      lengths.set(id,(lengths.get(best)||0)+meters);
      next.set(id,best);costs.set(id,cost+edge);
    }
  }
  return {costs,next,lengths};
}
export const mapNetwork={
  stations:stations.filter(s=>s.coordinate).map(s=>({name:s.nameZh,lat:s.coordinate.lat,lng:s.coordinate.lng})),
  lines:network.lines.map(l=>{
    const coords=new Map(stations.map(s=>[s.id,s.coordinate]));
    const points=network.segments.filter(s=>s.status==='open' && s.lineId===l.id)
      .map(s=>[s.fromLineStationId,s.toLineStationId].map(id=>coords.get(nodes.get(id)?.stationId)))
      .filter(pair=>pair.every(Boolean)).map(pair=>pair.map(c=>[c.lat,c.lng]));
    return {color:l.color,points};
  })
};
export function nearestStation(point){
  let nearest;
  for(const station of stations){
    if(!station.coordinate)continue;
    const meters=distance(point,station.coordinate);
    if(!nearest || meters<nearest.meters)nearest={station,meters};
  }
  return nearest;
}
export function distance(a,b){
  const x=(a.lng-b.lng)*Math.cos((a.lat+b.lat)*Math.PI/360)*111320;
  return Math.hypot(x,(a.lat-b.lat)*111195);
}
const stationTokens=stationNames.slice().sort((a,b)=>b.length-a.length)
  .map(n=>n.replace(/[.*+?^$(){}|[\]\\]/g,'\\$&')).join('|');
const namedStop=new RegExp('('+stationTokens+')(地铁站|地铁|站|(?=\\s*\\d+(?:\\.\\d+)?\\s*(?:公里|千米|米|km|m)))','gi');
const number='(\\d+(?:\\.\\d+)?)\\s*(公里|千米|米|km|m)';
const afterDistance=new RegExp('^[\\s口A-H出入口约大概仅有距离步行走路只需：:，,、-]{0,10}'+number,'i');
const beforeDistance=new RegExp(number+'\\s*(?:左右|即可到达|即可到|可达|到达|就是|就到|到|至|距|即达|便是|到地铁|直达)?\\s*$','i');
function statedStops(text){
  const stops=new Map();
  for(const m of text.matchAll(namedStop)){
    const before=text.slice(Math.max(0,m.index-30),m.index), after=text.slice(m.index+m[0].length,m.index+m[0].length+35);
    if(!m[2] && !/(?:距离?|号线|地铁|步行至|到站|离)\s*$/.test(before))continue;
    const beforeStation=before.replace(/(?:\s*[/、]?\s*\d+\s*号线\s*)+$/,'').trimEnd();
    const statedBefore=beforeStation.match(beforeDistance);
    if(/^(?:上班|工作|通勤)/.test(after) || /(?:去|直达|通勤至?|通勤到|上班在|公司在|换乘到|分钟到|分钟可达)\s*$/.test(beforeStation) && !statedBefore)continue;
    const d=after.match(afterDistance)||statedBefore;
    const meters=d?Math.round(Number(d[1])*(/公里|千米|km/i.test(d[2])?1000:1)):null;
    const walk=after.match(/^[\s，,。约、🚉]{0,6}步行\s*约?\s*(\d{1,2})\s*分钟/u)
      ||before.match(/步行\s*约?\s*(\d{1,2})\s*分钟(?:即可到达|可达|到达|就到|到|至)?\s*$/);
    const old=stops.get(m[1]);
    stops.set(m[1],{name:m[1],meters:meters??old?.meters??null,walk:walk?Number(walk[1]):old?.walk??null});
  }
  return [...stops.values()];
}
export function annotateStations(post){
  for(const lead of post.leads){
    const reply=lead.origin==='回复',text=reply?lead.text:post.title+'\n'+lead.text;
    const stated=statedStops(text);
    const listed=stated.map(s=>({...s,source:s.meters!=null?'原帖标注':s.walk!=null?'按原帖步行时间估算':'原帖提及',
      meters:s.meters??(s.walk!=null?s.walk*75:null)}));
    if(!reply && post.geo){
      const {station,meters}=nearestStation(post.geo);
      const same=listed.find(s=>s.name===station.nameZh);
      if(same && same.meters==null)Object.assign(same,{meters:Math.round(meters),source:'地图直线估算'});
      if(!same)listed.push({name:station.nameZh,meters:Math.round(meters),source:'地图直线估算',walk:null});
    }
    lead.nearbyMetro=listed;
  }
  return post;
}
export function accessOptions(post,text,fromReply){
  const stated=statedStops(text);
  const options=new Map();
  if(!fromReply && post.geo){
    const near=stations.filter(s=>s.coordinate).map(station=>({station,meters:distance(post.geo,station.coordinate)}))
      .filter(s=>s.meters<=2500).sort((a,b)=>a.meters-b.meters).slice(0,3);
    for(const {station,meters} of near){
      const walkMeters=Math.round(meters*1.3);
      options.set(station.nameZh,{station,accessEvidence:"coordinate",walk:Math.ceil(walkMeters/75),walkMeters,basis:'按房源位置估算步行'});
    }
  }
  for(const s of stated){
    if(s.meters>2500 || s.walk>45)continue;
    const prior=options.get(s.name);
    if(!prior && post.geo && !fromReply)continue;
    if(prior && s.meters==null && s.walk==null)continue;
    const walk=s.walk??(s.meters!=null?Math.ceil(s.meters/75):10);
    options.set(s.name,{station:byName.get(s.name),accessEvidence:s.walk!=null || s.meters!=null?"stated":"stationOnly",walk,walkMeters:s.meters??walk*75,
      basis:s.walk!=null?'原帖标注步行时间':s.meters!=null?'按原帖标注的到站距离估算步行':'原帖仅提及站名，进站步行按默认值估算'});
  }
  return [...options.values()].sort((a,b)=>a.walk-b.walk);
}


export function estimate(post,text,fromReply,dest,tree) {
  let best=null;
  for(const {station,walk,walkMeters,basis,accessEvidence} of accessOptions(post,text,fromReply)){
    const ids=atStation.get(station.id)||[];
    const first=ids.filter(id=>tree.costs.has(id)).sort((a,b)=>tree.costs.get(a)-tree.costs.get(b))[0];
    if(!first) continue;
    let at=first;
    const lines=[],transfer=[];
    while(at){
      const node=nodes.get(at), line=lineNames.get(node.lineId);
      if(lines.at(-1)!==line){
        if(lines.length)transfer.push(stations.find(s=>s.id===node.stationId)?.nameZh);
        lines.push(line);
      }
      at=tree.next.get(at);
    }
    const same=station.id===dest.id;
    const minutes=Math.ceil(walk+(same?0:tree.costs.get(first)+4+2));
    const summary=same?'步行至'+dest.nameZh+'站':station.nameZh+'站 → '+lines.map((l,i)=>i?transfer[i-1]+' · '+l:l).join(' → ')+' → '+dest.nameZh+'站';
    if(!best || minutes<best.minutes)best={minutes,meters:Math.round(walkMeters+(tree.lengths.get(first)||0)),summary,accessEvidence,origin:station.nameZh+'地铁站',basis:basis+'，约'+walk+'分钟',provider:'地铁估算'};
  }
  return best;
}
