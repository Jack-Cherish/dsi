import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';

// OSM geometry is stored in units of 0.00001 degrees. Grid buckets include a
// margin for a nearby road or POI falling just across the edge of a cell.
const scale=100000, cell=1000;
let grid;
let features=[];
function loadIndex(){
  const rows=JSON.parse(gunzipSync(readFileSync(new URL('./data/beijing-places.json.gz',import.meta.url))));
  const buckets=new Map();
  features=[];
  for(const [kind,name,coords] of rows){
    let west=Infinity,east=-Infinity,south=Infinity,north=-Infinity;
    for(let i=0;i<coords.length;i+=2){
      west=Math.min(west,coords[i]);east=Math.max(east,coords[i]);
      south=Math.min(south,coords[i+1]);north=Math.max(north,coords[i+1]);
    }
    const feature={kind,name,coords,west,east,south,north};
    features.push(feature);
    for(let x=Math.floor((west-120)/cell);x<=Math.floor((east+120)/cell);x++){
      for(let y=Math.floor((south-100)/cell);y<=Math.floor((north+100)/cell);y++){
        const key=x+':'+y;
        if(!buckets.has(key))buckets.set(key,[]);
        buckets.get(key).push(feature);
      }
    }
  }
  return buckets;
}
export function searchPlaces(query,limit=8){
  const text=String(query||'').trim().toLowerCase();
  if(text.length<1)return [];
  grid??=loadIndex();
  const seen=new Set(), found=[];
  for(const f of features){
    const name=String(f.name||'').trim();
    if(!name || !name.toLowerCase().includes(text))continue;
    const key=name+'|'+(f.kind==='p'?'poi':f.kind==='a'?'area':'road')+'|'+((f.south+f.north)/2/scale).toFixed(2)+'|'+((f.west+f.east)/2/scale).toFixed(2);
    if(seen.has(key))continue;
    seen.add(key);
    const kind=f.kind==='p'?'poi':f.kind==='a'?'area':'road';
    found.push({
      name,
      label:name,
      lat:+((f.south+f.north)/2/scale).toFixed(6),
      lng:+((f.west+f.east)/2/scale).toFixed(6),
      kind,
      basis:'本地地图索引 · '+({poi:'地点',area:'区域',road:'道路'}[kind]||'地物')
    });
  }
  found.sort((a,b)=>{
    const exact=Number(b.name.toLowerCase()===text)-Number(a.name.toLowerCase()===text);
    const order={poi:0,area:1,road:2};
    return exact || order[a.kind]-order[b.kind] || a.name.length-b.name.length || a.name.localeCompare(b.name,'zh');
  });
  return found.slice(0,limit);
}
function contains(x,y,coords){
  let inside=false;
  for(let i=2;i<coords.length;i+=2){
    const ax=coords[i-2],ay=coords[i-1],bx=coords[i],by=coords[i+1];
    if((ay>y)!==(by>y) && x<(bx-ax)*(y-ay)/(by-ay)+ax)inside=!inside;
  }
  return inside;
}
function nearestRoad(x,y,k,coords){
  let min=Infinity;
  for(let i=2;i<coords.length;i+=2){
    const ax=(coords[i-2]-x)*k,ay=(coords[i-1]-y)*1.112;
    const dx=(coords[i]-coords[i-2])*k,dy=(coords[i+1]-coords[i-1])*1.112;
    const t=Math.min(1,Math.max(0,-(ax*dx+ay*dy)/(dx*dx+dy*dy||1)));
    min=Math.min(min,Math.hypot(ax+t*dx,ay+t*dy));
  }
  return min;
}
export function placeName(lat,lng){
  if(!Number.isFinite(lat)||!Number.isFinite(lng)||lat<39.4||lat>41.08||lng<115.4||lng>117.55)throw Error('坐标超出北京选点范围。');
  grid??=loadIndex();
  const x=lng*scale,y=lat*scale,k=1.112*Math.cos(lat*Math.PI/180);
  let area,poi,road;
  for(const f of grid.get(Math.floor(x/cell)+':'+Math.floor(y/cell))||[]){
    if(x<f.west-120||x>f.east+120||y<f.south-100||y>f.north+100)continue;
    if(f.kind==='a'){
      const size=(f.east-f.west)*(f.north-f.south)*k*1.112;
      if((!area||size<area.size) && contains(x,y,f.coords))area={name:f.name,size};
    }else if(f.kind==='p'){
      const m=Math.hypot((f.coords[0]-x)*k,(f.coords[1]-y)*1.112);
      if(m<=35&&(!poi||m<poi.m))poi={name:f.name,m};
    }else{
      const m=nearestRoad(x,y,k,f.coords);
      if(m<=80&&(!road||m<road.m))road={name:f.name,m};
    }
  }
  if(area && !(area.size>20000 && poi && poi.m<=15))return {label:area.name,basis:'落点位于地图标注范围内'};
  if(poi && (!road||poi.m<=15||poi.m<road.m))return {label:poi.name+'附近',basis:'距地图标注约 '+Math.round(poi.m)+' 米'};
  if(road)return {label:road.name+(road.m>8?'附近':''),basis:'距地图道路线约 '+Math.round(road.m)+' 米'};
  return {label:'',basis:'此处暂无可靠地名，使用所选坐标'};
}
