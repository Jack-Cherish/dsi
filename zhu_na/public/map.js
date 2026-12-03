'use strict';
function drawPlacePin(map,point){
  return L.marker(point,{interactive:false,keyboard:false,alt:'通勤目的地',
    icon:L.divIcon({className:'destination-pin',html:'<span></span>',iconSize:[28,36],iconAnchor:[14,36]})}).addTo(map);
}
function addStreetMap(map){
  return L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{
    maxZoom:19,attribution:'&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a> contributors'
  }).addTo(map);
}
function coordinateLabel(point){
  return point.lat.toFixed(6)+', '+point.lng.toFixed(6);
}
let previewMap,previewPin;
let dialogSelection=null;
function showDialogSelection(selection){
  const current=dialogSelection?.point;
  if(!current || current.lat!==selection.point.lat || current.lng!==selection.point.lng)return;
  document.getElementById('pickedText').textContent=[selection.label,selection.basis,coordinateLabel(selection.point)].filter((v,i,a)=>v&&a.indexOf(v)===i).join(' · ');
}
function showPickedPlace(selection){
  const block=document.getElementById('savedPlace');
  block.hidden=!selection;
  if(!selection)return;
  const {point,label}=selection;
  document.getElementById('savedPlaceLabel').textContent=label;
  document.getElementById('savedCoords').textContent=[selection.basis,'纬度 '+point.lat.toFixed(6)+' · 经度 '+point.lng.toFixed(6)].filter(Boolean).join(' · ');
  if(!previewMap){
    previewMap=L.map('placePreview',{scrollWheelZoom:false,doubleClickZoom:false});
    previewMap.on('click',e=>{
      const point={lat:+e.latlng.lat.toFixed(6),lng:+e.latlng.lng.toFixed(6)};
      if(point.lat>=39.4 && point.lat<=41.08 && point.lng>=115.4 && point.lng<=117.55){
        setDestination({point,label:coordinateLabel(point),station:''});
      }
    });
    previewMap.attributionControl.setPrefix(false);
    new ResizeObserver(()=>previewMap.invalidateSize({animate:false})).observe(document.getElementById('placePreview'));
    addStreetMap(previewMap);
  }
  previewMap.invalidateSize({pan:false});
  previewMap.setView(point,previewMap.getZoom()||16,{animate:false});
  previewPin?.remove();previewPin=drawPlacePin(previewMap,point);
}
const openPlaceMap=(()=>{
  const get=id=>document.getElementById(id);
  let map,network,marker,chosen,confirmPoint,request;
  const dialog=get('mapDialog');
  const bounds=[[39.4,115.4],[41.08,117.55]];
  function choose(lat,lng,station='',apply=true,namedLabel=''){
    if(!L.latLngBounds(bounds).contains([lat,lng])){
      get('pickedText').textContent='请在北京范围内选点。';get('usePoint').disabled=true;chosen=null;marker?.remove();return;
    }
    const point={lat:+lat.toFixed(6),lng:+lng.toFixed(6)};
    const name=String(namedLabel||'').trim();
    const label=name?name:(station?station+'站':coordinateLabel(point));
    chosen={point,label,station,named:!!name,basis:name?'本地地图搜索结果':''};
    dialogSelection=chosen;
    if(marker)marker.remove();
    marker=drawPlacePin(map,point);
    showDialogSelection(chosen);
    get('usePoint').disabled=false;
    get('placeResults').hidden=true;
    if(apply)confirmPoint(chosen);
  }
  function stationForInput(value){
    const name=value.trim();
    return network.stations.find(s=>s.name===name)||network.stations.find(s=>s.name===name.replace(/(?:地铁)?站$/,''));
  }
  function init(){
    map=L.map('placeMap',{minZoom:8,maxZoom:19,maxBounds:bounds,maxBoundsViscosity:0.9,preferCanvas:true}).setView([39.99,116.38],11,{animate:false});
    const tiles=addStreetMap(map);
    map.attributionControl.setPrefix(false);
    tiles.on('tileerror',()=>{get('tileStatus').textContent='部分街道底图未加载，仍可使用地铁线路和站点选点。'});
    for(const l of network.lines)L.polyline(l.points,{color:l.color,weight:3,opacity:.8,interactive:false}).addTo(map);
    for(const s of network.stations){
      L.circleMarker([s.lat,s.lng],{radius:4,color:'#255a45',weight:1.5,fillColor:'#fff',fillOpacity:1,bubblingMouseEvents:false})
        .bindTooltip(s.name+'站').on('click',()=>choose(s.lat,s.lng,s.name)).addTo(map);
    }
    map.on('click',e=>choose(e.latlng.lat,e.latlng.lng));
  }
  get('closeMap').onclick=()=>dialog.close();
  get('usePoint').onclick=()=>{if(chosen){confirmPoint(chosen);dialog.close()}};
  get('mapQuery').oninput=()=>{get('placeResults').hidden=true};
  get('mapSearch').onsubmit=async e=>{
    e.preventDefault();if(!network)return;
    const query=get('mapQuery').value.trim();
    const box=get('placeResults');
    if(!query){get('pickedText').textContent='输入地铁站、公司、学校或小区名称。';box.hidden=true;return}
    const station=stationForInput(query);
    if(station){
      box.hidden=true;
      map.setView([station.lat,station.lng],15,{animate:false});
      choose(station.lat,station.lng,station.name);
      return;
    }
    box.hidden=false;box.textContent='正在本机地图索引中查找…';
    try{
      const res=await fetch('/api/place-search?q='+encodeURIComponent(query));
      const data=await res.json();
      if(!res.ok)throw Error(data.error||'地点搜索失败。');
      const places=data.places||[];
      box.replaceChildren();
      if(!places.length){
        const empty=document.createElement('small');
        empty.textContent='没有找到这个地点。可以换个名称，或直接在地图上点选。';
        box.append(empty);
        return;
      }
      for(const place of places){
        const button=document.createElement('button');
        button.type='button';button.className='place-result';
        const name=document.createElement('strong');name.textContent=place.label;
        const meta=document.createElement('small');
        meta.textContent=[place.kind==='poi'?'地点':place.kind==='area'?'区域':'道路',place.lat.toFixed(5)+', '+place.lng.toFixed(5)].join(' · ');
        button.append(name,meta);
        button.onclick=()=>{
          map.setView([place.lat,place.lng],16,{animate:false});
          choose(place.lat,place.lng,'',true,place.label);
        };
        box.append(button);
      }
    }catch(err){
      box.textContent=err.message||'地点搜索失败，请直接在地图上点选。';
    }
  };
  return async(point,value,onConfirm,previous)=>{
    confirmPoint=onConfirm;chosen=null;get('usePoint').disabled=true;get('placeResults').hidden=true;
    get('mapQuery').value='';get('pickedText').textContent='点击地图选择目的地，也可以搜索地铁站、公司、学校或小区。';
    dialog.showModal();
    try{
      request??=fetch('/api/map-network').then(r=>{if(!r.ok)throw Error();return r.json()});
      network=await request;
      if(!dialog.open)return;
      if(!map)init();
      map.invalidateSize();marker?.remove();
      const station=stationForInput(value);
      if(point){map.setView(point,15,{animate:false});choose(point.lat,point.lng,'',false);if(previous){chosen=previous;dialogSelection=previous;showDialogSelection(previous)}}
      else if(station){map.setView([station.lat,station.lng],14,{animate:false});choose(station.lat,station.lng,station.name,false)}
      else map.setView([39.99,116.38],11,{animate:false});
    }catch{request=null;get('pickedText').textContent='地图加载失败，请关闭后重新打开。'}
  };
})();
let resultMap,resultLayer;
window.__znzMap=Object.freeze({invalidateSize(){resultMap?.invalidateSize({animate:false})}});
function resetResultMap(){
  const wrap=document.getElementById('matchMapWrap');
  if(wrap)wrap.hidden=true;
  resultLayer?.clearLayers();
}
function resultPopup(match){
  const box=document.createElement('div');
  const title=document.createElement('strong');
  title.textContent=match.title||match.address||'房源';
  box.append(title);
  const meta=document.createElement('div');
  meta.textContent=(match.source==='xhs'?'小红书':match.source==='douban'?'豆瓣小组':'Wellcee')
    +' · '+(match.rent==null?'月租待确认':'月租 '+match.rent.toLocaleString('zh-CN')+' 元')
    +' · 单程 '+match.route.minutes+' 分钟'+(match.mapPoint?.precision==='station'?' · 地铁站附近':'');
  box.append(meta);
  if(match.address){const address=document.createElement('div');address.textContent=match.address;box.append(address)}
  return box;
}
function renderResultMap(result){
  const wrap=document.getElementById('matchMapWrap');
  if(!wrap)return;
  const points=(result?.matches||[]).filter(m=>m.mapPoint && Number.isFinite(m.mapPoint.lat) && Number.isFinite(m.mapPoint.lng));
  const destination=result?.destPoint;
  if(!destination && !points.length){wrap.hidden=true;return}
  wrap.hidden=false;
  if(!resultMap){
    resultMap=L.map('matchMap',{scrollWheelZoom:false,doubleClickZoom:false,minZoom:8,maxZoom:19,preferCanvas:true});
    resultMap.attributionControl.setPrefix(false);
    addStreetMap(resultMap);
    resultLayer=L.layerGroup().addTo(resultMap);
    new ResizeObserver(()=>resultMap.invalidateSize({animate:false})).observe(document.getElementById('matchMap'));
  }
  resultLayer.clearLayers();
  const bounds=[];
  const stationCount=points.filter(m=>m.mapPoint.precision==='station').length;
  document.getElementById('matchMapNote').textContent=points.length
    ? '圆点为入围房源'+(stationCount?'，其中 '+stationCount+' 个按附近地铁站定位':'')+'；蓝色图钉为通勤目的地'
    : '本批结果没有可用的房源坐标，仅显示通勤目的地';
  if(destination){
    drawPlacePin(resultLayer,destination);
    bounds.push([destination.lat,destination.lng]);
  }
  const colors={wellcee:'#3d6b5c',douban:'#4d5f82',xhs:'#a34d5d'};
  for(const match of points){
    const point=[match.mapPoint.lat,match.mapPoint.lng];
    const marker=L.circleMarker(point,{radius:7,color:'#fff',weight:2,fillColor:colors[match.source]||'#6f6a61',fillOpacity:.94});
    marker.bindPopup(resultPopup(match));
    marker.addTo(resultLayer);
    bounds.push(point);
  }
  requestAnimationFrame(()=>{
    resultMap.invalidateSize({animate:false});
    if(bounds.length===1)resultMap.setView(bounds[0],13,{animate:false});
    else if(bounds.length)resultMap.fitBounds(bounds,{padding:[28,28],maxZoom:14,animate:false});
  });
}
