const speechCatalog=JSON.parse(assets['/speech-catalog.json'].body);
const speechKeyPattern=/^(BV[A-Za-z0-9]{10}|\d{12,24})-p([1-9]\d{0,3})$/;
const jsonStatus=(value,status=200)=>Response.json(value,{status,headers:{'Cache-Control':'no-store'}});
async function allowedSpeech(bucket,id,part){
  if(speechCatalog.parts[id])return part<=speechCatalog.parts[id].length;
  if(part!==1)return false;
  if(speechCatalog.douyin.includes(id))return true;
  const live=await bucket.get('social.json');
  const feed=live?await live.json():JSON.parse(assets['/social.json'].body);
  return ['bilibili','douyin'].some(p=>(feed.platforms?.[p]?.items||[]).some(row=>{
    try{return new URL(row.url).pathname.replace(/\/$/,'')==='/video/'+id}catch{return false}
  }));
}
async function speechJobs(request,bucket,path,expectedHash){
  if(!bucket)return jsonStatus({error:'转写服务未连接'},503);
  const [,action,key]=path.match(/^\/api\/(speech-jobs|speech-worker)(?:\/([^/]+))?$/)||[];
  const worker=action==='speech-worker';
  if(worker && !await exportAuthorized(request,expectedHash))return new Response(null,{status:403});
  if(worker&&!key&&request.method==='GET'){
    const page=await bucket.list({prefix:'queue/',limit:64});
    return jsonStatus(page.objects.map(obj=>obj.key.slice(6)));
  }
  const match=speechKeyPattern.exec(key||'');
  if(!match)return new Response(null,{status:404});
  const resultKey='full/'+key, queueKey='queue/'+key, statusKey='status/'+key;
  if(worker){
    if(request.method!=='PUT')return new Response(null,{status:405});
    const body=await request.text();if(body.length>8000000)return new Response(null,{status:413});
    const data=JSON.parse(body);
    if(data.state==='ready'){
      const result=data.result;
      const source=match[1].startsWith('BV')?'https://www.bilibili.com/video/'+match[1]+'/?p='+match[2]:'https://www.douyin.com/video/'+match[1];
      if(result?.source!==source||!Number.isFinite(result.duration)||!Array.isArray(result.segments)||
         !result.segments.every(row=>Array.isArray(row)&&Number.isFinite(row[0])&&typeof row[1]==='string'))
        return new Response(null,{status:422});
      await bucket.put(resultKey,JSON.stringify(result));
    }else if(!['loading','transcribing','failed'].includes(data.state))return new Response(null,{status:422});
    await bucket.put(statusKey,JSON.stringify({state:data.state}));
    if(data.state==='ready'||data.state==='failed')await bucket.delete(queueKey);
    return new Response(null,{status:204});
  }
  if(!['POST','GET'].includes(request.method))return new Response(null,{status:405});
  const ready=await bucket.get(resultKey);
  if(ready)return jsonStatus({state:'ready',result:await ready.json()});
  const saved=await bucket.get(statusKey);
  let status=saved?await saved.json():{state:'idle'};
  if(request.method==='POST'&&['idle','failed'].includes(status.state)){
    if(!await allowedSpeech(bucket,match[1],Number(match[2])))return new Response(null,{status:404});
    if(status.state==='failed')await bucket.delete(statusKey);
    await bucket.put(queueKey,'1');
    status={state:'queued'};
  }else if(status.state==='idle'&&await bucket.get(queueKey))status={state:'queued'};
  return jsonStatus(status,status.state==='ready'?200:202);
}
