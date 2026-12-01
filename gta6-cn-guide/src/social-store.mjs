async function exportAuthorized(request, expectedHash){
  const candidate=request.headers.get('X-Export-Proof')||'';
  if(candidate.length!==64)return false;
  const hash=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(candidate));
  const hex=Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('');
  return hex===expectedHash;
}
// Verify the local export process in addition to the private site's access controls.
async function saveSocial(request, bucket, speechId, expectedHash) {
  if(request.method!=='PUT')return new Response(null,{status:405,headers:{Allow:'PUT'}});
  if(!bucket)return new Response(null,{status:503});
  if(!await exportAuthorized(request,expectedHash))return new Response(null,{status:403});
  const body=await request.text();
  if(body.length>(speechId?1500000:120000))return new Response(null,{status:413});
  let data;try{data=JSON.parse(body)}catch{return new Response(null,{status:400})}
  if(speechId){
    if(!/^BV[A-Za-z0-9]{10}$/.test(speechId)||data?.source!=='https://www.bilibili.com/video/'+speechId||
       !Number.isFinite(data.duration)||data.duration<0||typeof data.method!=='string'||!Array.isArray(data.segments)||
       !data.segments.every(row=>Array.isArray(row)&&row.length===2&&Number.isFinite(row[0])&&row[0]>=0&&row[0]<=data.duration+1&&typeof row[1]==='string')){
      return new Response(null,{status:422});
    }
    await bucket.put('spoken-'+speechId+'.json',body,{httpMetadata:{contentType:'application/json'}});
    return new Response(null,{status:204});
  }
  if(!Number.isFinite(Date.parse(data?.updatedAt))||!['bilibili','douyin','xiaohongshu'].every(p=>Array.isArray(data.platforms?.[p]?.items)&&data.platforms[p].items.length<=50))return new Response(null,{status:422});
  const prev=await bucket.get('social.json');
  if(prev && Date.parse((await prev.json()).updatedAt)>Date.parse(data.updatedAt))return new Response(null,{status:409});
  await bucket.put('social.json',body,{httpMetadata:{contentType:'application/json'}});
  return Response.json({updatedAt:data.updatedAt});
}
