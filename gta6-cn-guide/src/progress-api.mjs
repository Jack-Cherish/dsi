const progressJSON=(body,status=200)=>Response.json(body,{status,headers:{'Cache-Control':'private, no-store',Vary:'Cookie'}});
async function progressAPI(request,db,identity){
  if(!identity)return progressJSON({signedIn:false},401);
  if(!db)return progressJSON({error:'进度数据库暂不可用'},503);
  const digest=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(identity));
  const account=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('');
  if(request.method==='POST'){
    if(request.headers.get('Origin')&&request.headers.get('Origin')!==new URL(request.url).origin)return progressJSON({},403);
    if(!request.headers.get('content-type')?.startsWith('application/json'))return progressJSON({},415);
    const raw=await request.text();if(raw.length>50000)return progressJSON({},413);
    let data;try{data=JSON.parse(raw)}catch{return progressJSON({},400)}
    if(account!==data?.account)return progressJSON({error:'账号已切换'},409);
    if(!Array.isArray(data.marks)||data.marks.length>250||!data.marks.every(m=>m&&allowedProgressItems.has(m.item)&&
      typeof m.checked==='boolean'&&typeof m.stamp==='string'&&(m.stamp==='0'||/^\d{13}-[a-f0-9-]{36}$/.test(m.stamp))))return progressJSON({},400);
    if(data.marks.length){
      await db.prepare("INSERT INTO progress_marks(owner,item,checked,stamp) SELECT ?,json_extract(value,'$.item'),json_extract(value,'$.checked'),json_extract(value,'$.stamp') FROM json_each(?) WHERE 1 ON CONFLICT(owner,item) DO UPDATE SET checked=excluded.checked,stamp=excluded.stamp WHERE excluded.stamp>progress_marks.stamp")
        .bind(account,JSON.stringify(data.marks)).run();
    }
  }else if(request.method!=='GET')return progressJSON({},405);
  const {results}=await db.prepare('SELECT item,checked,stamp FROM progress_marks WHERE owner=?').bind(account).all();
  return progressJSON({signedIn:true,account,marks:results.map(x=>({...x,checked:!!x.checked}))});
}
