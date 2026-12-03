import {setTimeout as delay} from 'node:timers/promises';

const platforms={
  douban:{origin:'https://www.douban.com',cookie:'dbcl2',account:'.nav-user-account .bn-more, #db-global-nav a[href*="/accounts/logout"]'},
  xhs:{origin:'https://www.xiaohongshu.com',cookie:'web_session',account:'.side-bar a[href*="/user/profile/"], .sidebar a[href*="/user/profile/"], a[href*="/user/profile/"].user'}
};
const checks=new Map();
export const loginStates=()=>Object.fromEntries([...checks].map(([source,check])=>[source,check.state]));
export function clearLoginChecks(sources){for(const source of sources)checks.delete(source)}

export async function confirmedLoginPage(source,ctx){
  const {origin,cookie,account}=platforms[source];
  const now=Date.now()/1000;
  const cookies=await ctx.cookies(origin);
  if(!cookies.some(c=>c.name===cookie && c.value && (c.expires===-1 || c.expires>now)))return;
  for(const page of ctx.pages()){
    const url=new URL(page.url());
    if(url.origin!==origin || /login|captcha|verify/.test(url.pathname))continue;
    if(await page.locator(account).first().isVisible() &&
       !await page.locator('.login-modal:visible, .login-container .qrcode:visible').count())return page;
  }
}

export async function watchLogin(source,ctx,{interval=1500,timeout=5*60*1000}={}){
  const check={state:'waiting'};
  checks.set(source,check);
  const deadline=Date.now()+timeout;
  while(checks.get(source)===check && Date.now()<deadline){
    if(!ctx.pages().length){check.state='closed';return}
    // Navigation may replace the document during a check. Read the new page on the next tick.
    const page=await confirmedLoginPage(source,ctx).catch(()=>null);
    if(checks.get(source)!==check)return;
    if(page){
      check.state='confirmed';
      await page.evaluate(()=>{
        const message=document.createElement('aside');
        message.setAttribute('role','status');
        message.textContent='住哪站 · 登录完成，请返回租房工作台，再点「按需求匹配」。';
        Object.assign(message.style,{position:'fixed',top:'16px',left:'50%',transform:'translateX(-50%)',
          zIndex:'2147483647',background:'#21221e',color:'white',padding:'12px 18px',borderRadius:'8px',
          font:'bold 15px/1.5 sans-serif',pointerEvents:'none'});
        document.body.append(message);
        setTimeout(()=>message.remove(),20000);
      }).catch(()=>{});
      return;
    }
    await delay(interval);
  }
  if(checks.get(source)===check)check.state='timeout';
}
