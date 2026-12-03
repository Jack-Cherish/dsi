import test from 'node:test';
import assert from 'node:assert/strict';
import {watchLogin,confirmedLoginPage,loginStates,clearLoginChecks} from '../login-check.mjs';

for(const [source,domain,name] of [['douban','www.douban.com','dbcl2'],['xhs','www.xiaohongshu.com','web_session']]){
  test(source+' 登录检测会区分访客、过期会话、验证弹窗与已登录账户',async()=>{
    let account=false,modal=false,toast=false,address='https://'+domain+'/';
    const page={url:()=>address,locator:()=>({first:()=>({isVisible:async()=>account}),count:async()=>Number(modal)}),
      evaluate:async()=>{toast=true}};
    let cookie={name:'visitor',value:'test-only',expires:-1};
    const ctx={pages:()=>[page],cookies:async origin=>{assert.equal(origin,'https://'+domain);return [cookie]}};
    assert.equal(await confirmedLoginPage(source,ctx),undefined);
    cookie.name=name;
    assert.equal(await confirmedLoginPage(source,ctx),undefined);
    account=true;cookie.expires=1;
    assert.equal(await confirmedLoginPage(source,ctx),undefined);
    cookie.expires=-1;modal=true;
    assert.equal(await confirmedLoginPage(source,ctx),undefined);
    modal=false;address='https://example.org/';
    assert.equal(await confirmedLoginPage(source,ctx),undefined);
    address='https://'+domain+'/';
    await watchLogin(source,ctx);
    assert.equal(loginStates()[source],'confirmed');
    assert.equal(toast,true);
    account=false;
    await watchLogin(source,ctx,{interval:1,timeout:10});
    assert.equal(loginStates()[source],'timeout');
    await watchLogin(source,{pages:()=>[]});
    assert.equal(loginStates()[source],'closed');
    clearLoginChecks([source]);
    assert.equal(loginStates()[source],undefined);
  });
}
