import test from 'node:test';
import assert from 'node:assert/strict';
import {assemble} from '../model.mjs';

const body='需要在上地软件园附近5km以内，房东直租或转租都可以，11月可入住，三个女生整租。最好是长租，预算5k~6k5，带价d我感谢';
for(const source of ['xhs','douban']){
  test(source+' 排除把直租、转租列为可接受条件的求租帖',()=>{
    for(const [title,text] of [['上地软件园租房',body],['求房东直租｜安华桥一居','北京，想长住'],['（已租到）海淀西北附近求房东直租','预算3000元']]){
      assert.equal(assemble({source,title,body:text,replies:[]},'北京'),null);
    }
  });
  test(source+' 保留邀请租客咨询的真实转租，并过滤求租回复',()=>{
    const result=assemble({source,title:'北京朝阳区转租！急租',body:'因工作转租。房租:3000/月，诚心想租的可以来问。',replies:[
      {text:body},{text:'主卧租金3000元/月',authorProof:'平台作者标记'}
    ]},'北京');
    assert.equal(result.replies.length,1);
    assert.equal(result.leads[0].status,'出租线索');
    assert.equal(result.leads[0].rent.max,3000);
    assert.ok(assemble({source,title:'北京房东直租',body:'主卧次卧都可以出租，适合低预算的朋友。',replies:[]},'北京'));
  });
}
