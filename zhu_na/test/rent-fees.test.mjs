import assert from 'node:assert/strict';
import test from 'node:test';
import {classify} from '../model.mjs';
import {xhsPrice} from '../xhs-price.mjs';
import {heatingNote} from '../rent-context.mjs';

const note='供暖费跟房东谈的只用交100一个月';
const listing='工作原因离京转租，公寓性质，押一付一，3.5k，没有中介费和服务费，包物业费和网费，'+note+'，只用付水电。';
for(const [source,parse] of Object.entries({
  小红书:text=>xhsPrice('安德里转租',text,[]).rent,
  豆瓣:text=>classify(text).rent
})){
  test(source+'区分供暖费和月租',()=>{
    for(const text of [note,'取暖费，每月100元','暖气费跟房东商量之后每月100元','每月100元供暖费']){
      assert.equal(parse(text),null,text);
    }
    for(const text of [listing,'房租3500，'+note,note+' 房租3500']){
      assert.equal(parse(text)?.min,3500,text);
      assert.equal(parse(text)?.max,3500,text);
    }
    assert.equal(heatingNote(listing),note);
    const prepaid='冬天的取暖我已经交过了很暖和（交了1500，375/月）\n房租:3000/月 押一付一';
    assert.equal(parse(prepaid)?.min,3000);
    assert.equal(parse(prepaid)?.max,3000);
  });
}
test('帖主回答供暖费时仍使用正文月租',()=>{
  for(const text of ['100','100一个月','1张/月']){
    const replies=[{text,question:'供暖费多少钱？',authorProof:'主页一致'}];
    assert.equal(xhsPrice('安德里转租',listing,replies).rent.min,3500);
  }
  assert.equal(xhsPrice('回龙观转租，1600元，水电网全包','',[]).rent.min,1600);
});
