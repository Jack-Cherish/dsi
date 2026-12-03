import assert from 'node:assert/strict';
import test from 'node:test';
import {match} from '../match.mjs';
import {rankMatches,rankingPolicy,scoreListing} from '../ranking.mjs';

const demand={dest:'西二旗站',minutes:30,cap:3000,kind:'',mode:'local'};
function post(id,walk,rent){
  const text='出租主卧，西二旗地铁站步行'+walk+'分钟';
  return {id,title:'北京转租',source:'douban',leads:[{origin:'正文',text,loc:['西二旗'],
    status:'出租线索',rent:rent==null?null:{min:rent,max:rent}}]};
}
test('只给满足需求的房源打分，分项之和决定名次',async()=>{
  const posts=[post('b',15,1500),post('a',10,2250),post('c',30,3000),post('over',31,1000),post('unknown',5,null)];
  const {matches}=await match(posts,demand);
  assert.deepEqual(matches.map(m=>[m.key,m.rank,m.score.total]),[['b_0',1,83.5],['a_0',2,83.3],['c_0',3,47.6]]);
  assert.equal(matches[0].score.commute,40.5);
  assert.equal(matches[0].score.rent,35);
  assert.deepEqual(matches.map(m=>m.score.stars),[4,4,2.5]);
  for(const {score} of matches)assert.equal(score.total,Math.round(score.parts.reduce((s,p)=>s+p.points,0)*10)/10);
});
test('不限价时保留资料评分，设预算时核对区间上限',async()=>{
  const ranged=post('range',15,2000);
  ranged.leads[0].rent.max=3100;
  assert.equal((await match([ranged],demand)).matches.length,0);
  const {matches}=await match([ranged,post('unknown',6,null)],{...demand,cap:0});
  assert.deepEqual(matches.map(m=>[m.key,m.score.total,m.score.rent]),[['unknown_0',80.8,null],['range_0',78,null]]);
});
test('同分时按当前偏好破平局',()=>{
  const list=[{key:'short',rent:3000,route:{minutes:10},score:{total:75}},
    {key:'cheap',rent:2200,route:{minutes:20},score:{total:75}}];
  for(const mode of ['balanced','commute','budget']){
    rankMatches(list,rankingPolicy(mode,3500));
    assert.equal(list[0].key,mode==='budget'?'cheap':'short');
  }
});
test('回复使用自己的日期和图，缺失日期不会因为本日采集而得分',()=>{
  const p=post('home',12,2500);
  p.roomPhotos=['main'];p.replies=[{roomPhotos:[]}];p.date='2026-12-01';p.seen='2026-12-01T01:00:00Z';
  const l={...p.leads[0],origin:'回复',replyIndex:0};
  const route={minutes:12,provider:'地铁估算',accessEvidence:'stationOnly'};
  const points=()=>Object.fromEntries(scoreListing(p,l,route,30,3000,rankingPolicy('balanced',3000),Date.parse(p.seen)).parts.map(x=>[x.key,x.points]));
  assert.equal(points().photos,0);assert.equal(points().fresh,0);assert.equal(points().route,1);
  l.date='编辑于 11-01 北京';assert.equal(points().fresh,3);
  l.date='昨天';assert.equal(points().fresh,5);
  l.date='2026-12-02';assert.equal(points().fresh,0);
});
