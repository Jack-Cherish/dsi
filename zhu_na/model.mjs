export const places = ['昌平','回龙观','朱辛庄','龙泽','育知路','天通苑','沙河','生命科学园','霍营','巩华城','南邵','北七家','立水桥','昌平东关','十三陵','北邵洼','巩华家园','东小口','城南街道','龙禧苑','龙跃苑','天露园','定泗路','平西府','育新站'];
import {seeksHome} from './housing-intent.mjs';
export {seeksHome};
import {xhsPrice} from './xhs-price.mjs';
import {isFeePayment,paymentTermQuotes} from './rent-context.mjs';
const districts='东城 西城 朝阳 海淀 丰台 石景山 门头沟 房山 通州 顺义 昌平 大兴 怀柔 平谷 密云 延庆'.split(' ');
const beijingPlaces=[...new Set(['北京',...districts,...places,'西二旗','国贸','望京','中关村','上地','清河','五道口','亦庄','双井','劲松','常营','酒仙桥','四惠','宋家庄','黄村','北苑','百子湾'])];
export function terms(area) {
  if(['北京','北京市','北京全市'].includes(area))return beijingPlaces;
  return ['北京昌平','北京市昌平区','昌平区','昌平',''].includes(area) ? places : [area];
}
export const rental = /出租|转租|直租|招租|租金|月租|整租|合租|房租|次卧|主卧|开间|一居室|两居室|三居室|单间|招室友|找室友|[元块]\s*[/／每]\s*月/;
const closed = /已[经]?租出|已[经]?出租|已转出|已出(?:租|掉)|已找到室友/;
export function clean(s='') {
  return s.replace(/\b1[3-9]\d{9}\b/g,'[电话已省略]').replace(/(?:(?:微信号?|vx|v信)\s*[：:]?\s*)[a-zA-Z0-9_-]{5,}/gi,'[联系方式已省略]').trim();
}
function price(text) {
  const range = '(\\d{3,5})(?:\\s*[-~～至到—]\\s*(\\d{3,5}))?';
  const explicit = [
    new RegExp('(?:月租(?:金)?|租金|房租|每月)\\s*[为约是：:¥￥]?\\s*' + range, 'g'),
    new RegExp(range + '\\s*(?:元|块|块钱)?\\s*(?:[/／]\\s*月|每月|一个月|元一个月)', 'g'),
    new RegExp('(?:主卧|次卧|单间|整租)(?:独卫|带阳台){0,2}[：: ]*' + range + '(?![\\d号米])','g')
  ];
  const quotes=new Set(), values=[];
  for (const pattern of explicit) {
    for (const m of text.matchAll(pattern)) {
      const around=text.slice(Math.max(0,m.index-8),m.index);
      const start=m.index+m[0].indexOf(m[1]);
      if (isFeePayment(text,start,m.index+m[0].length) || /预算/.test(around) || /[？?]/.test(text.slice(m.index+m[0].length,m.index+m[0].length+3))) continue;
      const min=Number(m[1]), max=Number(m[2] || m[1]);
      if (min>0 && min<=max) {quotes.add(m[0].trim());values.push(min,max)}
    }
  }
  for(const {value,quote} of paymentTermQuotes(text)){values.push(value);quotes.add(quote)}
  return values.length?{min:Math.min(...values),max:Math.max(...values),quote:[...quotes].join('；')}:null;
}
export function classify(text,title='') {
  const loc=beijingPlaces.filter(p=>text.includes(p));
  return {loc, rent:price(text), kind:text.match(/整租|合租|转租|直租|主卧|次卧|单间|开间/)?.[0] || '',
    status:closed.test(text)?'原文标为已租':seeksHome(title,text)?'求租':'出租线索'};
}
export function assemble(raw,area) {
  const title=clean(raw.title).replace(/^海淀[·•・]昌平\s*[｜|]\s*/,'');
  const body=clean(raw.body);
  const text=title+'\n'+body;
  const matched=s=>terms(area).some(p=>s.includes(p));
  if(seeksHome(title,body))return null;
  const primary=matched(text) && (rental.test(text) || (raw.source==='xhs' && /房东|房源|可入住|押一付|无中介费/.test(text)));
  const replies=raw.replies.map(r=>({...r,text:clean(r.text)})).filter(r=>!seeksHome('',r.text) && (r.text||r.photos?.length||r.photoCandidates?.length));
  const leads=[];
  if(primary) leads.push({origin:'正文',text:body,...classify(text,title),...(raw.source==='xhs'?xhsPrice(title,body,replies):{})});
  for(const [replyIndex,r] of replies.entries()) {
    if(raw.source==='xhs')continue;
    if (matched(r.text) && rental.test(r.text) && !/吗[？?]?|多少钱|还有房|怎么租/.test(r.text))
      leads.push({origin:'回复',replyIndex,text:r.text,...classify(r.text),date:r.date});
  }
  if(!leads.length) return null;
  for(const l of leads)if(!l.loc.length)l.loc=[area];
  return {...raw,title,body,replies,leads,area,seen:new Date().toISOString()};
}
