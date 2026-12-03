import {seeksHome} from './housing-intent.mjs';
import {fees,isFeePayment,paymentTermQuotes} from './rent-context.mjs';
const amount='(?:[1-9]\\d{2,4}(?:\\.\\d{1,2})?|[1-9](?:\\.\\d{1,2})?\\s*[kK千])';
const band='('+amount+')(?:\\s*(?:至|到|[-~～—])\\s*('+amount+'))?';
const unit='(?:元|块钱|块)?\\s*(?:[/／]\\s*月|一个月|每月|一月|月租)';
const labelled=new RegExp('(?:月租(?:金)?|房租|租金|每个?月|每月|直租|转租|主卧|次卧)\\s*(?:现在|目前|是|为|只要|大概|约|独卫)?[：:¥￥ ]*'+band+'(?![\\d.])','g');
const monthly=new RegExp('(?<![\\d.])'+band+'\\s*'+unit,'g');
const bare=new RegExp('^(?:现在|目前|最低|大约|大概|是|要)?\\s*[¥￥]?'+band+'\\s*(?:元|块钱|块)?(?:[哦哈呀呢左右整。！! ]*)$');
const question=/多少钱|(?:价格|月租|房租|租金|一个月|每月).{0,4}多少|多少.{0,4}(?:租金|一个月)|什么价|(?:问|蹲|求|想知道).{0,6}(?:价|房租|月租|租金)|^(?:价格|价位|月租|房租|租金)[？?呢呀啊 ]*$/;
const toYuan=s=>/[kK千]/.test(s)?Math.round(parseFloat(s)*1000):Number(s);

function hundredYuanQuote(text,parent,origin,date){
  if(origin!=='帖主回复')return null;
  const normalized=text.trim().normalize('NFKC').replace(/([0-9])\uFE0F?\u20E3/gu,'$1');
  const match=normalized.match(/^(?:(月租金?|房租|租金|每月|一个月)\s*[:是为]?\s*)?([1-9](?:\s*\d){0,2})\s*张(?:\s*(\/月|每月|一个月))?[哦哈呀。!！\s]*$/u);
  if(!match)return null;
  if(!/月租|租金|房租/.test(match[1]||'') && fees.test(parent||''))return null;
  if(!match[1]&&!match[3] && (fees.test(parent||'') || /照片|图片|实拍|户型图|床|票|卡|预算|年租|年付|几张|多少张/.test(parent||'')))return null;
  const yuan=Number(match[2].replace(/\s/g,''))*100;
  return {min:yuan,max:yuan,quote:text.trim(),origin,date,conversion:'每张按 100 元换算'};
}

function evidence(text,parent,origin,date){
  const converted=hundredYuanQuote(text,parent,origin,date);
  if(converted)return [converted];
  const result=[];
  const add=(m,quote)=>{
    const min=toYuan(m[1]),max=toYuan(m[2]||m[1]);
    if(min<=max && !result.some(r=>r.min===min&&r.max===max&&r.quote===quote))
      result.push({min,max,quote,origin,date});
  };
  for(const part of text.matchAll(/[^\n，,。；;！!]+/g)){
    const clause=part[0];
    if(/预算|求租|[？?吗]|多少钱|能不能|别人说|听说|并非|不是|原价|原来|之前|以前|已租出|能接受|以内|以下|想找|希望|贵了|太贵|[／/]年|年租|[／/]天/.test(clause))continue;
    for(const pattern of [labelled,monthly])for(const m of clause.matchAll(pattern)){
      const start=part.index+m.index+m[0].indexOf(m[1]),end=part.index+m.index+m[0].length;
      if(isFeePayment(text,start,end,parent) || /^\s*(?:元起步费|米|平米|㎡|年|号)/.test(text.slice(end)))continue;
      add(m,clause.trim());
    }
  }
  if(!result.length && origin==='帖主回复' && question.test(parent||'') && !fees.test(parent) && !/预算|心理价位/.test(parent)){
    const m=text.trim().match(bare);
    if(m)add(m,text.trim());
  }
  return result;
}
export function xhsPrice(title,body,replies){
  if(seeksHome(title,body))return {rent:null,rentEvidence:[],rentLabel:'求租帖',status:'求租'};
  const verified=replies.filter(r=>['主页一致','平台作者标记'].includes(r.authorProof));
  const commentQuotes=verified.flatMap(r=>evidence(r.text,r.question,'帖主回复',r.date).map(q=>({...q,proof:r.authorProof,question:r.question||''})));
  const bodyQuotes=evidence(title+'\n'+body,'','帖主正文','');
  if(/转租|直租|出租|整租|合租/.test(title+'\n'+body)){
    for(const {value,quote} of paymentTermQuotes(title+'\n'+body))
      bodyQuotes.push({min:value,max:value,quote,origin:'帖主正文',date:''});
  }
  if(!bodyQuotes.length && /(?:转租|直租|出租|整租|合租)/.test(title) && !fees.test(title) && !/日租|周租|年租|每[天周年]|[/／][天周年]|[?？]/.test(title)){
    const advertised=title.match(new RegExp('(?:^|[，,｜|：: ])'+band+'\\s*元(?=$|[，,｜| 。])'));
    if(advertised){
      const min=toYuan(advertised[1]),max=toYuan(advertised[2]||advertised[1]);
      if(min<=max)bodyQuotes.push({min,max,quote:title,origin:'帖主标题',date:''});
    }
  }
  const quotes=commentQuotes.length?commentQuotes:bodyQuotes;
  if(!quotes.length){
    const unclear=verified.filter(r=>!/[?？吗]|预算/.test(r.text) && /[0-9]/.test(r.text) &&
      (/(?:️⃣|\d)张\s*$/.test(r.text) || (question.test(r.question||'') && !fees.test(r.question||'') && !fees.test(r.text))));
    return {rent:null,rentEvidence:unclear.map(r=>({origin:'帖主回复 · 金额待核对',quote:r.text,date:r.date,proof:r.authorProof,question:r.question||''})),rentLabel:unclear.length?'帖主表述待核对':'帖主未明确报价'};
  }
  const values=new Set(quotes.map(q=>q.min+'/'+q.max));
  if(values.size>1)return {rent:null,rentEvidence:quotes,rentLabel:'帖主有多条不同报价'};
  const {min,max,quote,origin,conversion}=quotes[0];
  return {rent:{min,max,quote},rentEvidence:quotes,rentLabel:origin+'报价'+(conversion?'（'+conversion+'）':'')};
}
