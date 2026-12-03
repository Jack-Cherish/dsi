// Determine what the amount describes before treating a monthly payment as rent.
export const fees=/供暖费|取暖费|采暖费|暖气费|供热费|押金|物业费|网费|服务费|水电费|电费|水费|中介费|日租|周租/;
const rentLabel=/房租|租金|月租|主卧|次卧|单间|整租/;
const feeSubjects=new RegExp(fees.source,'g');
const rentSubjects=new RegExp(rentLabel.source,'g');
const followingFee=new RegExp('^\\s*(?:元|块钱|块)?\\s*(?:的|是|为|交|付)?(?:'+fees.source+')');
function subject(text){
  const fee=[...text.matchAll(feeSubjects)].at(-1);
  const rent=[...text.matchAll(rentSubjects)].at(-1);
  return fee && (!rent || fee.index>rent.index)?'fee':rent?'rent':'';
}
export function isFeePayment(text,start,end,parent=''){
  const line=text.slice(0,start).split(/[。！？!?；;\n]/).at(-1);
  const pieces=line.split(/[，,]/);
  const before=pieces.pop();
  const after=text.slice(end).split(/[，,。！？!?；;\n]/,1)[0];
  if(subject(before)==='rent')return false;
  // Heating is sometimes quoted as a season total and a monthly equivalent in parentheses.
  if(/(?:取暖|供暖|采暖|暖气|供热)[^()（）房租金\n]{0,30}[（(][^()（）房租金\n]*$/.test(line))return true;
  if(followingFee.test(after))return true;
  if(subject(before)==='fee')return true;
  // A comma often separates the subject from the amount, e.g. “供暖费跟房东谈过，只交100一个月”.
  const previous=pieces.at(-1)||'';
  return (subject(previous)==='fee' && !/\d|免|全包|包(?:含|物业|暖气|供暖|网费)|没有|不收/.test(previous)) || subject(parent)==='fee';
}

// A standalone “3.5k” next to lease payment terms is also a common listing format.
export function paymentTermQuotes(text){
  const pattern=/(押[一二三四五六半\d]+付[一二三四五六\d]+)[ \t]*(?:[，,、：:][ \t]*)?([1-9]\d?(?:\.\d{1,2})?)[kK千](?:元)?(?=\s*(?:[，,。；;！!\n]|$))/g;
  return [...text.matchAll(pattern)].filter(m=>{
    const prefix=text.slice(0,m.index).split(/[，,。；;\n]/).at(-1);
    return !/以前|之前|原价|不是|预算|希望|求租/.test(prefix) && subject(prefix)!=='fee';
  }).map(m=>({value:Math.round(Number(m[2])*1000),quote:m[0]}));
}

// Keep the author's wording, including negotiated terms or the heating season.
export function heatingNote(text){
  const pattern=/(供暖费|取暖费|采暖费|暖气费|供热费)([^。；;！!？?\n，,\d]{0,50}?)(?:每个?月\s*\d+(?:\.\d+)?\s*(?:元|块钱|块)?|\d+(?:\.\d+)?\s*(?:元|块钱|块)?\s*(?:[/／]\s*月|一个月|每月))/g;
  for(const m of text.matchAll(pattern)){
    if(!fees.test(m[2]) && !rentLabel.test(m[2]))return m[0];
  }
  return '';
}
