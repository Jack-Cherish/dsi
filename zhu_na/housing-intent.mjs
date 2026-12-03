export function seeksHome(title='',body='') {
  // Ignore tenant requirements, invitations addressed to prospective tenants.
  const tidy=s=>s.replace(/要求租(?=[客户期金])/g,'要求').replace(/(?:想租|求租)(?:客|户|的人|的朋友|的姐妹|的小伙伴|的可以|的联系)|(?:不是|非)求租|招租求租客/g,' ');
  const head=tidy(title), text=tidy(body), both=head+'\n'+text;
  const explicit=/求(?:北京|北京市).{0,8}转租房|有转租的(?:朋友|房东).{0,5}(?:私信|联系)我|有.{0,8}剩.{0,5}个月转租的吗|一起找房|找房搭子|手上没(?:有)?房|求(?:一[间套]|个房|整租|合租(?!室友|伙伴)|合租房|租(?!客|户|期|金|房者)|短租|长租|转租|一居|两居|次卧|主卧|房源)|(?:我|本人|我们|想|打算|准备|希望)(?:在.{1,12})?(?:找房(?:子|源)?|租一(?:间|套|居))|(?:想|希望)(?:在.{1,15})?(?:整租|合租一|租个|租一|租房|租主卧|租次卧|租.{0,8}附近)|蹲(?:一[套间个]|个转租|个房源)|有(?:没有|无).{0,12}(?:房源|转租|房子可租)|有房(?:源)?的.{0,6}(?:联系|私信|滴我)|带图带价来/;
  if(explicit.test(head))return true;
  // A renter can mention both kinds of offers while asking others to supply one.
  const request=/求(?:个人|房东|房主|业主)(?:直租|转租|房源)|(?:求|蹲)(?:一套)?(?:房东)?转租房源/;
  const alternatives=/(?:直租|转租|整租|合租)\s*(?:或(?:者)?|和|、|\/)\s*(?:个人|房东)?(?:直租|转租|整租|合租)\s*(?:都|均|也)?(?:可(?:以)?|能接受)/;
  const tenantContext=/预算|需要在|想(?:要|在|找)|希望|我(?:们)?(?:打算|计划)|带(?:图带)?价.{0,5}(?:我|私)/;
  if(request.test(both) || /已租到|已找到房(?:子|源)/.test(head) || (alternatives.test(both) && tenantContext.test(both)))return true;
  const offered=/个人转租|房东直租|房主直租|出租|转租.{0,6}(?:主卧|次卧)|招(?:租|室友)|房源介绍/;
  if(offered.test(head)){
    return /(?:^|[。\n！!])\s*(?:急|诚心|本人|我们|我想)?(?:求租|求整租|求转租|找房子|找房源|想租一|有没有.{0,8}房源)/m.test(text);
  }
  return explicit.test(text)||(/(?:找房(?!东)|求房|租房需求|预算.{0,8}\d)/.test(both) && !offered.test(both));
}
