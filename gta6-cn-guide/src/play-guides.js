const sources = {
  fashion: ["游民星空 · 各类服装店分布", "https://www.gamersky.com/handbook/202611/2252541.shtml"],
  closet: ["PowerPyx · 服装店与套装保存", "https://www.powerpyx.com/gta-6-all-clothing-stores-locations/"],
  register: ["GTA Base · 个人载具登记", "https://www.gtabase.com/gta-6/articles/can-you-buy-cars-in-gta-6-how-to-acquire-vehicles"],
  garage: ["游民星空 · 车位与车库售价表", "https://www.gamersky.com/handbook/202611/2251478.shtml"],
  money: ["游民星空 · 现金、货物与银行账户", "https://www.gamersky.com/handbook/202611/2248910.shtml"],
  income: ["游民星空 · 各章赚钱路线", "https://www.gamersky.com/handbook/202611/2248984.shtml"],
  quarry: ["游民星空原创 · 石料厂现场图", "https://www.gamersky.com/handbook/202611/2250153.shtml"],
  dive: ["游民星空 · 肯顿的宝藏", "https://www.gamersky.com/handbook/202611/2249963.shtml"],
  wreck: ["PowerPyx · 七组沉船位置图", "https://www.powerpyx.com/gta-6-all-kenton-sets-locations-search-the-dive-sites/"],
  checklist: ["游民星空 · 100% 完成度清单", "https://www.gamersky.com/handbook/202611/2249013.shtml"],
  early: ["Ludens · 第一章任务与易漏物品", "https://www.ludens.com.tw/gta-6-chapter-1-walkthrough/"]
};

export const topics = [
  {id:"style", name:"穿搭与造型", intro:"按风格找店，把常穿的衣服存成套装。", articles:[
    {id:"find-clothing",title:"想买街头装、正装或泳装，地图该怎么筛？", steps:["打开地图的「风格」筛选，选择衣服子类。想找街头装，可以先去罪恶戴尔郡南区或孔雀湾的「帅披」。","按品牌安排行程：同品牌门店通常共享货品。运动服、正装、纪念品与泳装、旧衣各有独立类别，找鞋则切到鞋店。"],refs:["fashion","closet"]},
    {id:"save-outfits",title:"把常用搭配存进衣柜，出门也能换",steps:["在店内更衣室或家中衣柜组合上衣、裤装与配饰，保存为喜爱的套装。最多可存 15 套。","出门前在家中衣柜选好要随车携带的套装，放进后备箱。临时换装时回车旁即可。"],refs:["closet","fashion"],mission:"m4"},
    {id:"new-look",title:"第二章换造型，为什么买完衣服还没过？",steps:["理发的「新造型」和购衣的「我这身怎么样？」是两个目标。先到珍珠屋完成发型，再到服装店买衣服。","购衣目标分别检查上衣和裤子。确认两件都已经付款，再查看任务簿。"],mission:"m34",refs:["fashion"]}
  ]},
  {id:"cars",name:"买车与车库",intro:"单人剧情里，想把喜欢的车留下，要先登记载具；手机地产应用可以买车位。",articles:[
    {id:"first-car",title:"第一辆私人座驾怎样登记？",steps:["第二章做「摩西」，带一辆符合条件的车到修车厂。完成教学，在「服务」里选「登记」；首次由摩西免费办理。","以后登记会按车型收费。选项不可用时先扫描车辆：带追踪器、高级追踪器的车型需要更后面的剧情进度。"],refs:["register"],mission:"m32"},
    {id:"buy-garage",title:"第一间免费车库和最便宜的付费车库在哪？",steps:["做完「代步座驾」，盖尔霍恩港站的单车位车库随剧情取得。打开手机「罪恶城地产」查看其他可买车库。","预算有限时，凯莉郡的米切尔汽车中心是 4,000 美元的单车位。买之前比较位置和车位数，再决定是否值得专程跑一趟。"],refs:["garage","register"],mission:"m36"},
    {id:"company-cars",title:"第四章怎样给两位主角各选一辆车？",steps:["「泳池时光」之后回 Y 酒店大堂找礼宾员，按「公务车」任务去展厅。想收集车型扫描记录，可以先在展厅扫描。","跟销售走，按剧情分别为杰森、露西娅选车，再赛回酒店。这是特定任务的选车机会。"],mission:"m77",refs:["register"]}
  ]},
  {id:"money",name:"赚钱与存钱",intro:"按当前章节选择收入来源，分清口袋现金、袋中货物和家庭储蓄。",articles:[
    {id:"first-cash",title:"开局缺现金，阿波罗石料厂怎么跑？",steps:["从杰森家往北，到南罪恶戴尔郡的阿波罗石料厂。首次没开图就自驾，准备搭出租再回来时预留车费。","按原文位置图分别检查玩具熊车、屋内现金和保险柜。收藏卡与桌上藏货包属于一次性物品；重复收益会受版本影响。"],refs:["quarry"]},
    {id:"cash-bank",title:"袋里有货，为什么 ATM 存不了？",steps:["先看金额来自哪里。随身现金可以存，行李袋里显示的是货物价值，需要先找对应交付人兑换。","打开元交的 ATM 查找器，导航到机器存现金。要推进家庭储蓄，再在应用里检查家庭账户余额。"],refs:["money"],mission:"m15"},
    {id:"motel-budget",title:"第二章先交 900 房费，再筹 15,000 搬家款",steps:["已有 900 美元就回旅馆前台找琳达，避免把欠房费和搬家这两个目标混在一起。","解锁摩西后可以交付符合条件的车辆。双人活动开放后继续做委托，凑够 15,000 美元，再清掉其他必做事项等「退房」。"],refs:["income"],mission:"m41"},
    {id:"vault-unlock",title:"后期什么时候可以做银行金库？",steps:["推进到第四章后段，留意可选任务「钱就在这里……」，去咖啡馆等待并完成它。","解锁后再把金库纳入赚钱路线。攻略所列金额是单次可能收益，实际以游戏结算为准。"],refs:["income"],mission:"s4-04"}
  ]},
  {id:"collect",name:"钓鱼与寻宝",intro:"从第一次下水到沉船套组，按活动查装备、目标与交付。",articles:[
    {id:"dive-start",title:"第一次去沉船，探测器该怎么用？",steps:["在肯顿店接「岛屿之梦」，到潜点后先换船尾的潜水装备。带队穿过沟槽，再从轮盘取出金属探测器。","在粉色区慢慢改变朝向，沿增强的信号找宝物。剧情教学里的这艘沉船独立于后续七组套装。"],refs:["dive","wreck"],mission:"m9"},
    {id:"treasure-sets",title:"已经打捞过一艘船，下一组去哪里找？",steps:["先看地图上的紫色宝箱，再到「进度 → 收藏品」核对肯顿套组。清完当前批次后留意肯顿的电话和回店目标。","想做 100% 完成度，需要七组中的五组。若目标是把藏品全找齐，再对照逐船位置图补剩余两组。"],refs:["wreck","checklist"],map:true},
    {id:"fish-challenge",title:"卡尔的挑战要钓多大的鱼？",steps:["「风水」后等卡尔短信，驾船到甘比特湾的指定位置，抛锚再拿钓竿。","用小型海水拟饵找超过 2 磅的鹦嘴鱼。达标后按画面提示把结果发给卡尔，任务才会更新。"],mission:"s1-08",refs:[]}
  ]},
  {id:"missables",name:"易漏支线与物品",intro:"按故事节点处理有期限的邀约，避免推进剧情后回头找。",articles:[
    {id:"prison-pickup",title:"接露西娅出狱前，可以顺路准备什么？",steps:["「风水」后先查看安迪的来电。跟她取衣服，把袋子收进要开去监狱的车。","想要第二章旅馆的项链抵押情节，到理发店隔壁的珠宝店准备 475 美元，再去迎接露西娅。"],refs:["early"],mission:"s1-05"},
    {id:"donnie-revolver",title:"清理唐尼的车之前，别漏掉后备箱",steps:["「消失的老唐」要求整理遗物。装好任务行李后，先打开车的后备箱检查独特左轮。","确认想留的东西已取走，再进行最终的车辆处理。若要回看结果，可以在这个节点单独存档。"],refs:["early"],mission:"m21"},
    {id:"pickup-at-four",title:"露西娅的下班电话，接下后还能等多久？",steps:["「自在一日」后若接到提前下班的来电，先在通话里选接受。","用小地图或手机核对游戏时间，下午四点前到兰托礁岛社区中心接人，再送她回家。"],mission:"s1-11",refs:[]}
  ]}
];

export function topicSources(article, mission) {
  const links=article.refs.map(id=>sources[id]);
  if(mission) links.push(["任务流程图解 · "+mission.title,mission.url]);
  return links;
}
