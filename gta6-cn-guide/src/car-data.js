const wiki=id=>'https://grandtheftautowiki.com/vehicles/'+id;
const base=id=>'https://www.gtabase.com/gta-6/vehicles/'+id;
const test=id=>['GameSight · 实机图与车辆面板',wiki(id)];
export const cars=[
  {id:'coquette',name:'艳妇 ’64',model:'Invetero Coquette ’64',brand:'非凡',type:'经典车',alias:'艳妇 老科尔维特 1964 coquette64',edition:'丰塔纳停车场版本',
   fee:29150,feeNote:'常规登记价。第二章摩西的首次免费登记可用在这辆无追踪器的车上。',
   cargo:'无后备箱',cargoNote:'无法用它存放货物或备用套装。',free:'可免费开走',route:'白天十点后，到卡普里丰塔纳赛车运动店后方，找停车场右后角的旧车。保留首次免费名额才可免这笔登记费。',
   credit:'GameSpot Guides / 游民星空',refs:[['游民星空 · 取车位置、费用与后备箱','https://www.gamersky.com/handbook/202611/2252484.shtml']]},
  {id:'growler',name:'凡妮莎的粉色 Growler',model:'Pfister Vanessa’s Growler',brand:'菲斯特',type:'跑车',alias:'粉色保时捷 咆哮者 粉色跑车 凡妮莎 菲斯特',edition:'凡妮莎专属涂装',
   fee:29450,feeNote:'实机车辆面板所列登记费。解锁车库时可以直接取得车辆。',
   cargo:'可储物 · 2 格',cargoNote:'GTA Base 的凡妮莎专属版本资料列出 Storage 2。',free:'可免费取车',route:'第三章搬进罪城公寓后，查看凡妮莎笔记本上的消息。前往 La Perle 的车库输入 92665，即可取走粉色跑车。',
   credit:'GamesRadar+ / Rockstar Games',refs:[['GamesRadar+ · 实机图与免费取车','https://www.gamesradar.com/games/grand-theft-auto/gta-6-growler-pink-porsche/'],['Leonipedia · 登记费面板','https://leonipedia.com/guides/vanessas-growler/'],['GTA Base · 专属版储物容量',base('vanessas-growler')]]},
  {id:'bison-3800',name:'野牛 3800',model:'Bravado Bison 3800',brand:'冒险家',type:'皮卡',alias:'野牛皮卡 货车 野牛3800',edition:'红白双排座',
   fee:13500,feeNote:'GameSight 扫描的红白双排版本。',cargo:'有货斗 · 6 格',cargoNote:'车型面板列出 6 个座位、6 格储物空间。',free:'可免费开走',route:'第二章，在盖尔霍恩港铁路货场外的路边找车。攻略实测的车辆未锁、无追踪器，留作私人载具需办理登记。',
   credit:'GameSight / PS5 实机',refs:[test('bison-3800')]},
  {id:'ganado',name:'杰森的加纳多 ’70',model:'Vapid Jason’s ’70 Ganado',brand:'威皮',type:'皮卡',alias:'瓦皮德 加纳多 甘纳多 杰森皮卡 1970',edition:'杰森的个人座驾',
   fee:null,feeText:'已在名下',feeNote:'杰森从开局就拥有这辆车，无需再次登记。',cargo:'有开放式货斗',cargoNote:'实机地图卡显示有储物额度，可携带货物。',free:'开局自带',route:'第一章即可使用杰森的个人皮卡。推进早期修车流程后，还可以联系 Joey 把车送来。',
   credit:'GameSight / PS5 实机',refs:[test('ganado')]},
  {id:'dubsta',name:'弗雷迪的白色迪布达',model:'Benefactor Freddie’s Dubsta',brand:'贝飞特',type:'SUV',alias:'白色大G 弗雷迪 迪布达 迪布斯塔',edition:'弗雷迪地堡版本',
   fee:6250,feeNote:'白色地堡版本的扫描价。攻略记录的 GTA$14,500 是卖价。',cargo:'专属版待核实',cargoNote:'基础款资料列出储物 6 格；白色地堡版本的实机攻略没有展示容量。',free:'可免费开走',route:'在莱昂尼达湖北侧完成弗雷迪的地堡防御支线。飓风预警后选择离开，杰森会驾驶白色迪布达出库。',
   credit:'GameSight / PS5 实机',refs:[test('dubsta'),['GTA Base · 基础款储物数据',base('dubsta')]]},
  {id:'tulip',name:'杰森的郁金香 ’72',model:'Declasse Jason’s ’72 Tulip',brand:'绝致',type:'肌肉车',alias:'德克莱斯 郁金香 1972 杰森红车 早餐行动',edition:'杰森的红色轿跑',
   fee:null,feeText:'剧情自动登记',feeNote:'这里展示杰森的剧情车；完成对应任务后已登记在名下。',cargo:'可储物',cargoNote:'地图卡实测藏货价值上限为 GTA$780，未公布格数。',free:'主线奖励',route:'完成第二章「早餐行动」（Breakfast Run），红色郁金香会成为杰森的个人座驾。',
   credit:'GameSight / PS5 实机',refs:[test('tulip'),['剧情奖励 · 早餐行动','https://allthings.how/gta-6-72-tulip-jasons-car/']]},
  {id:'firebug-dominator',name:'Firebug 公路霸者',model:'Vapid Firebug Dominator',brand:'威皮',type:'肌肉车',alias:'纵火虫 火虫 瓦皮德 霸者 支配者',edition:'红黑涂装特别版',
   fee:2950,feeNote:'此特别版扫描面板的登记报价。',cargo:'可储物 · 2 格',cargoNote:'车辆详情页显示双座、2 格储物。',free:'可免费开走',route:'第二章，前往盖尔霍恩港的 La Cascara 汽车旅馆，在停车场找红黑涂装的车。实测版本有警报、无追踪器。',
   credit:'GameSight / PS5 实机',refs:[test('firebug-dominator')]},
  {id:'truth-and-justice-caracara',name:'星条旗卡拉卡拉',model:'Vapid Truth & Justice Caracara',brand:'威皮',type:'皮卡',alias:'正义 真理 瓦皮德 卡拉卡拉4x4 星条旗皮卡',edition:'Truth & Justice 特别版',
   fee:5550,feeNote:'此星条旗版本的扫描价。',cargo:'有开放式货斗',cargoNote:'实机图可见后货斗；这一涂装版本的储物格数待核实。',free:'可免费开走',route:'第二章到盖尔霍恩港，在 June Warehouse 东面的围栏院子找星条旗皮卡。攻略实测该车可直接开走，登记需另付费。',
   credit:'GameSight / PS5 实机',refs:[test('truth-and-justice-caracara')]},
  {
    "id": "walton",
    "name": "沃尔顿 ’81",
    "model": "Declasse ’81 Walton",
    "brand": "绝致",
    "type": "皮卡",
    "alias": "老沃尔顿 锈皮卡",
    "edition": "1981 年款",
    "fee": 3400,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "第二章，盖尔霍恩港的 Brooks Boatworks 院内有辆生锈的小皮卡。实测车门上锁，有警报，无追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/walton"
      ]
    ]
  },
  {
    "id": "grouse",
    "name": "格劳斯 ’92",
    "model": "Willard ’92 Grouse",
    "brand": "威拉德",
    "type": "双门轿跑",
    "alias": "老轿跑 格劳斯",
    "edition": "1992 年款",
    "fee": 1400,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "第二章，到盖尔霍恩港 Watkins Auto Parts，在摩西的院里找。实测车辆上锁，无警报和追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/grouse"
      ]
    ]
  },
  {
    "id": "bison-900",
    "name": "野牛 900 ’95",
    "model": "Bravado ’95 Bison 900",
    "brand": "冒险家",
    "type": "皮卡",
    "alias": "野牛900 白色老皮卡",
    "edition": "白色单排座",
    "fee": 7400,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在路边取车",
    "route": "第二章，到盖尔霍恩港郊外的农路和小镇找白色单排座。攻略遇到的那辆已经解锁，也没有追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/bison-900"
      ]
    ]
  },
  {
    "id": "burrito",
    "name": "屌客 ’98",
    "model": "Declasse ’98 Burrito",
    "brand": "绝致",
    "type": "厢式车",
    "alias": "货车 面包车 布里托",
    "edition": "1998 年货运版",
    "fee": 8000,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "第二章，留意盖尔霍恩港商铺和工地的停车区。攻略扫描的两辆货车都上了锁，没有警报或追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/burrito"
      ]
    ]
  },
  {
    "id": "asterope-gz",
    "name": "阿斯特罗普 GZ",
    "model": "Karin Asterope GZ",
    "brand": "卡林",
    "type": "轿车",
    "alias": "卡林 星光 普通轿车",
    "edition": "GZ 版",
    "fee": 1650,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "第二章，在盖尔霍恩港 Starlet Motel 附近的停车场找。实测车门上锁，有警报，无追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/asterope-gz"
      ]
    ]
  },
  {
    "id": "astron",
    "name": "宇航 SUV",
    "model": "Pfister Astron",
    "brand": "菲斯特",
    "type": "SUV",
    "alias": "阿斯特龙 宇航 保时捷",
    "edition": "现代款豪华 SUV",
    "fee": null,
    "feeNote": "该次扫描未提供登记报价。",
    "cargo": "可储物 · 6 格",
    "cargoNote": "实机车型详情面板显示储物容量为 6 格。",
    "free": "免费留车待核实",
    "route": "第二章可在 Paradise Wines 葡萄园停车场看见。实测车使用无钥匙门锁，有警报和标准追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/astron"
      ]
    ],
    "feeText": "报价待核实"
  },
  {
    "id": "baller-st-d",
    "name": "行者 ST-D",
    "model": "Gallivanter Baller ST-D",
    "brand": "悠游",
    "type": "SUV",
    "alias": "揽胜 行者ST-D",
    "edition": "ST-D 版",
    "fee": null,
    "feeNote": "该次扫描未提供登记报价。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "免费留车待核实",
    "route": "第一章，110 号县道旁的酒吧停车场就有一辆。攻略作者当时尚未解锁无钥匙启动工具，未能把车开走。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/baller-st-d"
      ]
    ],
    "feeText": "报价待核实"
  },
  {
    "id": "banshee",
    "name": "女妖",
    "model": "Bravado Banshee",
    "brand": "冒险家",
    "type": "跑车",
    "alias": "班希 女妖跑车",
    "edition": "葡萄园双座版",
    "fee": null,
    "feeNote": "该次扫描未提供登记报价。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "免费留车待核实",
    "route": "第二章，在 Paradise Wines 葡萄园的停车场能看见这辆双座跑车。实测车需要无钥匙解锁工具，并有标准追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/banshee"
      ]
    ],
    "feeText": "报价待核实"
  },
  {
    "id": "bison",
    "name": "野牛",
    "model": "Bravado Bison",
    "brand": "冒险家",
    "type": "皮卡",
    "alias": "野牛标准版 现代野牛",
    "edition": "白色现代款",
    "fee": 9000,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "在盖尔霍恩港外的果园和农田找白色皮卡。攻略扫描到的现代款上了锁，有警报，无追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/bison"
      ]
    ]
  },
  {
    "id": "bison-1800",
    "name": "野牛 1800",
    "model": "Bravado Bison 1800",
    "brand": "冒险家",
    "type": "皮卡",
    "alias": "野牛1800 银色皮卡",
    "edition": "银色 1800 版",
    "fee": 8250,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在路边取车",
    "route": "第二章到盖尔霍恩港镇内的铁路桥下，找银色皮卡。攻略拍到的这辆没锁车，警报也已关闭。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/bison"
      ]
    ]
  },
  {
    "id": "chavos-xs",
    "name": "查沃斯 XS",
    "model": "Dinka Chavos XS",
    "brand": "丁卡",
    "type": "轿车",
    "alias": "查沃斯XS 紧凑轿车",
    "edition": "XS 版",
    "fee": 4000,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "第二章，在盖尔霍恩港 Starlet Motel 附近停车场找。实测车辆上锁、有警报，无追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/chavos-xs"
      ]
    ]
  },
  {
    "id": "dominator",
    "name": "公路霸者",
    "model": "Vapid Dominator",
    "brand": "威皮",
    "type": "肌肉车",
    "alias": "霸者 支配者 标准版",
    "edition": "现代标准版",
    "fee": 9900,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "攻略在高速公路旁的二手车场找到现代款。这里的报价对应车场里上锁的双门车，Firebug 特别版在目录中单列。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/dominator"
      ]
    ]
  },
  {
    "id": "dorado",
    "name": "多拉多",
    "model": "Bravado Dorado",
    "brand": "冒险家",
    "type": "SUV",
    "alias": "家庭SUV 多拉多",
    "edition": "家庭 SUV",
    "fee": 4000,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "第二章，在盖尔霍恩港 Starlet Motel 附近停车场找。攻略记录的这辆有警报，无追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/dorado"
      ]
    ]
  },
  {
    "id": "gauntlet-hellfire",
    "name": "铁腕地狱火",
    "model": "Bravado Gauntlet Hellfire",
    "brand": "冒险家",
    "type": "肌肉车",
    "alias": "铁腕 地狱火 挑战者",
    "edition": "紫色高速公路版本",
    "fee": 28400,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在车流中取车",
    "route": "第二章，在盖尔霍恩港附近的 I-404 高速找紫色肌肉车。实测车辆未上锁但装有标准追踪器，登记前需处理追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/gauntlet-hellfire"
      ]
    ]
  },
  {
    "id": "greta",
    "name": "格蕾塔",
    "model": "BF Greta",
    "brand": "BF",
    "type": "轿车",
    "alias": "格雷塔 通勤车",
    "edition": "银色四门版",
    "fee": 2900,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在路边取车",
    "route": "第二章，在盖尔霍恩港街头找银色四门车。攻略记录的样车没有上锁。车辆受损时要先修理才能登记。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/greta"
      ]
    ]
  },
  {
    "id": "montagne",
    "name": "蒙塔涅 SUV",
    "model": "Vapid Montagne",
    "brand": "威皮",
    "type": "SUV",
    "alias": "蒙塔涅 蒙塔尼",
    "edition": "中型 SUV 版",
    "fee": 2650,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "第二章，在盖尔霍恩港 Starlet Motel 附近停车场找。攻略扫描的 SUV 有警报，无追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/montagne"
      ]
    ]
  },
  {
    "id": "montagne-xl",
    "name": "蒙塔涅 XL",
    "model": "Vapid Montagne XL",
    "brand": "威皮",
    "type": "皮卡",
    "alias": "蒙塔涅 蒙塔尼 XL",
    "edition": "XL 全尺寸皮卡",
    "fee": 3400,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "第二章可在 Watkins Auto Parts 院内以及盖尔霍恩港街头找到。摩西用这款车演示开锁，样车有警报，无追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/montagne-xl"
      ]
    ]
  },
  {
    "id": "penumbra",
    "name": "露西亚的半影",
    "model": "Maibatsu Lucia’s Penumbra",
    "brand": "麦霸子",
    "type": "双门轿跑",
    "alias": "半影 半影跑车 露西娅",
    "edition": "露西亚的红色座驾",
    "fee": null,
    "feeNote": "攻略中的地图卡显示该车已登记在露西亚名下。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "角色自带",
    "route": "第二章查看露西亚的个人载具。红色双门轿跑带大尾翼，地图卡上已登记在她名下，离车较远时可用 Scooter Bros 叫车。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/penumbra"
      ]
    ],
    "feeText": "已在名下"
  },
  {
    "id": "reclaimer",
    "name": "开拓者 Reclaimer",
    "model": "Vapid Reclaimer",
    "brand": "威皮",
    "type": "皮卡",
    "alias": "回收者 现代皮卡",
    "edition": "现代双排座",
    "fee": 10750,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "免费留车待核实",
    "route": "攻略在盖尔霍恩港夜间的路边遇到这款皮卡。实测车需要无钥匙解锁工具，有警报和标准追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/reclaimer"
      ]
    ]
  },
  {
    "id": "riata",
    "name": "里亚塔",
    "model": "Vapid Riata",
    "brand": "威皮",
    "type": "越野车",
    "alias": "利亚塔 越野皮卡",
    "edition": "摩西的升高皮卡",
    "fee": 11250,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "免费留车待核实",
    "route": "第二章可以在 Watkins Auto Parts 的院内看到摩西的车。样车有无钥匙门锁、警报和标准追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/riata"
      ]
    ]
  },
  {
    "id": "smuggler-caracara",
    "name": "走私者卡拉卡拉",
    "model": "Vapid Smuggler Caracara",
    "brand": "威皮",
    "type": "皮卡",
    "alias": "走私者 橙色皮卡 卡拉卡拉",
    "edition": "橙色船厂特别版",
    "fee": 5550,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "可储物 · 6 格",
    "cargoNote": "实机车型详情面板显示储物容量为 6 格。",
    "free": "可在场景中取车",
    "route": "第二章，到盖尔霍恩港东北部 Brooks Boatworks 船厂找橙色皮卡。攻略实测车门未锁、无追踪器，另付登记费即可留车。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/smuggler-caracara"
      ]
    ]
  },
  {
    "id": "speedo",
    "name": "迅游 Speedo",
    "model": "Vapid Speedo",
    "brand": "威皮",
    "type": "厢式车",
    "alias": "速跑 货车 面包车 迅游",
    "edition": "全尺寸货运版",
    "fee": 6750,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在车流中取车",
    "route": "第二章，在 I-404 西向公路、盖尔霍恩国际赛车场与港口出口附近的车流中找。攻略遇到的货车未上锁，也没有追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/speedo"
      ]
    ]
  },
  {
    "id": "stanier-g2",
    "name": "斯坦尼尔 G2",
    "model": "Vapid Stanier G2",
    "brand": "威皮",
    "type": "轿车",
    "alias": "斯坦尼尔 民用版 史丹尼",
    "edition": "民用四门版",
    "fee": 3650,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在场景中取车",
    "route": "在盖尔霍恩港工业区停车场找民用版。攻略也记录了 Hamlet 警车，登记费和配图均取自民用版。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/stanier-g2"
      ]
    ]
  },
  {
    "id": "toros",
    "name": "托罗斯",
    "model": "Pegassi Toros",
    "brand": "佩嘉西",
    "type": "SUV",
    "alias": "托罗丝 兰博基尼",
    "edition": "豪华 SUV",
    "fee": null,
    "feeNote": "该次扫描未提供登记报价。",
    "cargo": "可储物 · 6 格",
    "cargoNote": "实机车型详情面板显示储物容量为 6 格。",
    "free": "免费留车待核实",
    "route": "第二章，到 Paradise Wines 葡萄园停车场找。实测车辆有无钥匙门锁和高级追踪器，攻略没有记录免费留车的流程。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/toros"
      ]
    ],
    "feeText": "报价待核实"
  },
  {
    "id": "vivanite",
    "name": "蓝铁矿 Vivanite",
    "model": "Karin Vivanite",
    "brand": "卡林",
    "type": "厢式车",
    "alias": "蓝铁矿 商务车 MPV 家庭车",
    "edition": "侧滑门家用版",
    "fee": 9900,
    "feeNote": "实机扫描或车库面板记录的登记报价，对应本页所示版本。",
    "cargo": "储物待核实",
    "cargoNote": "现有实机攻略未列出此版本的可用储物格数。",
    "free": "可在车流中取车",
    "route": "第二章，在盖尔霍恩港附近 I-404 高速车流中找红色家用车。攻略扫描到的那辆未上锁，没有追踪器。",
    "credit": "GameSight / PS5 实机",
    "refs": [
      [
        "GameSight · 实机图与车辆记录",
        "https://grandtheftautowiki.com/vehicles/vivanite"
      ]
    ]
  }
];
