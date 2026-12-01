# GTA 6 中文攻略站 · 莱昂尼达手册

按当前游戏进度查攻略。你可以勾选已完成的主线，查看接下来能做的支线；也可以按穿搭、赚钱、买车等玩法找资料，点进原攻略核对条件。网站由 JackCui 制作。

![攻略站首页和三平台攻略入口](docs/images/overview.png)

## 在自己的电脑上打开

1. 安装 Node.js **22.13 或更高版本**，完整解压源码包。
2. Windows 用户双击根目录下的 **启动攻略站.cmd**。首次启动需要联网安装依赖，随后会构建网站并打开浏览器。
3. 保持终端窗口开启。首页默认地址为 `http://127.0.0.1:4287/`。如果这个端口已被占用，以终端打印的地址为准。在 WorkBuddy 内置浏览器中也可以打开同一地址。

习惯用命令行的读者可以进入含 `package.json` 的目录，依次执行以下命令。修改源码后，再次构建并重启服务。

```sh
npm ci
npm run build
npm start
```

## 跟着第一章试一次支线提醒

打开 **章节攻略 → 第一章 → 支线**，就能单看这一章的支线。带有「留意时限」标记的条目值得先点开，详情里可以查看任务条件和攻略出处。

![第一章切换到支线筛选后，任务列表显示时限标记](docs/images/chapters.png)

切回「全部」，找到主线 **风水**，勾选左侧完成框，再打开 **我的进度**。这次演示只勾选了这一项，页面就列出了 5 条可跟进的支线，并把它们归在「完成『风水』后」下面。提醒依据你手动勾选的记录计算。若游戏里还没做到这里，再点一次完成框即可取消。

![我的进度列出完成风水后可跟进的五条支线](docs/images/progress.png)

## 按问题找攻略

| 想查的事 | 打开哪里 | 可以怎么用 |
| --- | --- | --- |
| 第一间车库怎么领？ | 顶部「全网搜攻略」 | 输入「车库」，看文字攻略的标题和出处，点进原文；切到站内搜索可以查已经整理的条目。 |
| 想换穿搭，或者找赚钱方法 | 分类清单 | 按玩法打开条目，查看步骤和来源，做完后勾选。 |
| 想看大家最近在讨论什么 | 首页「三平台攻略」 | 切换 B 站、抖音、小红书查看已有结果。支持转写的视频可以按需提取口播稿。 |
| 想回顾自己玩到哪里 | 我的进度 → 生成我的《罪城晚报》 | 用已记录的进度生成一份游戏晚报。 |

![全网搜车库后的文字攻略结果](docs/images/search.png)

### 选车：比较两辆车再留车位

在「选车」里按车名搜索，依次选择两辆车后点击对比。下面是 **Coquette 64 和 Growler** 的实测页面，两张实机图下方按行列出登记费、后备箱和免费获取信息。点击车型可继续查看资料来源。

![Coquette 64 与 Growler 的双车对比，包含图片、登记费与储物信息](docs/images/compare.png)

### 地图：从地点名找到点位

打开「收集地图」，输入英文地点名 **Shipwreck**，再点击结果。地图会定位到对应点位，右侧显示类别、区域和可查看的来源。也可以先按收集品类型缩小范围。

![地图中搜索 Shipwreck 并选中结果后的点位与详情](docs/images/map.png)

## 项目数据放在哪里

从启动窗口打开 **攻略站数据目录**，或在首页地址后加上 `/data-directory.html`。例如输入「玩法分类清单」，可以查看这组数据来自哪个文件，再展开记录核对字段。热门攻略会显示本次接口的缓存状态。

![数据目录搜索玩法分类清单后的记录列表](docs/images/catalog.png)

| 数据或功能 | 源码位置 |
| --- | --- |
| 章节、任务、前置关系和支线截止条件 | `src/missions.json` |
| 穿搭、赚钱、买车等玩法清单 | `src/play-guides.js` |
| 车型资料、对比界面和照片 | `src/car-data.js`、`src/car-catalog.js`、`src/car-*.webp` |
| 地图底图和收集点位 | `src/map.html` 内的 `map-data` |
| 文字攻略索引、搜索和资讯抓取 | `src/guide-index.json`、`src/guide-index.mjs`、`src/web-search.mjs`、`src/feed.mjs` |
| 三平台采集结果和转写 | `src/social.json`、`tools/collect-social.py`、`tools/transcribe-bili.py`、`transcripts/` |
| 本地服务、数据目录和进度数据库 | `server.mjs`、`tools/catalog.mjs`、`tools/preview-db.mjs`、`drizzle/` |
| 网页入口与构建 | `src/index.html`、`src/app.js`、`build.mjs` |

本地版使用 **Node.js、原生 JavaScript 和 SQLite**。启动后，玩家进度默认保存在解压目录下的 `.local/preview-data/progress.sqlite`。换电脑想接着用自己的进度，先关闭服务，再连同这个数据库文件一起迁移。章节、车型、地图和已保存的攻略数据随源码提供；联网搜索、打开来源和刷新资讯需要网络。

<details>
<summary>可选配置：新增采集、转写与远程部署</summary>

设置 `GUIDE_LOCAL_WORK` 可以指定采集与转写工具的工作目录，默认使用项目内的 `.local`。

- **三平台采集**使用 Python、yichen-unified-search、OpenCLI 和 bili。需要登录的平台使用本机浏览器会话。红狐小红书适配器通过 `REDFOX_SCRIPT` 和 `REDFOX_API_KEY` 读取脚本位置和授权。
- **新口播稿**使用转写 Python 环境、zhconv、视频音频下载脚本、ffprobe、带 Whisper 滤镜的 FFmpeg 和相应模型。随包的已完成样例可直接查看。
- **远程部署**可为服务端处理器绑定 `SOCIAL_DATA` 对象存储和 `PROGRESS_DB` 数据库，并设置 `EXPORT_PROOF_SHA256`。登录入口由部署端提供，经过服务端验证的用户标识通过每个请求的 `authenticatedUserId` 传入。桥接脚本通过 `GUIDE_SITE_ORIGIN` 选择远程站点。

</details>
