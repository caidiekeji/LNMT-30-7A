# 语料白名单（核实后定稿）

判定依据：能否**自动下载**、是否人工对齐、规模、领域、实测抽样质量。

本文所有数字都是 2026-12-04 对 `object.pouta.csc.fi` 逐 pair 探测的结果。
探测方式：`curl -r 0-3` 取前 4 字节，只有返回 `PK\x03\x04`（合法 zip 头）才算可用。
**不要用 HTTP 状态码判断**——该对象存储对不存在的 key 返回 404，body 是 271 字节的
XML 错误页，而外层代理会先回 `HTTP/1.1 200 Connection Established`；按状态码判断会把
404 全误认成可用（本轮踩过这个坑，zh-ko / zh-vi 一度被误判为"有多源覆盖"）。

## 一、6 个方向的实测覆盖矩阵

| 方向 | 可用源（按体积降序） | 源数 | 最大源 |
|---|---|---|---|
| zh-en | CCMatrix 5.60 GB / UNPC 1.43 GB / MultiUN 838 MB / WikiMatrix 99 MB / News-Commentary 28.3 MB / TED2020 28.2 MB(zh_cn) / TED2020 1.1 MB / QED 0.7 MB | 8 | 5.6 GB |
| zh-ru | UNPC 1.80 GB / CCMatrix 1.10 GB / MultiUN 966 MB / News-Commentary 22.4 MB / WikiMatrix 17.1 MB / TED2020 1.2 MB / QED 0.6 MB | 7 | 1.8 GB |
| zh-ko | **CCMatrix 319 MB** / WikiMatrix 6.0 MB / TED2020 1.1 MB / QED 0.7 MB | 4 | 319 MB |
| zh-vi | **CCMatrix 588 MB** / WikiMatrix 10.7 MB / TED2020 1.1 MB / QED 0.6 MB | 4 | 588 MB |
| zh-ja | CCMatrix 787 MB / WikiMatrix 29.4 MB / TED2020 1.1 MB / QED 0.6 MB / News-Commentary 0.2 MB | 5 | 787 MB |
| zh-de | CCMatrix 1.27 GB / News-Commentary 22.1 MB / MultiUN 19.0 MB / WikiMatrix 13.3 MB / TED2020 1.0 MB / QED 0.6 MB | 6 | 1.27 GB |

**这张表最重要的结论：CCMatrix 是 zh-ko 与 zh-vi 的唯一大体量 OPUS 源。**
去掉它，zh-ko 只剩 8.5 MB、zh-vi 只剩 12.4 MB——连目标量（每方向 24 万对）的零头都不够。
所以 `VERSIONS` 里必须有 `"CCMatrix": "v1"`，`CORPORA` 里也必须保留它，两者缺一即崩。

**EMEA 是唯一一个 6 个方向全空的库**（欧洲药品局 24 语，本就没有中文侧）。
它是英文枢轴时代的遗留项，已从 `CORPORA` 移除。

## 二、留：主源

| 方向 | 主源 | 规模 | 获取通道 | 领域 |
|---|---|---|---|---|
| 中英 | **UNPC** | 1,600 万（1.43 GB） | OPUS 直连（训练机下） | 联合国公文 |
| 中英 | CCMatrix en-zh | 5.6 GB，过滤后数百万 | OPUS + LaBSE | 网页挖掘 |
| 中俄 | **UNPC** + MultiUN | 1.80 GB / 20 万对 | OPUS 直连 | 联合国公文 |
| 中韩 | **aihub-kozh base-1m** | **100 万**（235.9 MB，MIT） | hf-mirror 直下 | 社科·新闻 |
| 中韩 | CCMatrix ko-zh | 319 MB | OPUS | 网页挖掘（兜底） |
| 中越 | **kaihe 网文** | 1,600 万（5.0 GB，降采样） | hf-mirror | 玄幻网文 |
| 中越 | CCMatrix vi-zh | 588 MB | OPUS | 网页挖掘（兜底） |
| 中日 | **CCMatrix-v1-Ja_Zh-filtered** | 284 万（621 MB） | hf-mirror | 网页，已过滤 |
| 中日 | ALT | **2.0 万**（见第四节） | NICT 直链 | 新闻（人工） |
| 中德 | **CCMatrix de-zh** | 1.27 GB（过滤后 400–600 万） | OPUS | 网页挖掘 |
| 中德 | News-Commentary + MultiUN + WikiMatrix | 约 55 万 | OPUS 小包 | 新闻/公文/百科，人工 |
| 中德 / 中俄 | 本机预筛包 `data/ship/zh-de.tsv`、`zh-ru.tsv` | 51 万行 / 51.5 万行 | 随包分发 | 已过闸门的成品 |

## 三、弃：明确不用

| 源 | 理由（实测） |
|---|---|
| OpenSubtitles（中文侧） | 社区机翻（"我只是做了33/33/33了"）、繁体 13.7%、1.4% 是 ≤8 字碎片 |
| **OPUS DGT** | de-zh **404**——欧盟 24 语体系里没有中文 |
| **OPUS PHP** | de-zh **404** |
| **OPUS Wikipedia** | de-zh **404**（v1 / v1.0 均试） |
| **EMEA** | 6 个方向全部 0 条，无中文侧 |
| **WMT data.statmt.org** | 只有 en-de 等欧洲对；中文只有 zh-en 新闻，无 zh-de |
| GuoFeng 中德 | 只有章节级对齐，官方自述含 mistranslation |
| moa/Chinese-Vietnamese-literature | 《红楼梦》类文言文，会污染现代汉语 |
| Tanzil | 古兰经，宗教文体 |
| Tatoeba（训练用） | 每对几千句，只作测试集，进训练必然过拟合 |
| JParaCrawl 中日 | 不存在（JParaCrawl 是日英） |
| AI Hub 原站 | 需韩国本土认证，已由 HF 镜像替代 |

## 四、ALT：这一轮新接进来的

NICT 的 Asian Language Treebank，直链固定、无需注册：

```
https://www2.nict.go.jp/astrec-att/member/mutiyama/ALT/ALT-Parallel-Corpus-20191206.zip
```

包结构与 OPUS 不同：一个 zip 里每个语种一个 `data_<lang>.txt`，**按行号对齐**，
每行是 `SNT.80188.1<TAB>句子`。实测 zh / ja / vi / en 各 **20,106 行**，四语严格对齐，
中文侧是简体，内容为新闻类（时事/体育），人工质量。

- 支持方向：**zh-ja、zh-vi、zh-en**（ALT 没有 ru / ko / de）
- 规模定位：**2 万对，当不了主力**。价值在两处：① zh-vi 目前只有 CCMatrix 挖掘源和
  kaihe 网文，ALT 是唯一的干净新闻人工源；② zh-ja 补 2 万对无噪声句子
- 实现：`scripts/prepare_data.py` 的 `_fetch_alt()`，由 `fetch_pair` 按语料名路由

## 五、知道、评估过、决定不接入的三个

| 源 | 为什么没接 |
|---|---|
| **RuZhCorp**（中俄） | `ruzhcorp.ruscorpora.ru` 需注册后人工下载，无稳定直链，自动化拿不到。且 zh-ru 已有 UNPC 1.8 GB + MultiUN 966 MB 人工语料，不缺 |
| **WCC-JC 2.0**（中日） | GitHub 只放 20 万对 demo，全量 139.8 万需发邮件申请；语料是字幕，口语体裁与本书面定位冲突。zh-ja 现有 284 万已够 |
| **WCC-JCL**（中日歌词） | 网易云歌词，文学/口语体裁，与"书面正式"定位直接冲突；同样需申请 |

这三个之前被写进了 `MANUAL_ALIGNED` 却没有任何下载实现，属于"声明了但拿不到"——
运行到就 `KeyError`。已移除，改为在本表记录。

## 六、有限可用：NiuTrans ComMT

只有 4 个语言对：**de-en / zh-en / ru-en / cs-en**，无 zh-de 直连。
de-en `train.general_trans.json` 14.6 MB，分领域（law / it / medical / literature / colloquial）
+ 术语表 + APE + 文档级。
**定位：评测集与领域微调，不是训练主料。**

## 七、现状：每个方向能拿到多少

| 语言 | 可得规模 | 相对中英 | 主要通道 |
|---|---|---|---|
| 英 | 1,600 万+ | 1× | OPUS 直连（UNPC 1.43 GB） |
| 俄 | 1,600 万+ | 1× | OPUS 直连 + 预筛包 |
| 越 | 1,600 万+ | 1× | hf-mirror（kaihe 5 GB，降采样） |
| 德 | 400–600 万（过滤后） | 1/3 | OPUS + 预筛包 |
| 日 | 284 万 + 2 万 | 1/6 | hf-mirror + ALT |
| 韩 | 100 万 + 约 30 万 | 1/16 | hf-mirror（aihub）+ CCMatrix |

没有空缺语种，但**日语、韩语明显偏薄**，这是数据的客观限制，不是代码问题。
要提高这两档，最有效的动作是补 WCC-JC 2.0 全量（需发邮件）和更大规模的日中挖掘语料。

## 八、自动下载的现实耗时（魔搭 8 核实例）

`collect()` 的取数顺序：**人工语料(OPUS) → 本机预筛包 → HF 镜像 → OPUS 全量兜底**。

- OPUS 直连国内约 5–50 KB/s。UNPC 中英 1.43 GB 要跑数小时；`download()` 里有
  `--speed-limit 30000 --speed-time 90` 闸门，低于 30 KB/s 会主动放弃并提示
- HF 镜像约 30 MB/s，zh-ko / zh-vi / zh-ja 的实际主力（aihub 235 MB、kaihe 5 GB）走这条
- 所以 zh-en / zh-ru 会先在 OPUS 上花时间（拿的是高质量人工语料，值得），
  zh-ko / zh-vi / zh-ja 会快速失败到 HF 镜像，几分钟内拿到量
- `NM_FORCE_OPUS=1` 强制走 OPUS；`NM_SKIP_SIM=1` 跳过 LaBSE 过滤
