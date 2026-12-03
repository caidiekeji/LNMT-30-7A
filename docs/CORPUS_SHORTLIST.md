# 语料白名单（核实后定稿）

判定依据：能否直接得到、是否人工对齐、规模、领域、实测抽样质量。

## 留：12 个方向的主源

| 方向 | 主源 | 规模 | 获取 | 领域 |
|---|---|---|---|---|
| 中英 | **UNPC**（OPUS） | **1,600 万** | 1.53 GB，训练机下 | 联合国公文 |
| 中俄 | **UNPC**（OPUS） | 同量级 | 同上 | 联合国公文 |
| 中日 | **CCMatrix-v1-Ja_Zh-filtered** | **284 万**（621 MB） | hf-mirror 直下 | 网页，已过滤 |
| 中日 | WCC-JC 2.0（备用） | 215 万 | 邮件申请 | 网页人工对齐 |
| 中韩 | **aihub-kozh base-1m** | **100 万**（235.9 MB，MIT） | hf-mirror 直下 | 社科·新闻 |
| 中越 | **kaihe 网文** | **1,600 万**（5.0 GB） | hf-mirror | 玄幻网文（降采样 ~100 万） |
| 中德 | **CCMatrix de-zh** | **约 1,500 万**（1.3 GB，带 LASER 分数） | OPUS，训练机下 | 网页挖掘，强过滤后约 400–600 万 |
| 中德 | News-Commentary + MultiUN + WikiMatrix | 约 70 万 | OPUS 小包，国内可下 | 新闻/公文/百科，人工 |

## 弃：明确不用

| 源 | 理由（实测） |
|---|---|
| OpenSubtitles（中文侧） | 社区机翻（"我只是做了33/33/33了"）、繁体 13.7%、1.4% 是 ≤8 字碎片；中德包 122.7 MB 同样弃 |
| **OPUS DGT** | de-zh **404**——欧盟 24 语体系里没有中文 |
| **OPUS PHP** | de-zh **404** |
| **OPUS Wikipedia** | de-zh **404**（v1 / v1.0 均试） |
| **WMT data.statmt.org** | 只有 en-de 等欧洲对；中文只有 zh-en 新闻，无 zh-de |
| GuoFeng 中德 | 只有章节级对齐，官方自述含 mistranslation |
| moa/Chinese-Vietnamese-literature | 《红楼梦》类文言文，会污染现代汉语 |
| Tanzil | 古兰经，宗教文体 |
| Tatoeba（训练） | 每对几千句，只作测试集 |
| JParaCrawl 中日 | 不存在（JParaCrawl 是日英） |
| WCC-JCL 歌词 | 无公开入口 |
| AI Hub 原站 | 需韩国本土认证，已由 HF 镜像替代 |

## 有限可用：NiuTrans ComMT

只有 4 个语言对：**de-en / zh-en / ru-en / cs-en**，无 zh-de 直连。
de-en `train.general_trans.json` 14.6 MB，分领域（law / it / medical / literature / colloquial）+ 术语表 + APE + 文档级。
**定位：评测集与领域微调，不是训练主料。**

## 现状：没有空缺语种

| 语言 | 可得规模 | 相对中英 |
|---|---|---|
| 英 | 1,600 万 | 1× |
| 俄 | 1,600 万 | 1× |
| 越 | 1,600 万+ | 1× |
| 德 | **400–600 万**（CCMatrix 过滤后） | 1/3 |
| 日 | 284 万 | 1/6 |
| 韩 | 100 万 | 1/16 |

德语从上一版判定的「唯一缺口」升为第二梯队——CCMatrix de-zh 补上了量。
韩语 100 万是绝对短板，但中韩公开语料确实到此为止。

## 下载路径（关键）

国内直连 OPUS 实测 **13–22 KB/s**：CCMatrix 1.3 GB 需 28 小时，不可行。
**所有大包改由训练机（魔搭 8 核 32 GB）下载，云主机只跑代码与校验。**
小包（<25 MB：News-Commentary / MultiUN / WikiMatrix / XLEnt / TED2020 / QED）云主机可直下。
