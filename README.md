# LNMT-30-7A · V3 · 12 方向中文枢轴多语 NMT

从零自研的 encoder-decoder 神经机器翻译，**纯 CPU 训练**，覆盖中文枢轴 12 个方向：
`zh↔en / ru / ko / vi / ja / de`。

设计对标 mBART / NLLB / OPUS-MT（语言用 token 而非 embedding、Pre-LN、GELU FFN、
共享词嵌入、label smoothing、beam search + length penalty），不做蒸馏，不用 GPU。

## 硬约束

1. **不绑定部署设备**：训练与推理只要求 CPU + 内存。
2. **喂饱数据**：语料按字符预算配平，不从句子数配平；BPE 只用 train 训练。
3. **系统性排查设计缺陷**：所有"注意"都落成代码、闸门或测试。
4. **精度优先**：chrF 保留空白、同时给 chrF++、固定种子随机 + 长度分层抽样、
   bootstrap 95% CI、独立测试集。

## 目录

```
src/                模型、分词器、数据、训练、解码、评测、体检、清洗
  model.py          Transformer（含 KV-cache 增量解码 decode_step）
  tokenizer.py      按标点切分的 CJK 感知 BPE（TOKENIZER_VERSION=v3.2-punct）
  data.py           分层微批 token_steps()（strata=16，填充率 0.99）
  clean.py          抓取残留清洗（HTML 实体/零宽字符/目录页），幂等
  dedup.py          MinHash-LSH 去重
  decode.py         解码口径唯一来源 DecodePolicy（cap / beam / lp / ngram）
  preflight.py      开训前体检，任一失败拒绝训练
  train.py / evaluate.py / search.py / metrics.py / infer.py
  guard.py          持久化目录与磁盘空间检查、数据锁
  autoenv.py        硬件自适应（无卡吃满核，有卡自动配平）
scripts/
  prep.py           语料生产：6 个语种对 → 12 方向 + 闸门 + 清洗 + BPE + 打包
  hf_source.py      国内镜像平行语料读取
  fetch_corpus.py   从 OPUS 拉取白名单语料包
  fetch_heldout.py  独立测试集（Tatoeba）
  calibrate_sim.py  语义阈值标定
  harvest_opus.py   在国际带宽机器上产出预筛包（data/ship）
  overfit_test.py   过拟合测试
  eval_final.py     独立评测
  progress.py       训练进度
  session.sh        单轮训练 + 自动续训 + 到点存盘
  make_pure_v3.sh   打纯净源码包
tests/
  audit_v3.py       24 条不变量（无需语料）
  test_corpus_registry.py 9 条语料注册表一致性（无需网络）
  test_search_guard.py   23 条解码/损失断言
  test_label_pipeline.py 标签管线（需 data/smoke12）
  test_preflight.py 体检防呆（5 例，含反向测试）
  test_clean.py     清洗防呆（11 例）
  verify_v3.py      端到端契约
  test_autoenv.py   硬件自适应策略
docs/               设计、质量闸门、工作约定、修复台账、部署与备份
configs/cpu_8core.yaml   唯一在用的配置
run_v3.sh           一键流水线：prep / preflight / train / eval / all
```

## 硬件自适应（src/autoenv.py）

启动时探测一次，打印一行，写进 `runs/*/policy.json`：

| 机器 | 行为 |
|---|---|
| 无显卡 | 吃满所有 CPU 核（`--device auto` 默认），batch 保持配置值 |
| 有显卡 | bf16/fp16 自动开；batch 按显存放大（最多 6.25×），**学习率按 sqrt 同步缩放**（最多 2.5×）；给数据侧留 2 核 |
| 续训 | 沿用 checkpoint 里的 batch / lr，**换机器不改变优化轨迹** |

```bash
python -m src.train --config configs/cpu_8core.yaml --data data/v3 --out runs/v3
# 不用传 --device，两条机器同一行命令
```

## 快速开始

```bash
cd /mnt/workspace
git clone https://github.com/caidiekeji/LNMT-30-7A.git
cd LNMT-30-7A && bash start.sh
```

一条命令做完全部：环境检查 → 依赖 → 语料下载（带 sha256 校验）→ 12 方向数据生产 →
过拟合闸门 → 训练到点存盘。**中断后重跑同一条命令会从断点接上**，不需要额外参数。
操作单见 [`docs/启动训练.md`](docs/启动训练.md)。

要分步控制：

```bash
bash start.sh --check        # 只体检环境，不下载不训练（几秒）
bash run_v3.sh prep          # 只做语料 + 体检
bash run_v3.sh smoke         # 300 步真数据冒烟 + 续训接续验证（约 35 分钟）
bash scripts/session.sh 7.5  # 只跑一轮训练（到点自动存盘）
bash run_v3.sh eval          # 束搜索评测，每方向 200 句
```

只跑体检（几秒，不训练）：

```bash
python -m src.train --config configs/cpu_8core.yaml --data data/v3 --out runs/dry --dry-run
```

## 开训前的体检（`src/preflight.py`）

文件齐全 / 分词器版本 / merges sha256 / vocab 一致 / 12 方向齐全 / 每方向样本量 /
分词器自洽（重编码长度比 1.00±0.03）/ 中文多字 token 占比 >0.02 / train 非空 /
**train 与 valid 解码后无抓取残留**（小数据集全量扫）/ 序列末位 `<eos>`。

任一项失败 → `SystemExit`，不进入训练。

## 解码口径（`src/decode.py`）

所有入口（`train.evaluate` / `evaluate.py` / `infer.py` / `eval_final.py` / `overfit_test.py`）
共用同一个 `DecodePolicy`，ckpt 里存 `decode_policy` 与 `DECODE_POLICY_VERSION`。默认：
`beam=4, lp=1.0/step, ngram=0, cap=3.0×src+8（下界 32，上界 min(256, pos_cap-1)）`。

- **评分路径强制关护栏**（`scoring=True` 把 ngram 压回 0）：分数衡量的是模型本身。
- 训练期评测与最终评测同尺，`best_chrf` 与 `evaluate.py` 的 MEAN 可直接比。
- 口径版本变了，旧分数不可直接比较 —— 结果 JSON 里带 `decode_policy.version`。
- ckpt 里没有 `decode_policy` 的老权重会用当前默认，并打印一条明确提示。

## 自检

```bash
python tests/audit_v3.py            # 24 条不变量（无需语料）
python tests/test_corpus_registry.py # 9 条语料注册表一致性（无需网络，秒级）
python tests/test_clean.py          # 11 条清洗规则
python tests/test_search_guard.py   # 23 条解码/损失断言（含 EOS 加权、lp_mode）
python tests/test_label_pipeline.py # 标签管线：移位/语言 token/忽略位/往返（需 data/smoke12）
python tests/test_preflight.py      # 5 条体检闸门
python tests/verify_v3.py           # 端到端契约
python tests/test_autoenv.py        # 硬件自适应策略（含伪造显卡的边界）
```

`audit_v3.py` 覆盖：分词器 id 布局、目标移位、causal 不泄漏、KV cache ≡ 全量 decode、
beam=1 ≡ greedy、梯度全覆盖、ckpt 往返、best_chrf 不被覆盖、chrF2 与 sacrebleu 逐位一致、
**评分口径由 `src/decode.py` 单一来源保证**（源码不得出现第二套 cap）。

`test_corpus_registry.py` 是补在"审计全绿但一开机就崩"这个盲区上的：它锁定
`CORPORA` / `MANUAL_ALIGNED` 必须是"真的有下载实现"的语料子集，并且验证
`collect()` 在全部下载失败时能安静走完 6 个方向。**改语料清单必须同步跑这一份。**

## 实测数字（2 核 3GB 云主机）

| 项目 | 实测 |
|---|---|
| 分层微批 16×~1k token | 峰值 RSS **1.46 GB**，10.3 s/step（2 核） |
| 单批 32k token（旧做法） | 21 GB，本机必 OOM |
| 填充率 | 分层微批 **0.990**，步内长度 std 46.7 |
| KV-cache 解码 | 8 句×60 步 beam=4：**0.77 s**（无缓存 5.84 s，7.6×） |
| 清洗 | zh-ru 51.5 万行丢 1.35%（目录页）、改写 7.7%；残留 0 |

## 数据

`data/ship/` 是预筛好的中文-德/俄语料（约 240 MB），不随源码包分发。
没有它时 `prep.py` 会走 hf-mirror 拉取；`test_preflight.py` 会明确 SKIP 而不是假装通过。

## 本轮修了什么（v3.3 系统性排查）

1. **解码口径四套合一**：`train.evaluate` / `evaluate.py` / `eval_final.py` / `infer.py`
   各有一套 cap 与 lp 默认值，同一权重能报出三个分数。现全部走 `src/decode.py`。
2. **评分不再被护栏污染**：`--ngram` 默认由 3 改为 0，`scoring=True` 强制关。
3. **`ce_loss` 分母固定**：`eos_weight>1` 时旧实现除以 `w.sum()`，loss 量级随权重漂移。
4. **EOS 不被 label smoothing**：旧实现把 EOS 的概率摊到全词表，削弱停止监督。
5. **`lp_mode=step` 的最终排序**：每步归一化探索、末尾却按 final 重排，效果被抹掉。
6. **评测内存自适应**：写死预算，cap 放大后直接 OOM（rc=137）。
7. **数据指纹加 sha256**：以前只记条数与 vocab，换同条数数据能静默续训。
8. **preflight 小数据集全量扫**：抽 240 条对"只脏 1 条"命中率 17%。

细节见 [`docs/FIXES_V3.3.md`](docs/FIXES_V3.3.md)。
