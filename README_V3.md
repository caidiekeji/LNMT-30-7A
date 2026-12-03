# LNMT-30-7A · V3 · 12 方向中文枢轴多语 NMT

从零自研的 encoder-decoder 神经机器翻译，**纯 CPU 训练**，覆盖中文枢轴 12 个方向：
`zh↔en / ru / ko / vi / ja / de`。

设计对标 mBART / NLLB / OPUS-MT（语言用 token 而非 embedding、Pre-LN、GELU FFN、
共享词嵌入、label smoothing、beam search + length penalty），不做蒸馏，不用 GPU。

## 硬约束

1. **不绑定部署设备**：训练与推理只要求 CPU + 内存，不产出 TFLite / 固件资产。
2. **喂饱数据**：语料按字符预算配平，不从句子数配平；BPE 只用 train 训练。
3. **系统性排查设计缺陷**：所有"注意"都落成代码、闸门或测试（见下文）。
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
  preflight.py      开训前 10 项体检，任一失败拒绝训练
  train.py / evaluate.py / search.py / metrics.py / infer.py
scripts/
  prep.py           语料生产：6 个语种对 → 12 方向 + 八道闸门 + 清洗 + BPE + 打包
  hf_source.py      国内镜像平行语料读取
  fetch_heldout.py  独立测试集（Tatoeba）
  calibrate_sim.py  语义阈值标定
  harvest_opus.py   在国际带宽机器上产出预筛包（data/ship）
  overfit_test.py   Gate2 过拟合测试
  progress.py       训练进度
tests/
  verify_v3.py      13 组端到端自检
  test_preflight.py 体检防呆（5 例，含反向测试）
  test_clean.py     清洗防呆（8 例，全部来自真实脏样本）
docs/               设计对照、变更审计、踩坑台账、质量闸门、工作约定
configs/cpu_8core.yaml   唯一在用的配置
run_v3.sh           一键流水线：prep / preflight / train / eval / all
```

## 快速开始

```bash
pip install -r requirements.txt
# 1) 生产语料（12 方向；预筛包放 data/ship 可跳过直连 OPUS）
bash run_v3.sh prep
# 2) 体检 + 过拟合 + 正式训练（体检不过直接拒绝）
bash run_v3.sh train
# 3) 评测：每方向 200 句，chrF / chrF++ / 95% CI
python -m src.evaluate --ckpt runs/v3/best.pt --data data/v3 --n 200 --beam 4
```

只跑体检（几秒，不训练）：

```bash
python -m src.train --config configs/cpu_8core.yaml --data data/v3 --out /tmp/x --dry-run
```

## 开训前的 10 项体检（`src/preflight.py`）

文件齐全 / 分词器版本 / merges sha256 / vocab 一致 / 12 方向齐全 / 每方向样本量 /
分词器自洽（重编码长度比 1.00±0.03）/ 中文多字 token 占比 >0.02 /
train 非空 / **train 与 valid 解码后无抓取残留**。

任一项失败 → `SystemExit`，不进入训练。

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

## 测试

```bash
python tests/test_clean.py       # 不需要语料
python tests/verify_v3.py        # 缺 data/ship 时压缩率项自动 SKIP
python tests/test_preflight.py   # 需要 data/ship/zh-de.tsv
```

三套测试都通过，才算"代码可用"；其中 `test_preflight.py` 里有 4 个反向用例
（伪造版本号 / 篡改 merges / 逐字切数据 / valid 混入 HTML 实体），必须全部被拦。
