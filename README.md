# LNMT-30-7A · V3

中文枢轴 7 语言 / 12 方向神经机器翻译，**纯 CPU 可训练**（8 核 32 GB 起步）。

> 命名含义：**L**ightweight **NMT**，**30** 指 30 M 参数级（当前 17.8 M 主体 + 词表嵌入），
> **7** 是语言数（en/zh/ru/ko/vi/ja/de），**A** 为首版。
>
> 前身是一个端侧移植版本：v2 把 29 M 参数塞进 MCU，MEAN chrF 只有 12.66。
> V3 起放弃端侧约束，改为对标 mBART / NLLB 的通用多语 NMT，仓库随之更名。

## 现在该看哪份

| 想做什么 | 看这里 |
|---|---|
| **在魔搭上从零开训** | [`docs/START_HERE.md`](docs/START_HERE.md) |
| **数据绝不丢（8 小时限制下的保障）** | [`docs/BACKUP.md`](docs/BACKUP.md) |
| 了解设计取舍 | [`docs/DESIGN_V3.md`](docs/DESIGN_V3.md) |
| 验收标准 | [`docs/QUALITY_GATES.md`](docs/QUALITY_GATES.md) |
| 踩过的坑（43 条） | [`docs/LESSONS.md`](docs/LESSONS.md) |
| 改动记录 | [`docs/CHANGES_V3.md`](docs/CHANGES_V3.md) |
| 语料白名单与实测体积 | [`docs/CORPUS_SHORTLIST.md`](docs/CORPUS_SHORTLIST.md) |

## 最短路径

```bash
pip install -q sacrebleu opencc-python-reimplemented pyyaml
python scripts/fetch_corpus.py            # 4.6 GB 语料
python scripts/prep.py --out data/v3 --per-pair 250000
python -m src.train --config configs/cpu_8core.yaml --data data/v3 --out runs/v3 --dry-run
bash scripts/session.sh 7.5        # 一轮 7.5h，自动续训；平台上限 8h
```

## 自检

```bash
python tests/audit_v3.py        # 23 条不变量（无需语料）
python tests/test_clean.py      # 11 条清洗规则
python tests/verify_v3.py       # 端到端契约
```

`audit_v3.py` 覆盖：分词器 id 布局、目标移位、causal 不泄漏、KV cache ≡ 全量 decode、
beam=1 ≡ greedy、梯度全覆盖、ckpt 往返、best_chrf 不被覆盖、chrF2 与 sacrebleu 逐位一致。
