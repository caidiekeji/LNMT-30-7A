# LNMT-30-7A · V3

中文枢轴 7 语言 / 12 方向神经机器翻译，**纯 CPU 可训练**（8 核 32 GB 起步）。
**同一份代码，有卡自动吃满卡、没卡自动吃满核**，不用改参数也不用选设备。

> 命名含义：**L**ightweight **NMT**，**30** 指 30 M 参数级（当前 17.8 M 主体 + 词表嵌入），
> **7** 是语言数（en/zh/ru/ko/vi/ja/de），**A** 为首版。
>
> 前身是一个端侧移植版本：v2 把 29 M 参数塞进 MCU，MEAN chrF 只有 12.66。
> V3 起放弃端侧约束，改为对标 mBART / NLLB 的通用多语 NMT，仓库随之更名。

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

## 现在该看哪份

| 想做什么 | 看这里 |
|---|---|
| **在魔搭上从零开训** | [`docs/START_HERE.md`](docs/START_HERE.md) |
| **数据绝不丢（8 小时限制下的保障）** | [`docs/BACKUP.md`](docs/BACKUP.md) |
| 了解设计取舍 | [`docs/DESIGN_V3.md`](docs/DESIGN_V3.md) |
| 验收标准 | [`docs/QUALITY_GATES.md`](docs/QUALITY_GATES.md) |
| 踩过的坑（58 条） | [`docs/LESSONS.md`](docs/LESSONS.md) |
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
python tests/audit_v3.py            # 24 条不变量（无需语料）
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

## 解码口径（`src/decode.py`）

所有入口（`train.evaluate` / `evaluate.py` / `infer.py` / `eval_final.py` / `overfit_test.py`）
共用同一个 `DecodePolicy`，ckpt 里存 `decode_policy` 与 `DECODE_POLICY_VERSION`。默认：
`beam=4, lp=1.0/step, ngram=0, cap=3.0×src+8（下界 32，上界 min(256, pos_cap-1)）`。

- **评分路径强制关护栏**（`scoring=True` 把 ngram 压回 0）：分数衡量的是模型本身。
- 训练期评测与最终评测同尺，`best_chrf` 与 `evaluate.py` 的 MEAN 可直接比。
- 口径版本变了，旧分数不可直接比较 —— 结果 JSON 里带 `decode_policy.version`。
- ckpt 里没有 `decode_policy` 的老权重会用当前默认，并打印一条明确提示。

## 本轮修了什么（v3.3 系统性排查）

1. **解码口径四套合一**：`train.evaluate` / `evaluate.py` / `eval_final.py` / `infer.py`
   各有一套 cap 与 lp 默认值，同一权重能报出三个分数。现全部走 `src/decode.py`。
2. **评分不再被护栏污染**：`evaluate.py` 的 `--ngram` 默认 3，等于每条分数都是
   tri-gram 禁令改写后的输出，而审计只查字符串所以没发现。现默认 0，`scoring=True` 强制关。
3. **`ce_loss` 分母固定**：`eos_weight>1` 时旧实现除以 `w.sum()`，loss 量级随权重漂移。
4. **EOS 不被 label smoothing**：旧实现把 EOS 的概率摊到 32768 类上，削弱停止监督。
5. **`lp_mode=step` 的最终排序**：每步按归一化分数探索，最后却用 `nll/final_denom` 重排，
   把 step 效果抹掉。现用 `score` 张量裁决。
6. **评测内存自适应**：写死 `32*96`，cap 放到 256 后 8 句就 OOM（rc=137）。
7. **数据指纹加 sha256**：以前只记条数与 vocab，换同条数数据能静默续训。
8. **preflight 小数据集全量扫**：抽 240 条对「只脏 1 条」命中率 17%。

回归：`audit_v3` 24/24、`test_search_guard` 23/23、`test_label_pipeline` PASS、
`test_preflight` 5/5、`test_clean` 11/11、`verify_v3` 全过、`test_autoenv` 全过。
