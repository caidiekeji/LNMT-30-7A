# 在魔搭上从零开训（照着敲就行）

目标机器：**魔搭 CPU 环境 8 核 32 GB**（镜像 `ubuntu22.04-py312-torch2.3.1-1.40.1`）。
工作目录固定在 `/mnt/workspace`——这是免费实例**唯一持久化**的位置，
放 `/root` 或 `/tmp` 重启就没了。

---

## 0. 先看磁盘

```bash
df -h /mnt/workspace && free -g | head -2 && nproc
```

要能空出 **12 GB** 以上：语料 4.6 GB + 打包后的数据集约 3 GB + 词表/日志/checkpoint 约 2 GB。

---

## 1. 拿代码

```bash
cd /mnt/workspace && rm -rf nmt_v3 && \
git clone https://<TOKEN>@github.com/caidiekeji/LNMT-30-7A.git nmt_v3 && \
cd nmt_v3 && git remote set-url origin https://github.com/caidiekeji/LNMT-30-7A.git && \
git log --oneline -3
```

`<TOKEN>` 换成你的 GitHub token。**clone 完立刻把 remote 里的 token 去掉**（上面第二行已经做了），
否则它会明文躺在 `.git/config` 里。

> 国内 clone GitHub 偶尔卡住。卡超过 3 分钟就用 CDN 包替代：
> `curl -sL -o v3.tar.gz "<CDN链接>" && tar xzf v3.tar.gz --strip-components=1`

---

## 2. 装依赖

镜像已带 torch 2.3.1 / numpy，只补三个小的：

```bash
pip install -q sacrebleu opencc-python-reimplemented pyyaml && \
python -c "import torch,sacrebleu,opencc,yaml;print('torch',torch.__version__,'依赖齐全')"
```

---

## 3. 拉语料（4.6 GB，魔搭带宽下约 5–15 分钟）

```bash
python scripts/fetch_corpus.py --list          # 先看清单
python scripts/fetch_corpus.py                 # 再全下
```

断点续传是内置的：中途断了重跑同一条命令，会从 `.part` 接着下，不会从头来。
下完 `data/raw/` 里应该是 10 个 zip。

**另外 4 个方向不落盘**，由 `scripts/hf_source.py` 从 hf-mirror 流式读
（zh-ja 284 万 / zh-ko 100 万 / zh-vi 6.7 GB / zh-en 兜底 100 万），打包时自动接上，
不需要你单独处理。

---

## 4. 打包成训练集

```bash
python scripts/prep.py --out data/v3 --raw data/raw --per-pair 250000 --vocab-size 32768 2>&1 | tee logs/prep.log
```

`--per-pair 250000` = 每个方向最多 25 万句（自动扩成双向 50 万），6 个方向约 **300 万句对**。
这是 CPU 能训完的上限；想先小规模验通，把它改成 `50000`（约 60 万句对，1 epoch 十来小时）。

跑完检查：

```bash
ls -lh data/v3 && cat data/v3/meta.json | head -20
```

必须有 `train/valid` 各 5 个 `.npy` + `meta.json` + `tokenizer/`。

---

## 5. 开训前体检（几秒，必跑）

```bash
python -m src.train --config configs/cpu_8core.yaml --data data/v3 --out runs/v3 --dry-run
```

它会实测 12 个方向是否齐全、词表 sha256 是否对得上、中文压缩率、长度分布、
验证集是否泄漏。**任何一项红就停下别训**——这类问题训 40 小时也不会自己好。

---

## 6. 正式训练：**一轮 7.5 小时，跑完再跑下一轮**

平台单次最长 8 小时、到点 SIGKILL。所以不要试图一次跑完，用 `session.sh`：

```bash
bash scripts/session.sh 7.5
```

它会自己判断"从头训"还是"`--resume` 续训"，并在 7.5 小时主动存盘退出（留 30 分钟余量）。
日志写到 `logs/session_MMDD-HHMM.log`。

**不需要传 `--device`**。启动时脚本会自动探测：

```
[auto] 无 CUDA → 吃满 8 个 CPU 核，batch 保持配置值（实测最优） | device=cpu amp=off batch_tokens=16384 ...
```

这行同时写进了 `runs/*/policy.json`，事后可查这台机器到底用了什么参数。
如果以后换到带显卡的机器，**同一条命令**即可，会变成：

```
[auto] 检测到 NVIDIA A100 80.0 GB（bf16）→ batch 16384→102400（6.25×），lr ×2.50 | device=cuda amp=bf16 ...
```

batch 放大时学习率按 sqrt 同步缩放，二者是一组，不会只放大一个。续训时一律沿用
checkpoint 里的 batch/lr（换机器也不改变优化轨迹）。

看到这行就是正常收工，不是报错：

```
[max-hours] 已跑 7.50h，主动保存 snap_1203-2230.pt 并退出 (step=xxxxx)
```

**下一轮原样再跑 `bash scripts/session.sh 7.5`**，脚本会自己接上，不用你记得传 `--resume`。

存盘策略：`save_every: 150`（约 12 分钟）+ 退出时带时间戳的 `snap_*.pt` +
`torch.save` 走原子写（`.tmp` → `os.replace`）。最坏情况丢 12 分钟，不会出现
"ckpt 写坏、上一份也没了"。

> 数据保障的完整设计、8 小时节奏表、出事后的恢复步骤，见 **`docs/BACKUP.md`**。

`--eval-samples 2400` 已写进脚本 = 每方向 200 句算 chrF，95% CI 半宽约 2 分。
写成 600（默认）时每方向只有 50 句、半宽 4.5 分，`best.pt` 的选择基本等于随机。

---

## 7. 看进展

```bash
tail -f logs/train_v3.log | grep -E "eval|plan|done"
python scripts/progress.py runs/v3        # 有现成的进度汇总
```

判读要点：

- `[plan]` 那行给出总步数和 warmup 步数，warmup 应在 5% 左右；如果 warmup 接近总步数，
  说明 `batch_tokens` 配错了
- `valid_chrf` 是**对外口径**（与 sacrebleu 逐位一致），拿它和别人比
- `valid_macro_strict` 是**严格口径**（保留空白、词边界错了就掉分），`best.pt` 按它挑
- 如果 `valid_chrf` 涨但 `valid_macro_strict` 不涨，说明模型在堆字、词边界是烂的

---

## 常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| `IndexError: index out of range in self` | 序列长度超过 `pos_emb` 容量 | 检查 `configs/cpu_8core.yaml` 的 `max_len` 与数据是否同源 |
| `[preflight] 拒绝开训：缺方向` | `--per-pair` 太小，有的方向被验证集吃光 | 提高 `--per-pair`，或降低 `--valid-per-dir` |
| zip 只有 2.7 MB 且打不开 | 代理返回的 502 残缺页被当成功 | 删掉重跑，`fetch_corpus.py` 有体积校验，正常不会发生 |
| 训练第 1 个 epoch 就被杀（rc=137） | 内存打满 | 降 `batch_tokens`（16384 → 8192）或 `strata`（16 → 8） |
| `eval` 一次要十几分钟 | 未收敛模型不吐 `<eos>`，跑满长度上限 | 已内置按源句长度封顶（`min(96, 2*src_max+8)`），若仍慢就降 `--eval-samples` |
