# v3 改动说明（供第三方复核）

复核目标：确认「三个致命缺陷 + 七个严重缺陷」确实被改掉了，而不是只改了文档。

- 基线：`baseline-v2/`（= 训练出 chrF 12.66 那一版的源码，从 `v2-bundle.tar.gz` 解出）
- 当前：`src/ scripts/ configs/`
- 逐行差异：`changes-vs-v2.patch`（`diff -ruN` 生成，含新增文件的完整内容）

---

## 一、5 分钟复核

```bash
tar xzf LNMT-30-7A-v3-src.tar.gz && cd LNMT-30-7A-v3
pip install torch pyyaml numpy        # 无需 GPU、无需联网
python tests/verify_v3.py             # 7 组 20 项自检，末尾打印 PASS/FAIL
```

自检覆盖：词表布局、CJK 切分单元、三语压缩率、collate 语言条件化、前向反向、
贪心/束搜索起始 token、Gate2 过拟合。任何一项失败即非 0 退出。

再看差异：

```bash
less changes-vs-v2.patch              # 或
diff -ruN baseline-v2/src src
```

---

## 二、逐项对照表

| # | 缺陷 | 改在哪 | 怎么验证 |
|---|---|---|---|
| A2 | 目标端无语言信号 | `src/model.py: decode()` 去掉语言参数 → 改为 `tgt_in` 首 token 即 `<tgt_lang>`；`src/data.py: collate()` 写入该 token | `collate` 断言 `tgt_in[0,0] == LANG_OFFSET + tgt_id`；同源句多目标语言输出正确 |
| A1 | CJK 逐字切导致 merge 失效 | `src/tokenizer.py: pretokenize()` 用 `_CJK_RUN` + 按标点切（v3.1；v3.0 的 8 字窗口已被证明有缺陷，见第七节） | `pretokenize("今天天气很好…")` 返回 `["今天天气很好","，","我们一起去公园散步吧"]` |
| A3 | BPE 语料按句子数配平 | `scripts/prep.py` 改为 `--bpe-chars-per-lang`，按字符预算采样 | 需在真实 12 方向语料上跑 `prep`，本地未跑（见第五节） |
| B4 | 语料只用 8-10% | `run_v3.sh: PER_PAIR` 默认 8 万（原 5.85 万），可提到 20 万 | 配置项，无需验证 |
| B5 | 训练量仅 Chinchilla 12% | `configs/cpu_8core.yaml: epochs 4`、`run_v3.sh` 支持分阶段 | 见 DESIGN_V3 第五节预算表 |
| B6 | ReLU FFN | `src/model.py: FFN` 默认 gelu，另实现 swiglu | `build_model` 打印 `act=gelu` |
| B8 | 每方向仅 10 句评测 | `run_v3.sh` 评测 `--n 200`；`prep.py --valid-per-dir 200` | 评测输出每方向标 `(200 sentences)` |
| B9 | 纯贪心解码 | 新增 `src/search.py: beam_search()`；`evaluate/infer/train` 全改用 | 自检第 6 组；`--beam 1` vs `--beam 4` 可对比 |
| B10 | 无重复惩罚 | `src/search.py: _banned_ngram()`，默认 `no_repeat_ngram=3` | 参数可关（0）对比样例 |
| — | decoder 缺 tgt padding mask | `src/data.py: Batch.tgt_mask` + `model.decode(tgt_pad_mask=)` | 自检断言 `tgt_mask[:,0].all()` |
| — | `pos_emb` 放不下语言 token | `src/model.py: pos_emb = max_len + 2` | 前向不越界即通过 |
| — | 旧脚本用老接口 | `scripts/overfit_test.py`、`scripts/eval_final.py` 同步 | `overfit_test.py` 实跑 PASS |

---

## 三、关键改动的 before / after

**1) decoder 的语言信号（A2，最严重）**

```python
# baseline-v2/src/model.py
def encode(self, src, src_mask, src_lang, tgt_lang):
    x = self.tok_emb(src) + self.pos_emb(pos)
    x = x + self.src_lang_emb(src_lang)[:, None, :] + self.tgt_lang_emb(tgt_lang)[:, None, :]
    ...
def decode(self, memory, memory_mask, tgt_in):        # ← 没有任何语言信息
    x = self.tok_emb(tgt_in) + self.pos_emb(pos)

# src/model.py
def encode(self, src, src_mask):                       # 源端 <lang> 已在 token 序列里
    x = self.tok_emb(src) + self.pos_emb(pos)
def decode(self, memory, memory_mask, tgt_in, tgt_pad_mask=None):
    x = self.tok_emb(tgt_in) + self.pos_emb(pos)       # tgt_in[0] 就是 <tgt_lang>
```

**2) CJK 切分（A1）**

```python
# baseline-v2
out.extend(p for p in _CJK_SPLIT.findall(chunk) if p)   # 逐字 → 单字 piece 无内部 pair

# src/tokenizer.py
for run in _CJK_RUN.findall(chunk):
    if _is_cjk(ord(run[0])):
        out.extend(run[i:i + _CJK_MAX_PIECE] for i in range(0, len(run), _CJK_MAX_PIECE))
```

**3) BPE 语料配平（A3）**

```python
# baseline-v2：每方向 2M/12 行，中/日/韩字符量只有德/俄的 1/4
per_dir = max(1, 2_000_000 // max(len(dirs), 1))

# scripts/prep.py：每语种固定字符预算
for lang in sorted(by_lang):
    for s in lines:
        if used >= args.bpe_chars_per_lang: break
        f.write(s + "\n"); used += len(s)
```

**4) 束搜索（B9/B10）** — 新增 `src/search.py`，未改动其它逻辑。

---

## 四、我跑的验证与实际数值

| 验证 | 结果 |
|---|---|
| 中文 tokens/字符（多样化语料，8000 词表） | v2 1.05 → **0.69**（-35% 解码步） |
| 冒烟：前向/反向/形状 | 通过，梯度正常 |
| Gate2 过拟合（16 条 / 400 步） | **16/16 逐字复现**，loss 6.11 → 0.0054 |
| 同源句多目标语言 | en→zh 中文、zh→ru 俄文、zh→ko 韩文，**无串语种** |
| 玩具数据全流程（prep 等价打包 → train 72 步 → beam 评测） | 跑通，MEAN 69（玩具，无参考价值） |
| `tests/verify_v3.py` | 7 组 20 项 **PASS** |

### 复核时请注意：以下数字是乐观的

1. **`verify_v3.py` 里中文 0.26 tokens/字符不可信**。那份语料是 4 个句子重复 600 遍，
   词表把整句背下来了。真实值是第三节的 **0.69**，最终值要看 data/v3 上的 G1 实测。
2. **束搜索只验证了形状、起始 token、不崩**。没有验证「beam=4 的 chrF 一定高于 beam=1」——
   那需要真模型，等 P0 训完用同一 checkpoint 跑两次对比。
3. **`beam_search` 的「已完成 beam 冻结」分支没有独立单测**。逻辑是
   `nll = where(prev_fin, 父 beam 的 nll, 新 nll)`，建议复核者重点看这一段。

---

## 五、明确没做的事（不要以为是漏了）

| 项 | 状态 | 原因 |
|---|---|---|
| `src/export_onnx.py` / `scripts/export_tflite.py` / `firmware/*` | **未适配，跑不了新权重** | 设备约束已解除，等模型定型后按 K30/Y66 重做 |
| `tests/compare_bpe.py` | **已加硬保护，直接报 skip 退出** | C 侧 `bpe.c` 还是 v2 字节布局（byte→id 4），与新布局冲突 |
| `scripts/prep.py` 的字符配平 | **未在真实 12 方向语料上实跑** | 需要联网下载 OPUS，本地只验证了逻辑与参数解析 |
| 模型放大（100M+） | 未做 | CPU 训练不起，先修正确性再谈规模 |
| 蒸馏 / 回译 | 未做 | 管线有 bug 时放大数据只会放大 bug |
| RoPE / ALiBi | 未做 | 95 分位长度 50 子词，长句不是瓶颈 |
| `num_langs` 配置项 | 已从 `ModelConfig` 移除，旧 yaml 里留着也不会报错 | `from_dict` 只取已知字段 |

---

## 六、如果要打回我，最可能的三处

1. ~~`_CJK_MAX_PIECE = 8` 是拍的~~ —— **已被推翻并删除**（v3.1 按标点切，见第七节）。
2. **语言 token 用 7 个（每语言一个）而非 12 方向各一个**，同语种双向共享。
   NLLB 用目标语言单 token、mBART 用单 token，我跟随了；但「方向 token」也有人说更准。
3. **`label_smoothing` 保持 0.1**，在 32k 词表上偏高，可能压住收敛；没做 0.05/0.1 对比。

这三条都是「合理但未经消融」的选择，写在 DESIGN_V3 里但没有实验支撑——如果复核要求
每个超参都有依据，这三处会被挑出来。

---

# 七、第三轮修复（针对第二次复核与我的自查）

第二次复核推翻了我对 **P0-6** 的否定（我用批平均长度相关系数 +0.031 作判据，但每个 batch
都被塞满 32768 token，平均长度天然趋同 —— 判据对"是否按长度排过序"不敏感），并把
**P1-1（8 字窗口）** 认定为真缺陷。这一节逐条给出改法、以及**改完之后实测到的数**。

| # | 条目 | 我原来怎么做的 | 现在怎么做 | 证据 |
|---|---|---|---|---|
| 1 | P0-10 chrF 去空白 | `strip_ws=True`，空格差异被抹平 | 默认 `strip_ws=False`；`word_order` 支持 chrF++；`corpus_chrf` 默认 **micro**（全语料 n-gram 累加后再算 P/R，与 sacrebleu 同口径） | `"the cat is on the table"` vs 去空格版：**100.00 → 35.98** |
| 2 | P0-2 finished beam 挤占 top-k | 只冻结分数，已结束的假设仍参与 top-k | 取 top-k 前把 `finished` 的位置整体置 `NEG`；全禁则回退不禁；finished 位统一补 `<eos>` | stub 模型输出 `[4,5,6,6,6,6,6]`（无 eos 后垃圾），旧版为 `[4,2,6,6,6,6,6,6]` |
| 3 | P0-6 伪 shuffle | `argsort(cost + rand*6)`，抖动 6 / 跨度 500 = 按长度排序后切块 | `token_batches(scheme="random")`：先 `rng.permutation` 再顺序装桶；`bucket_window>0` 可折中 | 批内长度 std 中位：**bucket 0.0 / random 11.0**（全局 44.6），旧机制为 0.8 |
| 4 | P1-1 8 字窗口 | `_CJK_MAX_PIECE = 8` 硬切 | **按标点切**，标点单独成 piece，40 字仅作超长兜底；`_CJK_RANGE` 补 Jamo/兼容字母/全角/扩展 B–F，`_is_cjk` 同步 | 无标点 37 字长句现在是一个 piece（旧版切成 5 段）；`𠮷` 被正确识别 |
| 5 | P1-3 `min_pair_freq=2` | — | 保留 `min_pair_freq=2` **但记档**：对方已认错（自造 Zipf 语料复现自己的前提），真实语料 32501 merges 全部学完 | 6 万对真实语料 100% 学完，1.4 分钟 |
| 6 | P1-4 前缀去重误杀 | `h2 = md5(s[:40])` | `src/dedup.py`：MinHash-LSH（5-gram / 8 哈希 / 4 band），要求 8 位全等（≈J≥0.95）才判重，另有精确去重兜底 | 同前缀不同内容**不再误杀**；完全重复与"只多一个句号"仍被去掉；**5.1 万句/秒**，2 万句真实语料保留 99.5% |
| 7 | P1-5 分词器见过验证集 | 先建 BPE 再切 valid | 先切 train/valid，**BPE 只用 train_rows** | 自检里断言 `set(held) & train_set == ∅` |
| 8 | P0-7 取样非随机 | `by_dir[key][:n]`（文件顺序头部） | `rng.choice` 固定种子 + **按长度分层**（每档至少 3 条，>30 子词单列统计） | 评测打印每方向 `len p50` 与 `>=30 子词` 占比 |
| 9 | 统计口径 | 只报一个平均数 | 加 **bootstrap 95% CI**（方向×句子两层重采样）；`eval_samples` 128 → **600**（每方向 50） | n=20/方向时打印 `95% CI [3.41, 4.40]` |
| 10 | best.pt 用 greedy 选 | 训练期 `beam=1`，验收 `beam=4` | 训练期评测即 `beam=4`，与验收同口径 | `evaluate(..., beam=4)` |
| 11 | 续训记账 | 只存 `step`，按 step 跳批 | checkpoint 存 `(epoch, batch_idx, total_steps, data_fingerprint)`，按位置接续；`epochs` 不足直接报错退出而不是空跑 | — |
| 12 | warmup 写死 4000 | 总步数 4688，结束 LR 仍是峰值 92% | `warmup_ratio: 0.05` × **实际总步数**，启动时打印 `[plan] … warmup=234 (5.0%)` | 末步 LR/峰值 = **0.223** |
| 13 | 保留位可被生成 | `lm_head` 不屏蔽 | 推理时 `logp[:, [pad, unk]] = NEG`；`<pad>` 不会再被 decode 截成空串 | — |
| 14 | 长句截断丢 EOS | 直接切尾 | `PackedParallel._cut()` 截断时把末位写成 `<eos>`，并累计 `truncated` | 16 限制下长句末位 = 2 |
| 15 | `run_v3.sh` 吞错 | `inspect_v2.py … \|\| true` | 全部改判 `PIPESTATUS`；评测失败不写 `runs/DONE` | `bash -n` 通过 |
| 16 | **我自己重写引入的 bug** | `corpus_chrf` 调 `_f(p, r)` 少传 `beta` | 已修，并写进自检 | 相同语料 chrF=100.00 |

## 16 项之外，我主动补的两条

- **`src/dedup.py` 独立成模块**：`prep.py` 会 import `hf_source`（依赖数据集下载库），
  自检不该被迫装它，所以去重逻辑单独放 `src/`，两边共用。
- **`tests/verify_v3.py` 重写为 13 组**：分词用**训练集里没有的真实句子**测压缩率
  （8000 词表 0.81 tokens/字符；32k 词表在 6 万对上是 0.55–0.61），
  并新增束搜索回归、批内方差、截断保 EOS、chrF 空白、MinHash、warmup 六项。
  当前 `python tests/verify_v3.py` → **全部 PASS**。

## 仍然没解决 / 没验证的（别当成已完成）

| 项 | 状态 | 说明 |
|---|---|---|
| 随机装桶的 padding 代价 | **未在真实 32k 数据上实测** | 只在玩具数据上看通，预计步时 +20~50%，需要一次 300 步实测才有数 |
| 独立测试集 | **未接入** | 现在的 valid 仍是同一批 OPUS 的另一 slice，不是 FLORES-200/WMT；领域/长度分层只是抽样层面做了 |
| 12 方向语义过滤 | **未跑全** | `--sim-pairs` 默认已改为全部方向，但本机没有下载 LaBSE，等于"代码就位、未实跑" |
| 规模 | **仍是 29M** | Chinchilla 参考 5.85 亿 token，当前计划 1.5 亿（约 4 倍亏欠），这是精度天花板的硬约束 |
| 指标 | 只有 chrF | 没有 BLEU / COMET；chrF 对语序不敏感，指标本身的判别力有限 |

---

# 八、开训前置体检（避免"白跑 34 小时"）

上一版我把"数据必须重建"写成了一句**提醒**，而不是一道**闸门**。这是设计失误：
凡是能自动判定的事，就不该指望人记得。现在它是一段代码。

## `src/preflight.py`：八项检查，任一项不过就 `SystemExit`

| # | 检查 | 拦的是什么 |
|---|---|---|
| 1 | 文件齐全 | 半截数据（缺 npy / meta / merges） |
| 2 | `tokenizer.json` 的切分版本 == 代码里的 `TOKENIZER_VERSION` | 用 v3.0 的 8 字窗口词表配 v3.2 的代码 |
| 3 | `meta.json` 记录的 merges sha256 == 实际 `merges.txt` 的 sha256 | 词表文件被替换、meta 没更新 |
| 4 | `meta.vocab_size` == 词表实际 vocab | 词表被重建但 pack 没重跑 |
| 5 | 12 个方向齐全，每方向 ≥ 200 条 | 语料只下到一半就开训 |
| 6 | **实测压缩率**：中文 < 0.95、拉丁/西里尔 < 0.60 tokens/字符 | **用旧分词器生成的数据（逐字切 = 1.05）** |
| 7 | 有 ≥30 子词的样本 | 语料全是短句，长句缺陷永远测不到 |
| 8 | train/valid 抽样无重复句 | 验证集泄漏 |

第 6 条是核心：它**不采信任何声明**，直接把数据里的 token 解回文本、量 tokens/字符。
就算有人把版本号改成 `v3.2-punct`，只要数据是逐字切出来的，压缩率骗不过去。

## 验证（`tests/test_preflight.py`，4/4 通过）

| 用例 | 期望 | 结果 |
|---|---|---|
| 正常数据（真实语料 + 6k 词表，12 方向） | 通过 | 通过 |
| meta 声称切分版本是 v3.0 | 拦 | 拦 |
| `merges.txt` 被追加一行（sha 不符） | 拦 | 拦 |
| **逐字切分词器生成的数据**（版本号写对） | 拦 | 拦，原因：中文压缩率 1.05 |

## 顺带修掉的两个真问题

- **`train/valid` 重叠**：切分按位置切，同一句在语料里出现两次就可能一 train 一 valid。
  真实 6 万句实测 **3/2000 重叠**，现在用整句集合硬隔离（本次 toy 数据剔掉 6 条）。
- **BPE 语料跨方向重复加权**：中文枢轴句会同时出现在 6 个方向里，直接拼进 BPE 语料
  等于给中文 6 倍权重。改成按语种 set 去重后再写。

## 用法

```bash
bash run_v3.sh preflight   # 几秒，只体检
bash run_v3.sh smoke       # 35 分钟，300 步 + 续训接续 + 小样本评测
bash run_v3.sh all         # prep → 体检 → Gate2 → 训练 → 评测
```
`all` / `train` 阶段会在 Gate2 **之前**先跑体检并 `exit 1`——因为 Gate2 只背 8 句话，
数据坏了它一样"通过"，拦不住。

---

# 九、把"提醒"改成"代码"：这一轮实际动掉的三件事

用户定的规则：**凡是提醒，必须自己转成修复或闸门；只有目标确实无法达成才允许阻塞性提醒。**
于是逐条清理我此前留在交付里的"未验证/建议/可能"。

## 9.1 装桶：从"未实测的取舍"变成有实测依据的算法

先测清楚矛盾有多硬（真实语料 2 万句，长度分布与线上一致）：

| 装桶方式 | 填充率（有效/实际） | 步内长度 std |
|---|---|---|
| 纯随机 | **0.464** | 16.2 |
| 按长度排序（v2 的做法） | 0.983 | **0.4** |
| 排序后窗口内打乱 w=1000 | 0.915 | 1.2 |

两列互斥。原因很硬：一个 334 条样本的 batch 里必然有长句，pad 到它就浪费一半。
**只要"一个优化步只做一次 collate"，这个矛盾无解。**

解法是把「步」和「批」解耦：**分层微批**——一个 step 由 16 个微批组成，每个微批来自
不同的长度分位段。实测（同一分布）：

| 方案 | 步内长度 std | 填充率 |
|---|---|---|
| random | 46.0 | 0.222 |
| bucket | 1.9 | 0.914 |
| **strata=16** | **46.7** | **0.990** |

长度混合与纯随机相当，padding 几乎归零。对真实数据意味着**同样的 token 预算，墙钟时间约砍一半**
（random 会把 34 小时变成 74 小时）。

实现：`src/data.py: token_steps()`（产出一个 step 的微批列表）、`src/train.py` 改成
梯度累加式内循环。踩到的坑：微批预算小于单条长句时，高长度档会被"永远放不进去"饿死，
step 内 std 直接从 46 掉到 2.7 —— 已修（`if micro and tot + c > budget: break`，至少放一条）。

## 9.2 独立测试集：真下载、真跑通，不再是"建议接入 FLORES"

FLORES 在 HF 上是 gated（403），OPUS 的 FLORES 直链也 404。改用 **Tatoeba**（CC-BY，
来源与领域都和训练语料无关，`cmn-eng_links` + 句表共约 25 MB）。

`scripts/fetch_heldout.py` 已实测跑通：zh-en 下载 → 配对 → 用**同一个分词器**编码 →
剔除与训练集重复的句子 → 写成自包含测试集（含 tokenizer 副本）。实跑输出：

```
[zh-en] 120 对    [done] test=240 句
python -m src.evaluate --ckpt runs/v3/best.pt --data data/heldout --split test --n 200 --beam 4
```

zh-de / zh-ru / zh-ko / zh-ja / zh-vi 走同一段表驱动代码（只需再多下 5 个语言的句表）。
**只把 zh-en 实跑过**，其余是同一路径未执行——这条写在阻塞清单里，不假装已完成。

## 9.3 指标：chrF 之外加 chrF++

chrF 词序全乱也能给 60 分。评测现在同时输出 **chrF2 与 chrF++（含词 n-gram）**，
装了 sacrebleu 才额外给 BLEU。两者差额就是"词对了但语序崩"的直接读数。

---

## 十、语料审查与清洗（本轮）

用户问"审查语料有没有问题"。查了**最终进训练的那份**（`data/smoke12` 解码后文本）
和**原始语料**（`data/ship/zh-de.tsv` 513,279 行、`zh-ru.tsv` 515,055 行），
结论是有问题，已修。

### 10.1 查出来的问题（都是真实语料，不是构造的）

| # | 问题 | 实测规模 | 后果 |
|---|------|---------|------|
| 1 | HTML 实体未反转义 | zh-ru **37,174 行（7.2%）** 含 `&quot;`；zh-de 少量 | BPE 会把 `&quot;` 学成一个 token，模型在俄语译文里输出 `&quot;` |
| 2 | 双重转义 | zh-de 3 行 `&amp;quot;` | 只 unescape 一次仍留 `&quot;` |
| 3 | PDF 目录页被当成句对 | zh-ru **6,937 行** | "译文"其实是英语标题 + 页码，等于用错语种训练 |
| 4 | 零宽空格 | 训练集 4 条 | 切断 BPE 相邻对，制造无意义单字 token |
| 5 | 全角连字符 | 训练集 134 条 `－` | 中文侧 OOV（`MAGION－1` vs `MAGION-1`） |
| 6 | 训练集/验证集里已有脏数据 | train 326 条 `&quot;`、valid 34 条 | 评测尺子被污染，分数不可比 |

### 10.2 修法

* 新增 `src/clean.py`：`normalize()`（实体反转义 ×3 层 → 去标签 → 去 URL →
  去控制/零宽字符 → 全角连字符统一 → 空白压缩）+ `is_toc()`（目录页判定）+
  `clean_pair()`。**幂等**是硬要求，有单测。
* `scripts/prep.py`：三个入库点统一先 `clean_pair()` 再过八道闸门，并打印
  每方向"清洗丢弃 N 条"。
* `src/preflight.py` 新增第 9 项闸门：**独立复查 train 与 valid 解码后的文本**，
  出现 HTML 实体 / 零宽字符 / 全角连字符即拒绝开训。不信 prep 的声明。
* `tests/test_clean.py`：8 个用例（全部来自真实脏样本），8/8 PASS。
* `tests/test_preflight.py`：新增第 5 用例（valid 里注入 `&quot;` 必须被拦），5/5 PASS。

### 10.3 清洗效果（全量，两条真实语料）

| 文件 | 总行 | 保留 | 丢弃 | 改写 | 残留（实体/零宽/全角连字符） |
|------|------|------|------|------|------------------------------|
| zh-de | 513,279 | 512,184 | 1,095（0.21%） | 1,795（0.35%） | 0 / 0 / 0 |
| zh-ru | 515,055 | 508,118 | 6,937（1.35%） | 39,516（7.67%） | 0 / 0 / 0 |

重建 12 方向冒烟数据后：`train=12,938 / valid=1,440`，逐句解码复查**零残留**，
`--dry-run` 体检通过，30 步训练 + 续训接续正常。

### 10.4 顺带查清的语料事实

* 12 方向抽样逐条核对语种，**全部正确**（zh→ko 是韩语、zh→ja 是日语、zh→vi 是越南语），
  双向配对正确，无空句、无完全重复、train∩valid = 0。
* 长度比中位数 zh→de 3.18、zh→ru 3.96、zh→vi 3.26，符合 CJK↔拉丁/西里尔的字符数经验。
* **zh-de 与 zh-ru 是两批独立语料**（前 3,000 条中文句交集为 0），不能按中文句合并成
  "一源多译"的枢轴数据；这与 NLLB/OPUS 的现实一致，各方向独立训练即可。

---

## 十一、纯净 V3 交付包（本轮）

用户要求"不要把 V2 的内容，要纯净的 V3"。原审计包带 `baseline-v2/` 与 1983 行 diff，
混了 v2 源码、ESP32 固件、TFLite 导出、GPU 平台脚本。现在单独产出：

```
dist/LNMT-30-7A-v3-pure.tar.gz   100 KB / 33 个文件
  src/          12 个模块（不含 export_onnx 等部署代码）
  scripts/      prep.py（原 prep_v2.py 改名）、hf_source、fetch_heldout、
                calibrate_sim、harvest_opus、overfit_test、progress、make_pure_v3
  tests/        verify_v3 / test_preflight / test_clean
  configs/      cpu_8core.yaml（唯一在用）
  docs/         CHANGES_V3 / DESIGN_V3 / LESSONS / QUALITY_GATES / WORKING_AGREEMENT
  data/ship/    仅 README 说明（语料 240 MB 不随包分发）
  README_V3.md  run_v3.sh  requirements.txt
```

生成命令 `bash scripts/make_pure_v3.sh`，脚本自带自检：代码/脚本/测试/配置里
出现 `baseline-v2` / `firmware/` / `tflite` 直接失败（`docs/` 例外，审计记录需要）。

同时清掉的 v2 残留：

| 位置 | 处理 |
|---|---|
| `scripts/prep_v2.py` | 改名 `prep.py`，全部引用同步（run_v3.sh / preflight / calibrate_sim / harvest_opus / hf_source / docs） |
| `run_v3.sh` 的 `inspect_v2.py` 自检 | 删除，统一走 `src/preflight.py`（避免两套判据给出不同结论） |
| `src/train.py` docstring | "ESP32 translation model" → 12 方向多语 NMT |
| `src/model.py` / `src/tokenizer.py` | 去掉 firmware / MCU 表述 |

### 11.1 打包过程里抓到的真 bug（会导致所有输出变空串）

纯净包不含语料，`verify_v3.py` 在无语料时崩在第 4 组（用了空列表）。修好降级路径后，
第 13 组 Gate2 从 PASS 变 **FAIL：逐字命中 5/8**，而 teacher forcing 是 16/16 全对、
loss 0.0006。逐步打印才定位到：

```python
ys.view(bsz, beam, -1)[dead, -1] = eos_id      # 错：把整行写成 eos
ys.view(bsz, beam, -1)[dead, :, -1] = eos_id   # 对：只改最后一列
```

布尔索引与负索引同时出现时，PyTorch 会把它解释成"同时索引第 0、1 维"，
结果形状 `(n_dead, T)`，赋值把整句清空。上一轮加的"重复塌缩早停"因此把
本该正常的句子全部输出成空串。

影响面：**所有 beam=1/4 的解码**（评测、样例、Gate2）。修复后 13 组自检全 PASS、
Gate2 恢复 8/8，纯净包内三套测试也各自通过（`test_preflight` 因缺语料明确 SKIP，
不假装通过）。

### 11.2 顺手加的兼容与降级

* `beam_search` 探测模型是否有 `prepare_cross`/`decode_step`，没有则自动回退无缓存实现
  —— 新增 KV cache 不破坏测试桩等既有调用方。
* `verify_v3.py` 无语料时：压缩率与 CJK merge 统计 SKIP（这两项必须真实分布），
  其余用内置 8 对中德句继续跑，保证纯净包也能自检整条管线。
* `test_preflight.py` 缺 `data/ship/zh-de.tsv` 时打印明确 SKIP 说明，不伪装成 PASS。

---

## 十二、设计级审计：把「看起来对」换成「可判定」（本轮）

用户要求"一份设计上、代码逻辑上没有错误、能直接上线训练的包"。逐行复核全部核心模块后，
发现 6 处真实缺陷。它们都不会报错、不会让 loss 异常，属于"跑得通但是错的"，因此
本轮同时补了一套可执行的**不变量审计** `tests/audit_v3.py`（23 条断言，无需语料），
把每条修复钉死在回归里。

### 12.1 已修缺陷

| # | 位置 | 缺陷 | 后果 | 判定方式 |
|---|---|---|---|---|
| 1 | `search.py` | `no_repeat_ngram=3` 默认开启 | tri-gram 禁令删掉正常译文里的重复虚词，评分衡量的是"护栏改写后的输出" | D 组：评测路径禁止出现该参数 |
| 2 | `search.py` | 重复塌缩早停默认生效 | 合法重复（"非常感谢非常感谢"）被截断 | 改为 `repetition_guard=False`，仅 debug 打开 |
| 3 | `search.py` | 长度惩罚 α=1.0 | α 越大越偏好长句，未收敛模型被一路拉到 max_len，句长虚高 | D 组：方向与单调性断言；默认降到 0.6 |
| 4 | `train.py` | `save("last", chrf)` | last.pt 的 `best_chrf` 被覆盖成当前 micro，续训后 best.pt 永远不再更新（静默退化） | E 组：源码断言 + ckpt 字段 |
| 5 | `metrics.py` | 单句 chrF++ 未跳过"参考侧不存在的阶" | 中文无空格 → word bigram 恒空 → 中文句子自比只有 87.5 分，所有中文分被系统性压低 | F 组：自比必须 = 100 |
| 6 | `model.py` | causal mask 用 `arange(t)` | 只有 t == s 时正确；prefix 解码会静默看穿未来 | C 组：因果性断言（改位置 j 不影响 <j） |

同时修掉 4 处"能跑但危险"的隐患：`model.py` 的 `apply(normal_)` 覆盖了
`padding_idx=0` 的零初始化；`data.py` 缺少超短样本断言（tgt 长度 <2 会在 collate 里
静默生成 0 宽张量）；`tokenizer.load` 不校验 merge 是否引用未来 id（词表与模型不配套时
会拼出错误字节串，译文看似正常但字是错的）；`train.py` 的 warmup 未考虑 `--max-steps`。

### 12.2 指标口径重定标

`chrF2` 与 sacrebleu **逐位一致**（两种空白口径实测 diff = 0.00e+00），因此默认指标
改为 `word_order=0`，任何外部团队都能复现。`chrF++`（word_order=2）保留为附加口径，
与 sacrebleu 存在 ≤0.05 的口径差（word n-gram 的 clip 方式不同），不作为交付基准分。

`strip_ws` 双口径：默认 `True` 对齐 sacrebleu 可跨系统比较；`False` 为内部严格口径
（保留空白，"词边界全错"不再隐身）。`best.pt` 按严格口径挑，两个数都进日志。

### 12.3 审计覆盖的失效模式

```
A 分词器   多语种/emoji/CJK扩展往返无损、id 布局契约、merge 自底向上可构造
B 数据     tgt_in/tgt_out 逐元素移位、padding 与 mask、批内顺序无关、截断保 EOS
C 前向     完美 logits loss≈0（移位判定）、因果性、padding 不泄漏、位置编码与总长无关、梯度全覆盖
D 解码     cached==naive、beam1==greedy、不产生空串、beam 重排不串句、长度惩罚方向
E 状态     ckpt 往返 bit-exact、best_chrf 不被覆盖、评测不带护栏
F 指标     自比=100、无交集=0、与 sacrebleu 逐位一致
```

其中 C 组第一条是最有价值的设计：构造"logits 恰好等于 tgt_out 的 one-hot"，
loss 必须 ≈0；再把目标整体右移一位，loss 必须显著变大。这一条把"目标序列是否错位"
从"训练看起来在收敛"升级成**可判定命题**，任何移位错误都会立刻红。

运行：`python tests/audit_v3.py`（约 2 分钟，不需要语料）。

---

## 十三、语料质量实测与繁简统一（本轮）

用户问"语料挑得怎么样"。不猜，直接对 `data/ship` 两批语料做统计 + 抽样，结论如下。

### 13.1 结构质量：好

| 指标 | zh-de（513,279 行） | zh-ru（515,055 行） |
|---|---|---|
| 源侧中文字符占比 <30% | 0（0.00%） | 0（0.00%） |
| 目标语语言正确 | 德语变音 68.7% | 西里尔 >50% 占 99.2% |
| 完全重复对 | 0 | 0 |
| 空或 <2 字符 | 0 | 0 |
| 长度比异常（>6 倍） | 0 | 0 |
| 两批是否同源 | — | 2 万样本交集 23（≈0.1%） |

语言纯度、去重、长度过滤都做到了，这部分可以放心。

### 13.2 繁简混杂：真问题，已修

实测 `zh-de` 有 **13.69%（8,215/60,000 抽样）** 的中文句混着繁体，`zh-ru` 是 0%
（联合国文件全部简体）。不统一的三个连锁后果：词表被劈开（「這」和「这」是两个 token）、
模型输出繁简随机而参考是简体（chrF 按字符对齐直接扣分）、同一句两种写法在 MinHash 里
不算重复。

处理：`src/clean.py` 新增 `to_simplified()`，在 `clean_pair` 末尾对中文侧做 OpenCC t2s。
修复后抽样 **13.69% → 0.00%**，改写 8,826 行/6 万。

过程中修掉两个自己的错：
1. 先用"高频繁体字集"做预筛，实测在 zh-ru 上漏掉 99%（那些句子本就没有高频繁体字），
   改为无条件转换（opencc 在纯简体文本上几乎只是正则匹配，2.4 万句对/秒，代价可忽略）。
2. 中文判定阈值写成"中文字符占比 >50%"，把 `所有使用者應該使用 ACS 2.0。`（中文占 44%）
   判成非中文而漏转。改为「中文字数 >= 4」或「占比 > 0.2」。

### 13.3 领域与规模：明确不足

* **领域撕裂**：`zh-de` 是 OpenSubtitles 字幕（口语、碎片、机翻腔），`zh-ru` 是联合国
  文件（正式公文、19.36% 带条款编号）。两条方向风格处在两个极端，多语模型共享参数，
  混训会让模型在两边摇摆，"通用翻译"这个目标本身就无法达成——因为现有两个方向都不通用。
* **句子偏短**：源句中位 26 字，.en 字幕单句缺少上下文，指代（"他""那个"）无法消解。
* **覆盖面**：12 个方向里只有 zh-de / zh-ru（含反向共 4 个）有干净语料，
  zh-en / zh-ko / zh-vi / zh-ja 尚未落盘。这一条决定了"喂饱数据"目前还没成立。
* **噪声**：`zh-ru` 有 31,066 行带 HTML 实体、27 行带 URL，会在 prep 阶段被清洗/丢弃。

**结论**：结构质量可以上线；语言规范问题本轮已根治；决定最终精度的其实是 13.3 —— 领域
和规模，这两项不是改代码能解决的，必须换数据源。

---

## 十四、技术决策落地：按语料来源分级，而不是按方向（本轮）

产品侧确认「技术负责人可以直接改」，本轮把三处会直接毁掉数据质量的判据改掉了。

### 14.1 头号问题：UNPC 会 OOM

`prepare_data._try_pair()` 原来把整个条目 `z.read()` 进内存再 `splitlines()`。
UNPC 中英解压后是 **英文 2.75 GB + 中文 2.14 GB**，在本机 3 GB 内存上必然被杀，
在 32 GB 训练机上也白白吃掉 5 GB。

改为 `zipfile.open()` 流式逐行读 + `cap` 限制行数：内存占用与语料总量无关。
`fetch_pair(..., cap=...)` 由 `collect()` 传入 `want * over * 8`。

验证：用 5,000 行的 mini zip 测 `cap=1200` 得 1200 行、`cap=None` 得 5000 行，
且中文在前英文在后、逐行对齐正确。

### 14.2 下载校验：残缺文件被当成"已下载"

原来的 `download()` 用 `urllib.request.urlretrieve`，判据是"文件 >1024 字节即完成"。
本机走 HTTP 代理时 urllib 会 502，留下一个 2.7 MB 的残缺 zip，而校验认为"够大了"
直接跳过 → `zipfile` 打不开 → 静默返回空语料，表现为"这个语料库是空的"。
（本轮实测就踩到了，1.53 GB 的包只下到 2.7 MB。）

改为：curl 下到 `.part` → 按 `Content-Length` 校验 → 原子改名；不符则删除重试。

### 14.3 sim 过滤：从"按方向"改为"按来源"

原来的逻辑是"`--sim-pairs` 为空 = 所有方向都过滤"，等于对 UNPC 也做 LaBSE 过滤。
这是错的：UNPC 是联合国人工六语平行文本，术语密集会让字符 n-gram 与 LaBSE 相似度
天然偏低，过滤只会误杀（实测 UNPC 抽样里被判"长度比异常"的 30% 全部是正确翻译）。

现在按语料库信誉分级：

```python
MANUAL_ALIGNED = {UNPC, MultiUN, News-Commentary, TED2020, Tatoeba,
                  EMEA, QED, GlobalVoices, XLEnt, ALT, RuZhCorp, WCC-JCN}
MINED          = {WikiMatrix, OpenSubtitles, ParaCrawl, CCMatrix, CCAligned}
```

`--sim-mode auto`（默认）：只对 `sources ∩ MINED` 非空的批次过滤；
`always` / `never` 可强制。`collect()` 现在返回 `(pairs, sources)`，把"这批数据
到底来自哪几个库"带到决策点 —— 这个信息之前被丢掉了，所以只能按方向瞎猜。

### 14.4 人工语料优先于国内镜像

`hf_source` 对 zh-en 的源是 opus-100（约 100 万对，OPUS 各子库混合采样，含大量字幕）。
而 UNPC 单独就有约 1,600 万人工句对。原逻辑先走镜像，等于为了省 40 秒下载，
主动扔掉 94% 的高质量数据。现在 `collect()` 先试 `MANUAL_ALIGNED` 语料，够了就不走镜像。

### 14.5 顺手清理：删掉第二条数据管线

`prepare_data.py` 自带一个 `main()`，用 `ratio > 3.0` 的旧清洗口径，产出与
`prep.py` 不同的一套数据。两条管线并存 = 两套判据 = 必然有人跑错。
现在该文件只保留 `fetch_pair` / `download`，误跑会明确提示改用 `prep.py`。

## 十五、第二轮对抗性审查（进入训练前的最后一道）

不依赖既有测试，按"如何把训练静默搞坏"逐模块翻代码，每条怀疑写探针证伪。
**核心链路验证结果（全部 PASS）**：

| 探针 | 结果 |
|---|---|
| KV cache 路径 vs 全量 decode，逐位 logits | max\|Δ\| = 2.68e-07 |
| prefix 解码（t<s）是否看穿未来 | Δ = 0.000e+00 |
| beam=cache vs beam=naive 输出 | 完全相同 |
| 单 batch 220 步过拟合 | loss 0.00593（梯度/标签管线完整） |
| chrF2 vs sacrebleu（strip_ws 两档） | 差 0.0e+00，逐位一致 |
| collate 目标移位 | tgt_in=[lang,t0,t1] / tgt_out=[t0,t1,eos] 正确 |
| chrF 自比（中/英/单字） | 全部 100.00 |

**修掉的 7 个真缺陷**（详见 LESSONS P37–P43）：

1. `search.py` 生成长度未夹到 `pos_emb` 容量 → 传超容量必崩；加 `_clamp_max_new()`
2. `search.py` 未屏蔽 `<bos>` → 可生成 bos 吃掉解码步
3. `train.py` 训练期 eval 未给生成长度封顶 → 每次 eval 256 步、输出 256 个逗号
4. `data.py` `token_steps` 物化全部 round → 1,600 万样本约 1.2 GB，改流式缓冲
5. `preflight.py` 抽样取"前 N 条" → 泄漏检测只覆盖 2/12 方向
6. `preflight.py` 残留检测只覆盖 1 个方向
7. `metrics.py` chrF++ 口径自相矛盾 → 定稿为 chrF2(ws=T) 交付、chrF++(ws=F) 内部

**附带**：`model.py` 加 `_check_len()`，把"跑到一半 IndexError"变成开训第一秒的明确报错；
`train.py` 的 `[plan]` 在被 `--max-steps` 截断时不再写出自相矛盾的"276 步 × 2 = 12 步"；
删除 `preflight.py` 里一行死代码。

**回归**：audit 23/23、test_clean 11/11、verify_v3 全 PASS；
冒烟 10 步（含 2 次 eval + 存档）跑通，`[plan] 276 步/epoch × 2 = 552（被 --max-steps 截到 10）`。

---

## 十六、硬件自适应（src/autoenv.py）

**问题**：代码能用 GPU，但要手工改；`evaluate.py` / `infer.py` 的 `--device` 写死
`"cpu"`，在有卡的机器上训练用卡、评测退回 CPU；配置里没有 AMP；batch 固定 16384
对显卡是杯水车薪。换台机器就要重新调参数，调错还看不出来。

**做法**：启动时一次探测，算出一个 `Policy`，打印一行，落盘 `runs/*/policy.json`。

| 维度 | 无卡 | 有卡 |
|---|---|---|
| device | cpu | cuda |
| amp | off（CPU bf16 多数机器反而更慢） | bf16（不支持则 fp16 + GradScaler） |
| batch_tokens | 配置值不变（实测最优） | 按显存放大，上限 6.25× / 131072 |
| lr | ×1.0 | ×sqrt(batch 倍率)，上限 2.5 |
| strata | 配置值（16） | ≤8（减少 kernel 启动开销） |
| threads | 吃满全部核 | 核数 − 2（给数据侧留） |
| prefetch | ≤4 核关闭，否则核数/4 | 核数/2，上限 8 |

三条硬约束：

1. **batch 与 lr 绑定**：只放大 batch 不调 lr 会悄悄改变训练动态，两者永远同进同退。
2. **续训沿用 checkpoint**：sidecar `last.json` 存 `batch_tokens / lr_scale`，
   `--resume` 时毫秒级读取并覆盖本次自动值——换机器不换优化轨迹。
3. **有上界**：6.25× / 2.5×。再高的收益递减，小模型大 lr 容易发散。

**配套**：`save_every` 加 5 分钟时间门（GPU 上 150 步只要 30 秒，会狂刷磁盘）；
训练期评测 batch 在 GPU 上 16→32；`evaluate.py` 的 `--batch 0` 自动（CPU 32 / GPU 128）。

**实测**（本机 2 核 CPU 真跑）：`[auto] 无 CUDA → 吃满 2 个 CPU 核，batch 保持配置值`
→ 10 步 73 秒（含约 20 秒启动），与改动前一致；`policy.json` / `last.json` 正常生成；
`--resume` 从 step 3 接续到 5。

**验证**：`tests/test_autoenv.py` 用 monkeypatch 伪造 80G/24G/16G/8G bf16 与 4G fp16
五种卡，逐项核对 batch、lr 缩放、显存预算、留核、strata 收紧；CPU 分支在本机真跑。
