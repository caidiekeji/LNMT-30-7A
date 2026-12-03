# v3 设计：对标 mBART / NLLB 的系统性返工

> 起因：v2 训完 4438 步，MEAN chrF 12.66，样例出现「中文通顺但跑题」。
> 排查后发现不是「数据不够多」或「模型不够大」，而是**三个结构性错误**。
> 约束已变更：部署设备不再限定 ESP32-S3（可能 Y66 / 红米 K30 或更高），
> 因此所有为 MCU 做的妥协全部撤销。

---

## 一、对标总表

| 设计点 | mBART-50 | NLLB-200 | OPUS-MT | 我们（v2，错） | 我们（v3，已改） |
|---|---|---|---|---|---|
| 源端语言标识 | `<lang>` token 前置 | 由 encoder 自行判断 + 语言对 token | 单模型单方向 | 语言 embedding **相加**到输入 | **`<lang>` token 前置** |
| 目标端语言标识 | decoder 起始 token | `decoder_start_token_id` | 不需要 | **完全没有** | **`<tgt_lang>` 作为 decoder 起始 token** |
| 子词切分 | SentencePiece BPE | SentencePiece，按语种采样 | SentencePiece | byte-BPE，**CJK 逐字切**（merge 失效） | byte-BPE，**CJK 段按标点切**（v3.1 改；8 字硬窗口会切断词，见 §3.1） |
| BPE 语料配平 | 按语种 | 按语种温度采样（α=0.7） | — | 按**句子数**（CJK 字符少 3-4 倍） | 按**字符数**配平 |
| FFN | GELU | ReLU | ReLU/GELU | ReLU（为 int8 选的） | **GELU**（可选 SwiGLU） |
| 残差/归一化 | Pre-LN | Pre-LN | Pre-LN | Pre-LN ✅ | Pre-LN ✅ |
| 位置编码 | learned | sinusoidal | learned | learned ✅ | learned ✅ |
| 词嵌入共享 | 是 | 否（另配） | 视模型 | 是 ✅ | 是 ✅ |
| 解码 | beam 5 + 长度惩罚 | beam 4-5 | beam | **纯贪心** | **beam 4 + GNMT 长度惩罚 + no-repeat-3gram** |
| 标签平滑 | 0.1 | 0.1 | 0.1 | 0.1 ✅ | 0.1 ✅ |
| 学习率 | inverse-sqrt + warmup | inverse-sqrt | — | ✅ 但 warmup 与总步数不匹配 | warmup 按**实际总步数** 5% 计算（`warmup_ratio`），train.py 打印 [plan] |
| 训练量 | 数百 B token | 数十 B token | — | **0.07B（Chinchilla 的 12%）** | 分阶段补到 0.5B+ |

---

## 二、三个致命缺陷（已修）

### A1 · 目标端没有语言信号 —— 最严重

```python
# v2: src/model.py
def decode(self, memory, memory_mask, tgt_in):   # ← 没有语言参数
    x = self.tok_emb(tgt_in) + self.pos_emb(pos)
```

目标语言 embedding 只加在 **encoder 输入**上。同一条英文要输出中/德/俄/日/韩/越六种，
decoder 只能从被源句内容稀释过的 encoder 状态里"猜"该说哪国话。

**后果**：语种串位、跑题、`你，你的 你是一个` 这类崩坏。
**修法**：`decode` 起始 token 换成 `<tgt_lang>`，语言以 token 形式直达 decoder 第 0 步。

### A2 · 中文/日文假名/韩文永远学不到多字子词

`pretokenize` 把 CJK 逐字切开当独立 piece，而 BPE 只合并**同一 piece 内部**的相邻对。
单字 piece 没有内部对 → merge 那层是死代码。

实测：中文 **1.05 tokens/字符**（修复后 0.69），解码步数多 35%。
这是「X→zh 全线偏低」和「韩语双向最差（7.30/6.52）」的同一个根因。

**修法（v3.0）**：CJK 按 8 字窗口成段。
**再修（v3.1）**：8 字窗口本身是错的 —— 窗口边界落在词中间（实测「公|园」），
跨边界的 2-gram 在任何 piece 内部都不存在，`merge("公园")` 不管语料多少遍都学不到。
4 句长中文的 97 个相邻字对里 W=8 有 11/97（11.3%）永久不可学，W=16 为 4.1%，不切为 0。
改成**按标点切**（标点单独成 piece），超长无标点段落用 40 字兜底；「整句 freq=1 被
`max_words` 丢掉」的担心在真实语料上不成立（6 万对语料实测 unique pieces 27.6 万，
cap 80 万，一条都没被截掉）。

### A3 · BPE 语料按句子数配平

中/日/韩一句约 20 字，德/俄一句约 80 字符。按句子数等量采样，CJK 拿到的字符只有 1/4，
merge 名额被拉丁与西里尔字母占满。

**修法**：`--bpe-chars-per-lang 3_000_000`，每语种固定字符预算，CJK 自动多拿句子。

---

## 三、严重缺陷（已修）

| 编号 | 缺陷 | 修法 |
|---|---|---|
| B4 | 语料只用 8-10%（`harvest --cap 60万`，`--per-pair 58500`） | `--per-pair` 提到 8-20 万 |
| B5 | 训练量仅 Chinchilla 的 12% | 分阶段补到 0.5B+ token（见第五节） |
| B6 | ReLU FFN | 默认 GELU，可选 SwiGLU |
| B8 | 每方向仅 10 句评测 | `valid-per-dir 1500`，评测 n=200 |
| B9 | 纯贪心解码 | `src/search.py` beam=4 + 长度惩罚 |
| B10 | 无重复惩罚 | `no_repeat_ngram=3` |
| — | decoder 训练时缺 tgt padding mask | `Batch.tgt_mask` 传入 self-attention |
| — | `pos_emb` 只有 `max_len` 槽位，放不下语言 token | 放宽到 `max_len+2` |

---

## 四、新词表布局

```
0..3      <pad> <bos> <eos> <unk>
4..10     语言 token：en zh ru ko vi ja de
11..266   256 个原始 byte
267..     BPE merges（有序）
```

`vocab_size = 267 + n_merges`。语言 token 不参与 decode 输出（`decode` 跳过 `< BYTE_OFFSET`）。

---

## 五、训练预算（CPU 事实）

实测：29.25M 参数 / batch 16384 → **6.23 秒/步**；`tok/s` 稳定 2500。
步时与 token 数近似线性，batch 32768 约 **12 秒/步**。

分词器修好后约 **40 token/句对**（原 51.7）。

| 阶段 | 数据 | 每 epoch | epoch | 总 token | 耗时 | 会话数 |
|---|---|---|---|---|---|---|
| **P0 验证修复** | 12×8 万 = 96 万对 | 3.84e7 | 4 | 1.5e8 | ~15 h | 2 |
| **P1 接近喂饱** | 12×8 万 = 96 万对 | 3.84e7 | 15 | 5.8e8 | ~59 h | 8 |
| P2 上限试探 | 12×20 万 = 240 万对 | 9.6e7 | 6 | 5.8e8 | ~59 h | 8 |

Chinchilla 参考点：29.25M × 20 = **5.85 亿 token**。也就是说，
**CPU 上真正「喂饱」需要约 60 小时 / 8 次会话**，这是物理上限，不是配置问题。
P1 与 P2 总 token 相同，差别只在「同一批数据读 15 遍」还是「15 批数据各读 6 遍」——
后者更好，但语料要能凑到 240 万对。

---

## 六、验证闸门（每一版都要过）

| 闸门 | 判据 | 状态 |
|---|---|---|
| G1 分词效率 | 中文 ≤0.72、英文 ≤0.30、韩文 ≤0.75 tokens/字符 | 待 data/v3 产出后测 |
| G2 过拟合 | 8 条样本 250 步内逐字复现 | ✅ 已通过（16/16，loss 0.0054） |
| G3 语言不串位 | 同一源句喂 6 个目标语言，输出语言正确 | ✅ 已通过（中/俄/韩各自正确） |
| G4 收敛 | valid chrF 单调上升，无 NaN | 待训练 |
| G5 线下评测 | n=200/方向，beam=4，MEAN ≥ 20（P0）、≥ 28（P1） | 待训练 |
| G6 可用性 | 样例无重复循环、无空输出、无源文残留 | 待训练 |

---

## 七、怎么跑

```bash
cd /mnt/workspace/nmt && git pull   # 或重新上传 src/ scripts/ configs/ run_v3.sh

# 第一次：只做语料，先看数据自检，别急着开训
bash run_v3.sh prep

# 通过自检后，全流程（含 Gate2 过拟合闸门）
AUTO_STOP=1 bash run_v3.sh all

# 之后的会话（断点续训，自动接 last.pt）
AUTO_STOP=1 bash run_v3.sh train

# 单独评测
bash run_v3.sh eval
```

评估一个已有 checkpoint 的束搜索收益：

```bash
python -m src.evaluate --ckpt runs/v3/last.pt --data data/v3 --n 200 --beam 1
python -m src.evaluate --ckpt runs/v3/last.pt --data data/v3 --n 200 --beam 4
```

---

## 八、明确未做的事

- `src/export_onnx.py`、`scripts/export_tflite.py`、`firmware/`：全部停留在 v2 接口
  （旧的 embedding 相加 + greedy 图）。既然设备约束已解除，这些**暂不维护**，
  等模型定型后再按目标平台重做，不要拿它们验证新权重。
- 蒸馏 / 回译扩数据：P0 拿到分数后再定，避免在管线还有 bug 时放大数据。
- RoPE / ALiBi：当前语料 95 分位长度 50 子词，长文档不是瓶颈，暂不上。
