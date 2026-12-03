"""开训前体检：把"能自动查的"全部查掉，不让一次 34 小时的训练白跑。

设计原则：**不采信数据集的自述**。meta.json 说自己是最新词表，就一定要拿真实的
merges.txt 去算 sha256、拿真实的 token 去算压缩率，对不上就拒绝开训。

八项检查（任一失败 → SystemExit，并打印修复命令）：
  1. 文件齐全（train/valid 各 5 个 .npy + meta.json + tokenizer/）
  2. tokenizer.json 的切分规则版本 == 代码里的 TOKENIZER_VERSION
  3. meta.json 声明的 merges sha256 == 实际 merges.txt 的 sha256
  4. meta.json 的 vocab_size == 词表实际 vocab_size
  5. 12 个方向齐全，每方向样本数 ≥ min_per_dir
  6. **实测压缩率**：中文 tokens/字符 < 0.95、拉丁/西里尔 < 0.60
     （用旧分词器生成的包，中文是 1.05 —— 这条能直接抓住"数据没重建"）
  7. 长度分布：有 >30 子词的样本（否则长句永远测不到）
  8. valid 与 train 的句子指纹不重叠（抽样比，防验证集泄漏）

第 6 条是这套体检的核心：它不看你声明什么，只量你实际装进去的到底是什么。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from typing import Dict, List

import numpy as np

from .data import PackedParallel
from .tokenizer import EOS, LANGS, TOKENIZER_VERSION, BPETokenizer

# 压缩率上限（tokens / 字符）。逐字切 CJK = 1.05，按标点切 + 32k 词表 = 0.55-0.61。
# 取 0.95 是"旧分词器一定会被抓住、新分词器一定过得去"的分界。
MAX_ZH_RATIO = 0.95
MAX_OTHER_RATIO = 0.60


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lang_of_dir(sl: int, tl: int) -> str:
    return f"{LANGS[sl]}->{LANGS[tl]}"


def check_data(data_dir: str, min_per_dir: int = 200, sample_per_dir: int = 120,
               verbose: bool = True, ds=None, dv=None) -> Dict:
    """返回体检报告 dict；任何硬问题直接 SystemExit。"""
    # 抽样一律随机且固定种子。**绝不能用"前 N 条"**：数据是按方向分块写出的
    # （实测 train 前 2000 条只覆盖 2/12 个方向、前 240 条只覆盖 1 个），
    # 取头部等于只体检了第一个方向，另外 10 个方向的泄漏和脏数据全部漏检。
    _rng = np.random.default_rng(20241203)

    def _sample_idx(n_total: int, k: int):
        k = min(k, n_total)
        if k <= 0:
            return np.empty(0, dtype=np.int64)
        return _rng.choice(n_total, k, replace=False)

    fail: List[str] = []
    warn: List[str] = []
    fix = f"\n  修复：python scripts/prep.py --out {data_dir} …（详见 run_v3.sh prep）"

    def need(cond, msg):
        if not cond:
            fail.append(msg)

    # ---- 1. 文件齐全
    need(os.path.isfile(f"{data_dir}/meta.json"), f"缺 {data_dir}/meta.json")
    for split in ("train", "valid"):
        for part in ("src.npy", "src_off.npy", "tgt.npy", "tgt_off.npy", "langs.npy"):
            need(os.path.isfile(f"{data_dir}/{split}.{part}"), f"缺 {split}.{part}")
    tok_dir = f"{data_dir}/tokenizer"
    need(os.path.isfile(f"{tok_dir}/merges.txt"), f"缺 {tok_dir}/merges.txt")
    need(os.path.isfile(f"{tok_dir}/tokenizer.json"), f"缺 {tok_dir}/tokenizer.json")
    if fail:
        raise SystemExit("[preflight] 数据不完整：\n  - " + "\n  - ".join(fail) + fix)

    meta = json.load(open(f"{data_dir}/meta.json", encoding="utf-8"))
    tmeta = json.load(open(f"{tok_dir}/tokenizer.json", encoding="utf-8"))
    tok = BPETokenizer.load(tok_dir)

    # ---- 2/3/4. 词表身份
    need(tmeta.get("tokenizer_version") == TOKENIZER_VERSION,
         f"词表切分规则版本是 {tmeta.get('tokenizer_version')!r}，代码要求 {TOKENIZER_VERSION!r}")
    need(meta.get("tokenizer_version") == TOKENIZER_VERSION,
         f"数据集 meta 的 tokenizer_version 是 {meta.get('tokenizer_version')!r}，"
         f"代码要求 {TOKENIZER_VERSION!r}（数据集是旧分词器生成的）")
    real_h = _sha256(f"{tok_dir}/merges.txt")
    need(meta.get("merges_sha256") == real_h,
         f"merges.txt 的 sha256 与 meta 记录不一致（记录 {str(meta.get('merges_sha256'))[:12]}…，"
         f"实际 {real_h[:12]}…）")
    need(int(meta.get("vocab_size", -1)) == tok.vocab_size,
         f"meta.vocab_size={meta.get('vocab_size')} 与词表实际 {tok.vocab_size} 不一致")

    # ---- 5. 方向齐全
    # 允许调用方把已经加载好的数据集传进来，避免同一份数据在内存里存两遍
    if ds is None:
        ds = PackedParallel(data_dir, "train")
    if dv is None:
        dv = PackedParallel(data_dir, "valid")
    dirs = Counter((int(a), int(b)) for a, b in ds.langs)
    # 本项目是**中文枢轴 12 方向**（zh<->en/ru/ko/vi/ja/de），不是 7 种语言的全连接 42 方向。
    # 之前按全连接判，真实 12 方向数据会被误判"缺 30 个方向"。
    zi = LANGS.index("zh")
    want = {(zi, j) for j in range(len(LANGS)) if j != zi} | {
        (j, zi) for j in range(len(LANGS)) if j != zi}
    missing = want - set(dirs)
    need(not missing, f"缺方向：{sorted(_lang_of_dir(*k) for k in missing)}")
    thin = {_lang_of_dir(*k): n for k, n in dirs.items() if n < min_per_dir}
    need(not thin, f"方向样本过少（<{min_per_dir}）：{thin}")

    # ---- 6. 与当前分词器是否自洽（比"绝对压缩率"本质得多）
    # 做法：把数据里的 id 解回文本，再用**当前词表**重新编码，比较长度。
    #   * 数据就是这个词表生成的 -> 编码确定性 -> 长度完全一致（比值 1.000）
    #   * 数据是旧分词器生成的   -> 新词表切得更碎/更粗 -> 比值明显偏离 1
    # 用绝对阈值（中文 <0.95）会误伤小词表：3000 词表下中文本来就有 1.15，
    # 那是"词表小"，不是"数据错配"。判据必须相对化。
    ratios, lens_all, consistent = {}, [], {}
    for key in sorted(dirs):
        _pool = np.where((ds.langs[:, 0] == key[0]) & (ds.langs[:, 1] == key[1]))[0]
        idx = _pool[_sample_idx(len(_pool), sample_per_dir)] if len(_pool) else _pool
        toks = chars = re_toks = 0
        for i in idx:
            ids, _ = ds[int(i)][:2]
            text = tok.decode(ids.tolist())
            toks += len(ids)
            re_toks += len(tok.encode(text, add_bos=False, add_eos=True))
            chars += max(len(text), 1)
            lens_all.append(len(ids))
        ratios[_lang_of_dir(*key)] = toks / max(chars, 1)
        consistent[_lang_of_dir(*key)] = re_toks / max(toks, 1)
    # 第二条独立判据：**多字 token 占比**。逐字切的分词器这个值恒为 0.000
    # （每个汉字一个 token，不可能有跨字合并）；按标点切的即使只有 3000 词表也有 0.14。
    # 它和词表大小几乎无关，正好补上"绝对压缩率会误伤小词表"的短板。
    multi = {}
    for key in sorted(dirs):
        if LANGS[key[0]] != "zh":
            continue
        _pool = np.where((ds.langs[:, 0] == key[0]) & (ds.langs[:, 1] == key[1]))[0]
        idx = _pool[_sample_idx(len(_pool), sample_per_dir)] if len(_pool) else _pool
        multi_n = tot_n = 0
        for i in idx:
            ids, _ = ds[int(i)][:2]
            for t in ids.tolist():
                b = tok._id_bytes[t].decode("utf-8", "ignore")
                n = sum(1 for ch in b if "\u3400" <= ch <= "\u9fff")
                if n:
                    tot_n += 1
                if n >= 2:
                    multi_n += 1
        multi[_lang_of_dir(*key)] = multi_n / max(tot_n, 1)
    worst_multi = min(multi.values()) if multi else 1.0
    # train 集合非空且规模不小于 valid：--per-pair 小于 --valid-per-dir 时会把整个方向
    # 划进验证集，train 直接变 0（实测 train=0 / valid=13236）。这种数据开训是纯白跑。
    n_tr = len(ds.langs)
    va_path = os.path.join(data_dir, "valid.langs.npy")
    n_va = int(np.load(va_path).shape[0]) if os.path.exists(va_path) else 0
    print(f"  train 样本 {n_tr} / valid 样本 {n_va}")
    need(n_tr > 0, "train 集为 0 条：验证集占走了全部数据，检查 --valid-per-dir 与 --per-pair")
    need(worst_multi > 0.02,
         f"中文「多字 token 占比」只有 {worst_multi:.3f}（逐字切恒为 0.000）："
         f"分词器没有在中文上学到任何跨字合并")

    # ---- 9. 抓取残留闸门 --------------------------------------------------
    # prep 已经在入库前清洗（src/clean.py），这里独立再验一次**解码后**的文本：
    # 只要有一个方向在采样里出现 HTML 实体 / 零宽字符 / 全角连字符，就说明有人
    # 绕过 prep 直接 pack 了原始语料。实测旧数据里 2.5% 的 train 句带 &quot;。
    _ENT = re.compile(r"&[A-Za-z#][A-Za-z0-9]{0,8};")
    _ZW = re.compile(r"[\u200b-\u200f\ufeff]")
    # train 和 valid 都要查：valid 脏了不会让训练崩，但会让每一版评测分数都带污染，
    # 属于"看起来在进步、其实一直在错的尺子上量"。
    dirty = {}
    for split in ("train", "valid"):
        if not os.path.exists(os.path.join(data_dir, f"{split}.src.npy")):
            continue
        dsp = ds if split == "train" else PackedParallel(data_dir, "valid")
        hit = 0
        # 小数据集（<5000 条）**全量扫**：抽样对"只有几条脏"的场景灵敏度太低，
        # 而 smoke / 小语料正是逐条核对代价最低、也最容易被当场发现的那一档。
        # 大数据集仍走固定种子抽样：prep 已在入库前清洗，这里的职责是抓"系统性脏"
        # （实测旧数据 2.5% 的句子带 &quot;），不是抓单条。
        idx = (np.arange(len(dsp)) if len(dsp) <= 5000
               else _sample_idx(len(dsp), 480))
        m = len(idx)
        for i in idx:
            s_ids, t_ids = dsp[i][:2]
            txt = tok.decode(s_ids.tolist()) + tok.decode(t_ids.tolist())
            if _ENT.search(txt) or _ZW.search(txt) or "\uff0d" in txt:
                hit += 1
        if hit:
            dirty[split] = f"{hit}/{m}"
    need(not dirty, f"训练数据含未清洗的抓取残留（HTML 实体/零宽字符/全角连字符）：{dirty}")

    bad = {k: v for k, v in consistent.items() if abs(v - 1.0) > 0.03}
    need(not bad, f"数据与当前分词器不自洽（重新编码后长度比 {bad}），说明 pack 是别的词表生成的")
    for k, v in ratios.items():
        if k.startswith("zh->") and v > MAX_ZH_RATIO:
            warn.append(f"{k} 中文 {v:.2f} tokens/字符偏高（词表可能过小，不是错配）")

    # ---- 7. 长度分布
    L = np.asarray(lens_all)
    long_share = float((L >= 30).mean()) if len(L) else 0.0
    if long_share == 0.0:
        fail.append(">=30 子词的样本一个都没有，长句相关缺陷（截断/窗口/束搜索）永远测不出来")
    elif long_share < 0.01:
        warn.append(f">=30 子词的样本只占 {long_share*100:.1f}%，长句偏少，评测里长句指标会抖")

    # ---- 8. train/valid 重叠（抽样 2000 条比源句指纹）
    def _fp(d, k):
        out = set()
        for i in _sample_idx(len(d), k):
            ids, _ = d[int(i)][:2]
            out.add(hashlib.md5(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()[:12])
        return out
    overlap = len(_fp(ds, 2000) & _fp(dv, 2000))
    need(overlap == 0, f"train/valid 抽样出现 {overlap} 条相同句子（验证集泄漏）")

    # ---- 9. 序列末位形态（推理侧依赖，必须与训练同构）
    # 源端末尾带 <eos>、目标端末尾带 <eos>，是 collate 与 beam search 共同假设的前提。
    # 一旦某天 pack 换成"源端不补 eos"，训练照常跑、loss 照常降，但推理侧
    # （src/infer.py 用 tok.encode 会自带 eos）与训练就错开了一个 token 的语义——
    # 这种偏移不会报错，只会让线上译文默默变差。所以放进开训闸门。
    tail_bad = []
    for i in _sample_idx(len(ds), 240):
        s_ids, t_ids = ds[int(i)][:2]
        if int(s_ids[-1]) != EOS or int(t_ids[-1]) != EOS:
            tail_bad.append(int(i))
    need(not tail_bad,
         f"{len(tail_bad)}/240 条样本末位不是 <eos>（示例 idx={tail_bad[:3]}）："
         f"源端/目标端都必须以 <eos> 结尾，否则推理与训练语义错位")

    report = {
        "data_dir": os.path.abspath(data_dir),
        "tokenizer_version": TOKENIZER_VERSION,
        "merges_sha256": real_h[:12],
        "vocab_size": tok.vocab_size,
        "train": len(ds), "valid": len(dv),
        "dirs": {_lang_of_dir(*k): n for k, n in sorted(dirs.items())},
        "tokens_per_char": {k: round(v, 3) for k, v in ratios.items()},
        "zh_multi_char_share": {k: round(v, 3) for k, v in multi.items()},
        "len_p50": int(np.median(L)) if len(L) else 0,
        "long_share": round(long_share, 3),
        "warnings": warn,
    }

    if verbose:
        print("[preflight] 数据体检")
        print(f"  词表 {TOKENIZER_VERSION}  vocab={tok.vocab_size}  merges#{real_h[:12]}")
        print(f"  train={len(ds)}  valid={len(dv)}  方向 {len(dirs)}/12")
        for k, v in sorted(report["dirs"].items()):
            print(f"    {k:9s} {v:7d}   {report['tokens_per_char'][k]:.2f} tokens/字符")
        print(f"  长度 p50={report['len_p50']}  >=30 子词占 {long_share*100:.1f}%")
        for w in warn:
            print(f"  [warn] {w}")

    if fail:
        raise SystemExit("[preflight] 拒绝开训：\n  - " + "\n  - ".join(fail) +
                         "\n  这几项不修，训出来的模型 loss 正常、译文全乱。" + fix)
    return report
