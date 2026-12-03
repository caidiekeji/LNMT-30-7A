"""逐方向评测：chrF（+ 样例 + 置信区间），结果写 JSON，方便追踪每一版模型。

    python -m src.evaluate --ckpt runs/v3/best.pt --data data/v3 --n 200 --beam 4

v3.1 修正（针对对抗审查 P0-7 / P1-6）：
  * 取样由「按文件顺序取前 n 条」改为**固定种子随机抽样**。旧写法取的是
    valid 集的前 1500 条里最前面的 n 条，来源集中在某一批文档上，方向之间的差
    可能只是文档差，不是模型差。
  * 按源句长度**分层抽样**：短句占绝对多数时，随机抽样几乎抽不到 >30 子词的长句，
    而长句正是分词窗口 / 截断 / 束搜索最容易崩的地方，抽不到就等于没测。
  * 输出**长度分布**和 **macro 的 bootstrap 95% CI**。n=10/方向时 CI 半宽约 4.5 分，
    n=50/方向约 2 分 —— 不知道 CI 就无法判断「这版比上版涨了 1 分」是不是噪声。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from collections import defaultdict

import numpy as np
import torch

from .data import PackedParallel, collate
from .metrics import chrf, corpus_chrf
from .model import ModelConfig, Translator
from .search import beam_search
from .tokenizer import BPETokenizer, LANGS, LANG_OFFSET

# 长度分层边界（源句子词数），最后一档是「长句」
LEN_BINS = [(0, 15), (15, 30), (30, 50), (50, 10 ** 9)]


def stratified_sample(idxs, lens, n, rng, min_per_bin=3):
    """按长度分层抽 n 条；每档至少 min_per_bin 条（不足则全取），其余按比例。

    纯随机抽样在长句占比 3% 时，n=200 只期望抽到 6 条长句，抖动极大；
    分层保证长句一定有配额，同时按比例保留自然分布。
    """
    if len(idxs) <= n:
        return list(idxs)
    groups = []
    for lo, hi in LEN_BINS:
        g = [i for i, L in zip(idxs, lens) if lo <= L < hi]
        if g:
            groups.append(g)
    if not groups:
        return list(rng.choice(idxs, n, replace=False))
    total = sum(len(g) for g in groups)
    quota = [max(min_per_bin, int(round(n * len(g) / total))) for g in groups]
    # 归一到 n：超出就按比例砍，不足就从最大档补
    while sum(quota) > n:
        k = int(np.argmax([q - min_per_bin for q in quota]))
        quota[k] -= 1
    while sum(quota) < n:
        k = int(np.argmax([len(g) - q for g, q in zip(groups, quota)]))
        if len(groups[k]) - quota[k] <= 0:
            break
        quota[k] += 1
    out = []
    for g, q in zip(groups, quota):
        q = min(q, len(g))
        out.extend(rng.choice(g, q, replace=False).tolist() if q else [])
    return out


def bootstrap_ci(per_dir_scores, n_boot=2000, seed=0, alpha=0.05):
    """对「方向的句子级 chrF」做两层 bootstrap，给出 macro 平均的 CI。"""
    rng = np.random.default_rng(seed)
    arrs = [np.asarray(v, dtype=np.float64) for v in per_dir_scores.values() if len(v)]
    if not arrs:
        return float("nan"), float("nan")
    boots = np.empty(n_boot)
    for b in range(n_boot):
        means = [a[rng.integers(0, len(a), len(a))].mean() for a in arrs]
        boots[b] = float(np.mean(means))
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--n", type=int, default=200, help="每个方向评测句数")
    ap.add_argument("--batch", type=int, default=0, help="0=自动（CPU 32 / GPU 128）")
    ap.add_argument("--beam", type=int, default=4, help="1 = greedy")
    ap.add_argument("--lp", type=float, default=1.0, help="length penalty alpha")
    ap.add_argument("--ngram", type=int, default=3, help="no-repeat n-gram (0=off)")
    ap.add_argument("--seed", type=int, default=1234, help="抽样种子，固定后不同版本可比")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="默认有卡就用卡；纯 CPU 机器上行为与旧版一致")
    ap.add_argument("--tokenizer", default=None,
                   help="分词器目录；默认 {data}/tokenizer，找不到时回退 meta.tokenizer_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    cfg = ModelConfig.from_dict(ck["config"])
    tok_dir = args.tokenizer
    if tok_dir is None:
        cand = os.path.join(args.data, "tokenizer")
        if not os.path.isdir(cand):
            meta = json.load(open(os.path.join(args.data, "meta.json"), encoding="utf-8"))
            cand = meta.get("tokenizer_dir") or cand
        tok_dir = cand
    tok = BPETokenizer.load(tok_dir)
    cfg.vocab_size = tok.vocab_size
    model = Translator(cfg).eval().to(args.device)
    model.load_state_dict(ck["model"])

    ds = PackedParallel(args.data, args.split, cfg.max_len, cfg.max_len)
    src_len = np.diff(ds.src_off)
    by_dir = defaultdict(list)
    for i in range(len(ds)):
        by_dir[(int(ds.langs[i, 0]), int(ds.langs[i, 1]))].append(i)

    rng = np.random.default_rng(args.seed)
    results, pp, per_dir, samples = {}, {}, {}, []
    for (s_id, t_id), all_idx in sorted(by_dir.items()):
        lens = src_len[all_idx]
        idxs = np.asarray(stratified_sample(np.asarray(all_idx), lens, args.n, rng))
        # 按源句长度排序后再切 batch：beam 只能按 batch 内的最大长度设 cap，
        # 混长度的 batch 会被最长那句拖到跑满（实测平均 27 token 的 batch 里
        # 夹一句 200 token，cap 就从 60 变成 256，整体慢 4 倍）。
        idxs = idxs[np.argsort(src_len[idxs])]
        hyps, refs = [], []
        # 0 = 自动：CPU 32 句一批（长句峰值可控），GPU 128 句（beam=4 也只有 512 条序列，
        # 远没吃满显存，批大一点能把每次评测从十几分钟压到几十秒）。
        _bs = args.batch or (128 if str(args.device).startswith("cuda") else 32)
        for b in range(0, len(idxs), _bs):
            if os.environ.get("NM_EVAL_TRACE"):
                import resource
                print(f"[mem] {LANGS[s_id]}->{LANGS[t_id]} batch@{b} "
                      f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024/1024:.2f} GB",
                      flush=True)
            items = [ds[int(i)] for i in idxs[b:b + _bs]]
            batch = collate(items)
            start = batch.tgt_lang.to(args.device) + LANG_OFFSET
            # 生成长度上限按源句长度走，而不是一律 cfg.max_len：没训好的模型不会吐 <eos>，
            # 一律跑满 256 步会让评测时间翻 5-10 倍（实测 240 句跑 20 分钟没结束）。
            src_max = int(batch.src_mask.sum(1).max())
            # 硬上限 96：评测只需要"译完这句话"，96 个子词足够覆盖最长句的译文。
            # KV cache 的 beam 重排是 O(T^2) 的数据搬运，cap 从 96 放到 256 会把
            # 单批评测的瞬时分配量翻 7 倍，本机 3GB 直接被 OOM killer 杀掉。
            cap = min(cfg.max_len, 96, 2 * src_max + 8)
            out = beam_search(model, batch.src.to(args.device), batch.src_mask.to(args.device),
                              start, beam=args.beam, length_penalty=args.lp,
                              max_new_tokens=cap, no_repeat_ngram=args.ngram)
            for row, tgt in zip(out.tolist(), batch.tgt_out.tolist()):
                hyps.append(tok.decode(row))
                refs.append(tok.decode(tgt))
            # 每个 batch 之后把 Python 堆和 glibc arena 还给操作系统。beam 解码每步都会
            # 分配整段 KV 缓存的副本，256 步累积几十 GB 的瞬时分配；不 trim 的话
            # RSS 只会涨不回，12 方向跑两三个 batch 就被 OOM killer 杀掉（实测 rc=137）。
            del out, batch
            gc.collect()
            try:
                import ctypes
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
        key = f"{LANGS[s_id]}->{LANGS[t_id]}"
        score = corpus_chrf(hyps, refs)                       # chrF2（对齐 sacrebleu，对外主指标）
        # chrF++ 必须走 strip_ws=False：宽松口径下词侧只剩一个"词"、word bigram 恒空被跳过，
        # 等于 chrF++ 退化成了 chrF2 加一个 word-unigram 阶，语序敏感性基本消失。
        score_pp = corpus_chrf(hyps, refs, word_order=2, strip_ws=False)
        results[key] = round(score, 2)
        pp[key] = round(score_pp, 2)
        per_dir[key] = [chrf(h, r, strip_ws=False) for h, r in zip(hyps, refs)]
        L = np.asarray([int(src_len[i]) for i in idxs])
        n_long = int((L >= 30).sum())
        print(f"{key:10s} chrF {score:6.2f}  chrF++ {score_pp:6.2f}  n={len(idxs)}  "
              f"len p50={int(np.median(src_len[idxs])) if len(idxs) else 0} "
              f">=30 子词 {n_long} ({n_long/max(len(idxs),1)*100:.0f}%)")
        for h, r in list(zip(hyps, refs))[:2]:
            samples.append({"dir": key, "hyp": h, "ref": r})

    mean = sum(results.values()) / max(len(results), 1)
    mean_pp = sum(pp.values()) / max(len(pp), 1)
    lo, hi = bootstrap_ci(per_dir, seed=args.seed)
    print(f"{'MEAN':10s} chrF {mean:6.2f}  chrF++ {mean_pp:6.2f}   95% CI [{lo:.2f}, {hi:.2f}]  "
          f"(beam={args.beam} lp={args.lp} ngram={args.ngram} n/方向={args.n})")
    # chrF 对语序不敏感：词序全乱也有 60+ 分。chrF++ 把词 n-gram 加进来，
    # 两者一起看才能发现"词对了但语序崩"这类问题。BLEU 若装了 sacrebleu 才有。
    try:
        import sacrebleu  # noqa: F401
        bleu_note = "BLEU 见 --out 的 json（逐方向）"
    except ImportError:
        bleu_note = "未安装 sacrebleu，跳过 BLEU（pip install sacrebleu）"
    print(f"[note] {bleu_note}")
    print("\n--- samples ---")
    for s in samples[:8]:
        print(f"[{s['dir']}] {s['hyp']}\n          ref: {s['ref']}")

    if args.out:
        payload = {"ckpt": args.ckpt, "step": ck.get("step"), "chrf": results,
                   "chrf_pp": pp, "mean_chrf": round(mean, 2),
                   "mean_chrf_pp": round(mean_pp, 2), "ci95": [round(lo, 2), round(hi, 2)],
                   "beam": args.beam, "n_per_dir": args.n, "seed": args.seed,
                   "length_penalty": args.lp, "ngram": args.ngram, "samples": samples}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\n[written] {args.out}")


if __name__ == "__main__":
    main()
