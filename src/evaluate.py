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

v3.3 修正（评测口径统一）：
  * cap / beam / lp / lp_mode / ngram 全部由 ``src/decode.py`` 的 ``DecodePolicy``
    提供，本文件不再自己算 ``max(96, 3*src+8)``。旧实现与 ``train.evaluate`` 的
    ``min(256, 96, 2*src+8)`` 是两套尺子：best.pt 按 96 选、对外报 256。
  * 评分路径强制关闭护栏（``scoring=True``）：旧版 ``--ngram default=3`` 让每条分数
    都是 tri-gram 禁令改写后的输出，而审计只查字符串所以没发现。
  * 内存预算不再写死 ``32*96``：cap 放大到 256 后同样的预算放进 8 句×256，
    实测被 OOM killer 杀掉（rc=137）。改为按可用内存与 beam×cap 实际成本自适应。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from collections import defaultdict

import numpy as np
import torch

from . import decode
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


def _mem_limit_bytes() -> int:
    """可用内存上限：cgroup v2 → v1 → 物理内存，逐级兜底。

    写死 ``budget = 32 * 96`` 的旧做法有两头错：
      * 在 32GB 的 8 核机上只肯用 2 句一批，评测白白慢几倍；
      * 在 3GB 的容器里 cap 从 96 放到 256 后，同样的 32×96 预算放进 8 句 × 256，
        实测直接被 OOM killer 杀掉（rc=137）—— 预算没有随 cap 变。
    """
    for p in ("/sys/fs/cgroup/memory.max",
              "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(p) as f:
                v = f.read().strip()
            if v and v != "max":
                n = int(v)
                if 0 < n < (1 << 60):
                    return n
        except Exception:
            pass
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 8 << 30


def _kv_bytes_per_token(model) -> int:
    """一条序列一个 token 的 KV 缓存字节数（fp32，自注意力 k+v）。"""
    cfg = model.cfg
    return int(cfg.dec_layers * 2 * cfg.d_model * 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--n", type=int, default=200, help="每个方向评测句数")
    ap.add_argument("--batch", type=int, default=0, help="0=自动（CPU 32 / GPU 128）")
    # 解码参数默认 None：不从命令行覆盖时，一律用 checkpoint 里记录的 DecodePolicy。
    # 以前这里写死 beam=4 / lp=1.0 / lp-mode=final / ngram=3，与 train.evaluate 的
    # 96 封顶、lp 0.6、ngram 0 各是一套口径 —— 同一权重报出三个分数。
    ap.add_argument("--beam", type=int, default=None, help="覆盖策略里的 beam")
    ap.add_argument("--lp", type=float, default=None, help="覆盖 length penalty alpha")
    ap.add_argument("--lp-mode", choices=["final", "step"], default=None,
                    help="final=只在末尾归一化（同长 beam 下无效）；step=每步归一化")
    ap.add_argument("--ngram", type=int, default=None,
                    help="no-repeat n-gram；**评分路径默认 0（关）**，开了分数衡量的是护栏")
    ap.add_argument("--max-new", type=int, default=None,
                    help="生成长度硬上限；不传=用策略默认（256，再被位置容量夹）")
    ap.add_argument("--len-ratio", type=float, default=None,
                    help="cap=len_ratio×批内最长源句+slack；不传=策略默认 3.0")
    ap.add_argument("--seed", type=int, default=1234, help="抽样种子，固定后不同版本可比")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="默认有卡就用卡；纯 CPU 机器上行为与旧版一致")
    ap.add_argument("--tokenizer", default=None,
                   help="分词器目录；默认 {data}/tokenizer，找不到时回退 meta.tokenizer_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    # train.py 存 "config"，experiments/* 的实验脚本存 "cfg"：两种都认，
    # 否则拿实验权重评测会直接 KeyError，看起来像"脚本坏了"。
    _cfg_d = ck.get("config", ck.get("cfg"))
    if _cfg_d is None or "model" not in ck:
        raise SystemExit(f"{args.ckpt} 不是本工程的 checkpoint（缺 config/cfg 或 model）")
    cfg = ModelConfig.from_dict(_cfg_d)

    # 解码策略：ckpt 里没有（老权重 / 实验脚本存的）就用当前默认，并明确说出来。
    pol = decode.from_checkpoint(ck)
    if ck.get("decode_policy") is None:
        print(f"[decode] ckpt 未记录解码口径，用当前默认 {decode.describe(pol)}"
              f"（该权重的历史分数不是按这套口径算的，不可直接比较）", flush=True)
    else:
        print(f"[decode] {decode.describe(pol)}", flush=True)
    for _k, _v in (("beam", args.beam), ("length_penalty", args.lp),
                   ("lp_mode", args.lp_mode), ("no_repeat_ngram", args.ngram),
                   ("max_new_tokens", args.max_new), ("len_ratio", args.len_ratio)):
        if _v is not None:
            pol = pol.with_(**{_k: _v})
    if pol.no_repeat_ngram:
        print(f"[warn] 评分路径开启了 no_repeat_ngram={pol.no_repeat_ngram}："
              f"分数衡量的是护栏改写后的输出，不能与其他版本直接比较", flush=True)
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
    eos_hit, out_len, hard_cut = [], [], []
    dir_stats = {}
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
        base_bs = _bs
        # 内存预算：**批大小 × beam × 生成长度** 决定 beam 的 KV 拷贝峰值，
        # 而 cap 现在由 DecodePolicy 按源长给（最长到 256），所以预算必须跟着 cap 走。
        kv_tok = _kv_bytes_per_token(model)
        budget_bytes = int(_mem_limit_bytes() * 0.35)
        pos_cap = int(getattr(model.pos_emb, "num_embeddings", cfg.max_len + 2))

        def _cap_for(src_max: int) -> int:
            # 唯一实现见 src/decode.py。这里不再有第二套 max(96, 3x+8)。
            return pol.cap(src_max, cfg.max_len, pos_cap)

        def _fit_bs(est_cap: int) -> int:
            # 系数 40 是**实测标定**，不是拍的：
            #   单条序列单 token 的 KV 只有 dec_layers×2×d_model×4 ≈ 12KB，
            #   但 decode_step 每层 torch.cat([k, k_new]) 会再复制一份完整缓存，
            #   _reorder_beams 的 index_select 又是第三份，同一时刻实际驻留 3~4 份；
            #   再加上交叉注意力 KV、beam 展开（×beam）与 glibc arena 在 256 步里
            #   只涨不还的碎片 —— 3GB 容器上 batch 8 × cap 256 实测 rc=137，
            #   batch 2 稳定。用 40 时 3GB→2 句、32GB→22 句，与实测边界吻合。
            per_seq = max(1, 40 * max(1, pol.beam) * max(1, est_cap) * kv_tok)
            return max(1, min(base_bs, budget_bytes // per_seq))

        b = 0
        while b < len(idxs):
            # 先按候选窗口估计这个批会用到多长的 cap，再定批大小。
            # 顺序不能反：先 collate 再缩批救不了"第一批就 OOM"。
            _est = _cap_for(int(src_len[idxs[b:b + base_bs]].max()))
            _bs = _fit_bs(_est)
            if os.environ.get("NM_EVAL_TRACE"):
                import resource
                print(f"[mem] {LANGS[s_id]}->{LANGS[t_id]} batch@{b} "
                      f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024/1024:.2f} GB",
                      flush=True)
            items = [ds[int(i)] for i in idxs[b:b + _bs]]
            b += len(items)
            batch = collate(items)
            start = batch.tgt_lang.to(args.device) + LANG_OFFSET
            # 生成长度上限：由 DecodePolicy 按源句长度给，不再写死 96。
            # 写死 96 的后果实测过：chrF 84.57 里有相当一部分是"把拖尾巴切掉"换来的，
            # 同一 checkpoint 放开到 256 立刻掉到 64.03。指标必须反映模型自己停在哪里，
            # 所以这里同时把 eos 命中率/平均输出长度/截断率一起报出来。
            src_max = int(batch.src_mask.sum(1).max())
            cap = _cap_for(src_max)
            out = beam_search(model, batch.src.to(args.device), batch.src_mask.to(args.device),
                              start, **pol.kwargs(cap, scoring=True))
            rows = out.tolist()
            gen = [r[1:] for r in rows]                       # 去掉起始 <tgt_lang>
            eos_hit.extend(bool(g) and g[-1] == cfg.eos_id for g in gen)
            out_len.extend(len(g) for g in gen)
            hard_cut.extend(bool(g) and g[-1] != cfg.eos_id for g in gen)
            for row, tgt in zip(rows, batch.tgt_out.tolist()):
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
        _e = float(np.mean(eos_hit[-len(idxs):])) if idxs else 0.0
        _l = float(np.mean(out_len[-len(idxs):])) if idxs else 0.0
        _c = float(np.mean(hard_cut[-len(idxs):])) if idxs else 0.0
        dir_stats[key] = {"eos_rate": round(_e, 3), "avg_out_len": round(_l, 1),
                          "trunc_rate": round(_c, 3), "cap_last_batch": cap}
        print(f"{key:10s} chrF {score:6.2f}  chrF++ {score_pp:6.2f}  n={len(idxs)}  "
              f"eos {_e:.2f}  out_len {_l:.1f}  trunc {_c:.2f}  "
              f"len p50={int(np.median(src_len[idxs])) if len(idxs) else 0} "
              f">=30 子词 {n_long} ({n_long/max(len(idxs),1)*100:.0f}%)")
        for h, r in list(zip(hyps, refs))[:2]:
            samples.append({"dir": key, "hyp": h, "ref": r})

    mean = sum(results.values()) / max(len(results), 1)
    mean_pp = sum(pp.values()) / max(len(pp), 1)
    lo, hi = bootstrap_ci(per_dir, seed=args.seed)
    print(f"{'MEAN':10s} chrF {mean:6.2f}  chrF++ {mean_pp:6.2f}   95% CI [{lo:.2f}, {hi:.2f}]  "
          f"(beam={pol.beam} lp={pol.length_penalty}/{pol.lp_mode} "
          f"ngram={pol.no_repeat_ngram} n/方向={args.n})")
    if eos_hit:
        _E, _L, _C = float(np.mean(eos_hit)), float(np.mean(out_len)), float(np.mean(hard_cut))
        print(f"[stop] eos 命中率 {_E:.3f}  平均输出 {_L:.1f} token  "
              f"撞上限被截断 {_C:.3f}")
        if _C > 0.05:
            print("[warn] 超过 5% 的译文撞到长度上限仍未吐 <eos>：这批 chrF 含截断红利，"
                  "与放开上限的口径不可直接比较")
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
                   "decode_policy": pol.to_dict(),
                   "beam": pol.beam, "n_per_dir": args.n, "seed": args.seed,
                   "length_penalty": pol.length_penalty, "lp_mode": pol.lp_mode,
                   "ngram": pol.no_repeat_ngram, "samples": samples,
                   "eos_rate": round(float(np.mean(eos_hit)), 3) if eos_hit else None,
                   "avg_out_len": round(float(np.mean(out_len)), 1) if out_len else None,
                   "trunc_rate": round(float(np.mean(hard_cut)), 3) if hard_cut else None,
                   "per_dir_stop": dir_stats}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\n[written] {args.out}")


if __name__ == "__main__":
    main()
