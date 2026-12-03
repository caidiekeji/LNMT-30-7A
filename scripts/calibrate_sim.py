"""语义过滤阈值标定：看每个方向 LaBSE/MiniLM 相似度的真实分布，别再拍脑袋定 0.62。

用法（在实例上）：
    python scripts/calibrate_sim.py --pairs zh-ja,zh-vi,zh-de --n 2000 \
        --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

输出每个方向的 p1/p5/p10/p25/p50 分布。取 p5~p10 作为阈值，
通常能滤掉明显错位、又不会砍掉太多正常句对。
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_source                      # noqa: E402
from prep import gate              # noqa: E402


def load_pairs(pair, n, local_dir):
    a, b = pair.split("-")
    rows = []
    path = os.path.join(local_dir, f"{pair}.tsv")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in itertools.islice(f, n * 4):
                s, t = line.rstrip("\n").split("\t")[:2]
                rows.append((s, t))
    elif hf_source.has_source(a, b):
        rows = list(itertools.islice(hf_source.iter_pairs(a, b, cap=n * 4), n * 4))
    kept = [(s, t) for s, t in rows if gate(s, t, b)][:n]
    return kept, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="zh-ja,zh-vi,zh-de")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--local-dir", default="data/ship")
    a = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    import torch
    nth = int(os.environ.get("NM_THREADS", "0") or 0)
    if nth:
        torch.set_num_threads(nth)
    m = SentenceTransformer(a.model, device="cuda" if torch.cuda.is_available() else "cpu")
    print(f"[model] {a.model}")

    for pair in a.pairs.split(","):
        rows, _ = load_pairs(pair, a.n, a.local_dir)
        if len(rows) < 50:
            print(f"{pair}: 样本太少（{len(rows)}），跳过")
            continue
        src = [x[0] for x in rows]; tgt = [x[1] for x in rows]
        es = m.encode(src, normalize_embeddings=True, batch_size=128, show_progress_bar=False)
        et = m.encode(tgt, normalize_embeddings=True, batch_size=128, show_progress_bar=False)
        sims = sorted(float(x) for x in (es * et).sum(-1))
        q = lambda p: sims[int(p * (len(sims) - 1))]
        print(f"{pair}: n={len(sims)} p1={q(.01):.3f} p5={q(.05):.3f} p10={q(.10):.3f} "
              f"p25={q(.25):.3f} p50={q(.5):.3f} | 建议阈值 p5={q(.05):.2f}")


if __name__ == "__main__":
    main()
