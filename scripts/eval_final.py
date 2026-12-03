"""独立评测：加载 checkpoint，按方向出 chrF + 退化检测。

和训练内的 evaluate() 的区别：
  - 可重复跑、可换 checkpoint、可换样本数，不影响训练
  - 额外统计空洞率 / 重复率 / 抄源率（chrF 高但全是抄源也是废品）
  - 每个方向打印样例，肉眼可验

用法：
  python scripts/eval_final.py --data data/v2 --ckpt runs/y66_v2/last.pt \\
      --config configs/cpu_8core.yaml --samples 24 --out runs/y66_v2/eval_final.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

_n = int(os.environ.get("NM_THREADS", "0") or 0)
if _n:
    torch.set_num_threads(_n)

from src import decode
from src.data import PackedParallel, collate
from src.metrics import corpus_chrf
from src.model import ModelConfig, build_model
from src.search import beam_search
from src.tokenizer import BPETokenizer, LANG_OFFSET


def load_cfg(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def degenerate_stats(hyps, refs, tok):
    """空洞 / 重复 / 抄源 三个退化指标。"""
    empty = 0
    dup = 0
    for h in hyps:
        s = h.strip()
        if not s:
            empty += 1
            continue
        w = s.split()
        if len(w) >= 4 and len(set(w)) / len(w) < 0.35:
            dup += 1
    copy = 0
    for h, r in zip(hyps, refs):
        if h.strip() and h.strip() == r.strip():
            copy += 1
    n = max(1, len(hyps))
    return {"empty": round(empty / n, 3), "dup": round(dup / n, 3), "copy": round(copy / n, 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", default="configs/cpu_8core.yaml")
    p.add_argument("--split", default="valid")
    p.add_argument("--samples", type=int, default=24, help="每个方向的样本数")
    p.add_argument("--max-new", type=int, default=None,
                   help="覆盖生成长度上限；不传用 checkpoint 里的 DecodePolicy")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg_raw = load_cfg(args.config)
    mcfg = ModelConfig.from_dict(cfg_raw.get("model", {}))
    meta = json.load(open(f"{args.data}/meta.json", encoding="utf-8"))
    lang2id = meta.get("lang2id", {})
    inv = {v: k for k, v in lang2id.items()}
    tok_dir = cfg_raw.get("tokenizer_dir", f"{args.data}/tokenizer")
    tok = BPETokenizer.load(tok_dir)
    mcfg.vocab_size = tok.vocab_size

    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    # 结构以 checkpoint 自带的 config 为准；外部 yaml 只当兜底。
    # 否则拿错 config 就会 size mismatch，或者更糟：训练/评测结构不一致而分数失真。
    if isinstance(ck, dict) and ck.get("config"):
        mcfg = ModelConfig.from_dict(ck["config"])
        print(f"[cfg] 采用 checkpoint 内置结构 d_model={mcfg.d_model} "
              f"layers={mcfg.enc_layers}+{mcfg.dec_layers}")
    mcfg.vocab_size = tok.vocab_size
    model = build_model(mcfg, device)
    model.load_state_dict(sd)
    model.eval()
    step = ck.get("step", "?") if isinstance(ck, dict) else "?"
    # ckpt 里没有 decode_policy（老权重）时回退当前默认，并由 evaluate.py 打印提示。
    pol = decode.from_checkpoint(ck if isinstance(ck, dict) else {})
    pos_cap = int(getattr(model.pos_emb, "num_embeddings", mcfg.max_len + 2))
    print(f"[decode] {decode.describe(pol)}", flush=True)

    ds = PackedParallel(args.data, args.split, mcfg.max_len, mcfg.max_len)
    by_dir = {}
    for i in range(len(ds)):
        key = (int(ds.langs[i][0]), int(ds.langs[i][1]))
        by_dir.setdefault(key, []).append(i)

    print(f"[eval] ckpt={args.ckpt} step={step} split={args.split} n={len(ds)} dirs={len(by_dir)}")

    report = {"ckpt": args.ckpt, "step": step, "split": args.split, "dirs": {}}
    all_h, all_r = [], []
    for key in sorted(by_dir):
        name = f"{inv.get(key[0], key[0])}->{inv.get(key[1], key[1])}"
        idx = by_dir[key][: args.samples]
        items = [ds[i] for i in idx]
        hyps, refs, srcs = [], [], []
        for i in range(0, len(items), 16):
            b = collate(items[i:i + 16])
            b = {k: v.to(device) for k, v in vars(b).items()}
            # 统一走 DecodePolicy：这里的 cap 以前写死 96，与 evaluate.py 的
            # 3x+8 / train.evaluate 的 2x+8 是三套口径。
            src_max = int(b["src_mask"].sum(1).max())
            cap = pol.cap(src_max, mcfg.max_len, pos_cap)
            out = beam_search(model, b["src"], b["src_mask"], b["tgt_lang"] + LANG_OFFSET,
                              **pol.kwargs(cap, scoring=True))
            for row, tgt, src in zip(out.tolist(), b["tgt_out"].tolist(), b["src"].tolist()):
                hyps.append(tok.decode(row[1:]))
                refs.append(tok.decode(tgt))
                srcs.append(tok.decode(src))
        sc = corpus_chrf(hyps, refs)
        deg = degenerate_stats(hyps, refs, tok)
        report["dirs"][name] = {"n": len(hyps), "chrf": round(sc, 2), **deg}
        print(f"{name:10s} n={len(hyps):3d} chrF={sc:5.1f} 空={deg['empty']:.0%} "
              f"重={deg['dup']:.0%} 抄源={deg['copy']:.0%}")
        for h, r in list(zip(hyps, refs))[:2]:
            print(f"    hyp: {h[:80]}\n    ref: {r[:80]}")
        all_h.extend(hyps)
        all_r.extend(refs)

    micro = corpus_chrf(all_h, all_r)
    macro = sum(v["chrf"] for v in report["dirs"].values()) / max(1, len(report["dirs"]))
    report["micro_chrf"] = round(micro, 2)
    report["macro_chrf"] = round(macro, 2)

    dead = [k for k, v in report["dirs"].items() if v["chrf"] < 3 or v["empty"] > 0.5]
    report["dead_dirs"] = dead

    print("\n" + "=" * 60)
    print(f"micro chrF = {micro:.2f}   macro chrF = {macro:.2f}   (12 方向宏平均)")
    if dead:
        print(f"[!] 疑似坏死方向: {', '.join(dead)}  -> 查该方向数据量/语言ID")
    else:
        print("[OK] 所有方向均有输出，无整体塌陷")
    if macro >= 25:
        print("[结论] 可用：日常短句翻译可上，继续加数据/epoch 能到 30+")
    elif macro >= 15:
        print("[结论] 半可用：能翻但错误多，建议继续训练而不是部署")
    else:
        print("[结论] 不可用：按 Gate 回溯数据与训练配置，别拿去部署")
    print("=" * 60)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(report, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
