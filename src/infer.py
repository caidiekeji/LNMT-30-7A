"""Host-side translation with a trained checkpoint (useful to sanity-check quality
before exporting; also the reference used to compare against the device output).

    python -m src.infer --ckpt runs/tiny_v1/best.pt --tokenizer data/processed/tokenizer \\
        --src-lang en --tgt-lang zh --text "the cat is on the table"
    echo "hello" | python -m src.infer --ckpt ... --tgt-lang ru

四道入口保护（都会在 stderr 明确说出来，不静默）：

1. **源超长自动截断**。编码器位置编码只有 ``max_len+2`` 个槽，超了 ``encode()`` 会
   ``ValueError`` 把整批推理打断。之前实测 640 字符（601 子词）直接抛异常退出。
   这里按 ``--max-src``（默认与训练 ``max_len`` 对齐）截断，并**保留末尾
   ``<eos>``**（训练数据里源序列末尾有 ``<eos>``，推理必须一致，否则编码器看到的
   分布与训练不同）。
2. **空输入不进模型**。空串/纯空白按空译文返回并标注 ``skipped``：喂进去只会得到
   一段与输入无关的噪声，看起来像"模型坏了"。
3. **``--text ""`` 不再挂起**。旧写法 ``if args.text`` 把空串当成"未提供"，转去读
   stdin，于是命令行调用直接卡住等输入。
4. **解码参数走 ``src/decode.py``**。以前这里自带一套 ``--max-new 256`` +
   ``--lp 0.6 final`` + ``--ngram 3``，与 ``evaluate.py`` 的 cap 规则、
   ``train.evaluate`` 的 96 封顶三者互不相同 —— 同一权重能给出三个分数。
   现在默认从 checkpoint 的 ``decode_policy`` 读，命令行只作显式覆盖。
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from . import decode
from .model import ModelConfig, Translator
from .search import beam_search
from .tokenizer import BPETokenizer, EOS, LANGS, LANG_OFFSET


def _truncate_src(ids, limit: int, warn):
    """截断源 token，**保留末尾 <eos>**（与训练数据的源端形态一致）。"""
    if len(ids) <= limit:
        return ids, False
    warn(f"源序列 {len(ids)} token 超过上限 {limit}，已截断（保留末尾 <eos>）；"
         f"被切掉的部分不参与翻译")
    return ids[:max(1, limit - 1)] + [EOS], True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--src-lang", default="en")
    ap.add_argument("--tgt-lang", default="zh")
    ap.add_argument("--text", default=None,
                    help="省略则从 stdin 逐行读；显式传空串表示「翻译一个空串」")
    ap.add_argument("--max-new", type=int, default=None,
                    help="生成长度硬上限；不传用策略默认，再被位置容量夹")
    ap.add_argument("--max-src", type=int, default=0,
                    help="源 token 上限；0=与训练口径一致（config.max_len），超长自动截断")
    ap.add_argument("--len-ratio", type=float, default=None,
                    help="cap=len_ratio×源长度+slack；不传用策略默认 3.0")
    ap.add_argument("--beam", type=int, default=None)
    ap.add_argument("--ngram", type=int, default=None,
                    help="no-repeat n-gram；默认 0（关）。开了输出是护栏改写的结果，不是模型本身")
    ap.add_argument("--lp", type=float, default=None)
    ap.add_argument("--lp-mode", choices=["final", "step"], default=None,
                    help="final=只在最后按长度归一化（同长 beam 下等价于无效）；"
                         "step=每步 topk 前归一化，长度惩罚真正生效")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="默认有卡就用卡；纯 CPU 机器上行为与旧版一致")
    args = ap.parse_args()

    if args.src_lang not in LANGS:
        raise SystemExit(f"--src-lang {args.src_lang!r} 不支持，可选：{LANGS}")
    if args.tgt_lang not in LANGS:
        raise SystemExit(f"--tgt-lang {args.tgt_lang!r} 不支持，可选：{LANGS}")

    def warn(msg):
        print(f"[warn] {msg}", file=sys.stderr, flush=True)

    ck = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    # train.py 存的是 "config"，实验脚本（experiments/*）存的是 "cfg"：两种都认，
    # 否则拿实验权重做推理会直接 KeyError。
    cfg_d = ck.get("config", ck.get("cfg"))
    if cfg_d is None or "model" not in ck:
        raise SystemExit(f"{args.ckpt} 不是本工程的 checkpoint（缺 config/cfg 或 model）")
    cfg = ModelConfig.from_dict(cfg_d)
    tok = BPETokenizer.load(args.tokenizer)
    cfg.vocab_size = tok.vocab_size
    model = Translator(cfg).eval().to(args.device)
    model.load_state_dict(ck["model"])

    # 位置编码容量：源侧还要多放 1 个 <src_lang>，所以源 token 上限比容量少 1。
    # 默认上限取 config.max_len——**和训练完全一致**。训练把长句截到 max_len，
    # 推理若不截，编码器看到的是训练时从未出现过的长度，属于分布外输入。
    pos_cap = int(getattr(model.pos_emb, "num_embeddings", cfg.max_len + 2))
    pol = decode.from_checkpoint(ck)
    for _k, _v in (("beam", args.beam), ("length_penalty", args.lp),
                   ("lp_mode", args.lp_mode), ("no_repeat_ngram", args.ngram),
                   ("max_new_tokens", args.max_new), ("len_ratio", args.len_ratio)):
        if _v is not None:
            pol = pol.with_(**{_k: _v})
    want = int(args.max_src) if args.max_src else min(pol.max_src_tokens, int(cfg.max_len))
    max_src = max(1, min(want, pos_cap - 1))
    if want > pos_cap - 1:
        warn(f"--max-src {want} 超过位置编码容量允许的 {pos_cap - 1}，已夹到 {max_src}")

    src_id = LANGS.index(args.src_lang)
    tgt_id = LANGS.index(args.tgt_lang)
    if args.text is not None:
        lines = [args.text]                      # 空串也是有效输入，不再退化成读 stdin
    else:
        lines = [l.rstrip("\n") for l in sys.stdin]

    for line in lines:
        empty = not line.strip()
        if empty:
            # 空输入不喂模型：编码器只能看到 <lang>+<eos>，输出必然是与输入无关的噪声。
            hyp, cut = "", False
        else:
            ids, cut = _truncate_src(tok.encode(line), max_src, warn)
            src = torch.tensor([[LANG_OFFSET + src_id] + ids], dtype=torch.long,
                               device=args.device)
            mask = torch.ones_like(src, dtype=torch.bool)
            cap = pol.cap(len(ids), cfg.max_len, pos_cap)
            out = beam_search(model, src, mask,
                              torch.tensor([LANG_OFFSET + tgt_id], device=args.device),
                              **pol.kwargs(cap, scoring=False))
            hyp = tok.decode(out[0].tolist())
            # 单句模式下明确说出"是不是被 cap 截断"：不报的话，拖尾输出看起来
            # 就像正常译文，而"撞上限"与"模型自己停"是两种完全不同的问题。
            gen_ids = out[0].tolist()[1:]
            if args.text is not None and gen_ids and gen_ids[-1] != cfg.eos_id:
                warn(f"输出 {len(gen_ids)} token 未吐 <eos>，撞到 cap={cap} 被截断")
        print(f"{args.src_lang}->{args.tgt_lang}  {hyp}")
        if args.text is None:
            print(json.dumps({"src": line, "hyp": hyp,
                              "src_truncated": cut, "skipped": empty},
                             ensure_ascii=False))


if __name__ == "__main__":
    main()
