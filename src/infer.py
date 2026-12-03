"""Host-side translation with a trained checkpoint (useful to sanity-check quality
before exporting; also the reference used to compare against the device output).

    python -m src.infer --ckpt runs/tiny_v1/best.pt --tokenizer data/processed/tokenizer \
        --src-lang en --tgt-lang zh --text "the cat is on the table"
    echo "hello" | python -m src.infer --ckpt ... --tgt-lang ru
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from .model import ModelConfig, Translator
from .search import beam_search
from .tokenizer import BPETokenizer, LANGS, LANG_OFFSET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--src-lang", default="en")
    ap.add_argument("--tgt-lang", default="zh")
    ap.add_argument("--text", default=None, help="omit to read lines from stdin")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="默认有卡就用卡；纯 CPU 机器上行为与旧版一致")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    cfg = ModelConfig.from_dict(ck["config"])
    tok = BPETokenizer.load(args.tokenizer)
    cfg.vocab_size = tok.vocab_size
    model = Translator(cfg).eval().to(args.device)
    model.load_state_dict(ck["model"])

    src_id = LANGS.index(args.src_lang)
    tgt_id = LANGS.index(args.tgt_lang)
    lines = [args.text] if args.text else [l.rstrip("\n") for l in sys.stdin if l.strip()]

    for line in lines:
        ids = tok.encode(line)
        src = torch.tensor([[LANG_OFFSET + src_id] + ids], dtype=torch.long, device=args.device)
        mask = torch.ones_like(src, dtype=torch.bool)
        out = beam_search(model, src, mask,
                          torch.tensor([LANG_OFFSET + tgt_id], device=args.device),
                          beam=args.beam, max_new_tokens=args.max_new,
                          no_repeat_ngram=args.ngram)
        hyp = tok.decode(out[0].tolist())
        print(f"{args.src_lang}->{args.tgt_lang}  {hyp}")
        if not args.text:
            print(json.dumps({"src": line, "hyp": hyp}, ensure_ascii=False))


if __name__ == "__main__":
    main()
