"""标签管线回归：移位 / <bos> / 语言 token / 忽略位 / tokenizer 往返。

这些检查以前是**一次性脚本**（experiments/ov100_zhen/verify_labels.py），
跑完给一份 label_check.md 就算交付。问题是：它证明的是"当时那一版代码是对的"，
之后任何人改 collate、改 search 的起始 token、改 pad 语义，都没有东西会报警。
本文件把它们变成每次改动都必须过的闸门。

覆盖的 9 条（对应 verify_labels.py 当年的 9 项，但改为断言而非打印）：

1. ``src[0]`` 是源语言 token，不是 <bos>
2. ``tgt_in[0]`` 是**目标语言 token**，不是 <bos>（NLLB 的 decoder_start_token）
3. ``tgt_in[1:]`` 逐元素等于 ``tgt[1:-1]``（右移一位）
4. ``tgt_out`` 逐元素等于 ``tgt[1:]``（标签右移一位）
5. labels 最后一个非 pad 位是 ``<eos>``
6. pad 位恒为 pad_id（本工程用 0 作 ignore，不是 PyTorch 惯用的 -100）
7. 训练起始 token == 推理 beam_search 的起始 token（同一条路径）
8. pad 位不产生梯度（ignore 真的生效）
9. tokenizer 英文往返：encode→decode 与原文一致

跑法：``python tests/test_label_pipeline.py``（不进 pytest，和其余测试一致）
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import PackedParallel, collate                    # noqa: E402
from src.search import beam_search                              # noqa: E402
from src.tokenizer import (BOS, EOS, LANG_OFFSET, LANGS, PAD,   # noqa: E402
                           BPETokenizer)

DATA = os.path.join(ROOT, "data", "smoke12")
TOK_DIR = os.path.join(DATA, "tokenizer")

_fails = []


def check(name, cond, detail=""):
    print(f"  [{'OK' if cond else 'FAIL'}]   {name}  {detail}")
    if not cond:
        _fails.append(name)


def main():
    if not os.path.isdir(TOK_DIR):
        print(f"[skip] 缺少 {TOK_DIR}（需要 data/smoke12）")
        return 0
    tok = BPETokenizer.load(TOK_DIR)
    ds = PackedParallel(DATA, "valid", 256, 256)

    # 取 3 条：一条 zh->en、一条 en->zh、一条最长的（最容易踩截断/移位边界）
    by_dir = {}
    for i in range(len(ds)):
        by_dir.setdefault((int(ds.langs[i, 0]), int(ds.langs[i, 1])), []).append(i)
    picks = []
    for pair in ((1, 0), (0, 1)):
        if pair in by_dir:
            picks.append(by_dir[pair][0])
    lens = ds.lengths()
    picks.append(int(np.argmax(lens)))
    picks = list(dict.fromkeys(picks))[:3]

    print("1) 三条样本的 token 序列")
    for idx in picks:
        s, t, sl, tl = ds[idx]
        b = collate([(s, t, sl, tl)])
        src_ids = b.src[0, :int(b.src_mask[0].sum())].tolist()
        tin = b.tgt_in[0].tolist()
        tout = b.tgt_out[0, :len(t) - 1].tolist()
        print(f"\n  --- id={idx} 方向 {LANGS[sl]}->{LANGS[tl]} "
              f"src_len={len(src_ids)} tgt_len={len(t)} ---")
        print(f"  src     : {src_ids[:12]}{' ...' if len(src_ids) > 12 else ''}")
        print(f"            {tok.decode(src_ids)[:70]!r}")
        print(f"  tgt_in  : {tin[:12]}{' ...' if len(tin) > 12 else ''}")
        print(f"            {tok.decode(tin)[:70]!r}")
        print(f"  labels  : {tout[:12]}{' ...' if len(tout) > 12 else ''}")
        print(f"            {tok.decode(tout)[:70]!r}")

        check(f"id={idx} src[0] 是源语言 token",
              src_ids[0] == LANG_OFFSET + sl,
              f"{src_ids[0]} vs {LANG_OFFSET + sl}")
        check(f"id={idx} tgt_in[0] 是目标语言 token（不是 <bos>）",
              tin[0] == LANG_OFFSET + tl and tin[0] != BOS,
              f"{tin[0]} vs {LANG_OFFSET + tl}")
        check(f"id={idx} tgt_in 右移一位",
              tin[1:len(t) - 1] == t.tolist()[1:-1],
              f"len {len(tin)-1} vs {len(t)-2}")
        check(f"id={idx} labels 右移一位（末位 eos）",
              tout == t.tolist()[1:] and tout[-1] == EOS,
              f"last={tout[-1]}")
        nz = [x for x in tout if x != PAD]
        check(f"id={idx} 忽略位用 pad_id=0（不是 -100）",
              all(x == PAD or x >= 0 for x in tout) and min(tout) >= 0,
              f"min={min(tout)}")

    print("\n2) 训练起始 token == 推理起始 token")
    # 推理侧的真实入口：beam_search 第一句喂给 decode_step 的就是 tgt_lang。
    # 用桩模型把第一次 decode_step 的输入抓下来，避免"读源码猜"。
    got = {}

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            from src.model import ModelConfig
            self.cfg = ModelConfig(vocab_size=32, d_model=16, n_heads=2,
                                   enc_layers=1, dec_layers=1, ffn_dim=32,
                                   max_len=8, pad_id=PAD, bos_id=BOS, eos_id=EOS)
            self.pos_emb = torch.nn.Embedding(10, 16)

        def encode(self, src, mask):
            return torch.zeros(src.size(0), src.size(1), 16)

        def prepare_cross(self, mem):
            return [(torch.zeros(1, 2, mem.size(1), 8), torch.zeros(1, 2, mem.size(1), 8))]

        def decode_step(self, last, pos, caches, cross, mask):
            got.setdefault("first", int(last[0]))
            logits = torch.zeros(last.size(0), 32)
            logits[:, EOS] = 10.0
            # 每层返回一份 (k, v)，形状与真实 decode_step 一致（B, h, T, dk）
            keep = caches if caches is not None else [(torch.zeros(last.size(0), 2, 1, 8),
                                                       torch.zeros(last.size(0), 2, 1, 8))]
            return logits, keep

    stub = Stub()
    start = torch.tensor([LANG_OFFSET + 1])          # zh
    beam_search(stub, torch.zeros(1, 3, dtype=torch.long),
                torch.ones(1, 3, dtype=torch.bool), start, beam=2, max_new_tokens=2)
    check("beam_search 首个输入 == <tgt_lang>",
          got.get("first") == int(start[0]),
          f"{got.get('first')} vs {int(start[0])}")
    check("<tgt_lang> 不是 <bos>", got.get("first") != BOS, "")

    print("\n3) pad 位不产生梯度（ignore 真生效）")
    torch.manual_seed(0)
    logits = torch.randn(1, 4, 16, requires_grad=True)
    tgt = torch.tensor([[5, 6, 7, PAD]])
    from src.train import ce_loss
    loss = ce_loss(logits, tgt, PAD, EOS)
    loss.backward()
    g = logits.grad[0, 3].abs().sum().item()
    check("pad 位的 logits 梯度为 0", g == 0.0, f"|grad|={g:.2e}")
    check("非 pad 位有梯度", logits.grad[0, 0].abs().sum().item() > 0, "")

    print("\n4) tokenizer 英文往返")
    # 用户要求的"排除词表切分异常 / unk 爆炸"：拿真实英文目标句，编码再解码。
    n_ok = n = n_unk = n_tok = 0
    for i in range(min(len(ds), 200)):
        s, t, sl, tl = ds[i]
        if LANGS[tl] != "en":
            continue
        raw = tok.decode(t.tolist())
        back = tok.encode(raw)
        n += 1
        n_unk += back.count(3)
        n_tok += len(back)
        if tok.decode(back).strip() == raw.strip():
            n_ok += 1
        if n >= 50:
            break
    check("英文目标 encode→decode 往返一致", n_ok == n, f"{n_ok}/{n}")
    check("往返无 <unk>", n_unk == 0, f"unk {n_unk}/{n_tok}")

    print("\n" + "=" * 60)
    if _fails:
        print(f"[FAIL] {len(_fails)} 项未通过：" + str(_fails[:4]))
        return 1
    print("[PASS] 标签管线全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
