"""过拟合测试：用少量样本训几百步，验证整条管线是否正确。

为什么值得先花这 10 分钟：
    标签错位、padding 没屏蔽、语言 ID 反了、BPE 编码不一致……
    这些 bug 在正常训练里要几小时后才表现为"分数很低"，你无法区分是
    bug 还是数据不够。而在 8 条样本上，模型必须能背下来。
    背不下来 = 管线有 bug，立刻停，只损失 10 分钟。

用法：
    python scripts/overfit_test.py --config configs/cpu_8core.yaml --data data/v2
退出码 0 = 通过，1 = 失败。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data import PackedParallel, collate          # noqa: E402
from src.model import ModelConfig, build_model        # noqa: E402
from src.metrics import corpus_chrf                   # noqa: E402
from src.search import beam_search
from src.tokenizer import BPETokenizer, LANG_OFFSET                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cpu_8core.yaml")
    ap.add_argument("--data", default="data/v2")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--n", type=int, default=8, help="参与过拟合的样本数")
    ap.add_argument("--lr", type=float, default=3e-3, help="过拟合用高学习率")
    a = ap.parse_args()

    cfg_raw = yaml.safe_load(open(a.config, encoding="utf-8"))
    mcfg = ModelConfig.from_dict(cfg_raw.get("model", {}))
    tok_dir = f"{a.data}/tokenizer"
    tok = BPETokenizer.load(tok_dir)
    mcfg.vocab_size = tok.vocab_size
    meta = json.load(open(f"{a.data}/meta.json", encoding="utf-8"))
    inv = {v: k for k, v in meta["lang2id"].items()}

    ds = PackedParallel(a.data, "train", mcfg.max_len, mcfg.max_len)
    # 覆盖尽量多的方向，每个方向取几条
    per_dir = {}
    for i in range(len(ds)):
        key = (int(ds.langs[i][0]), int(ds.langs[i][1]))
        per_dir.setdefault(key, []).append(i)
    picks = []
    for key in sorted(per_dir):
        picks.extend(per_dir[key][:2])
    picks = picks[: a.n]
    dirs = [f"{inv[int(ds.langs[i][0])]}->{inv[int(ds.langs[i][1])]}" for i in picks]
    print(f"[overfit] 取样 {len(picks)} 条，方向 {sorted(set(dirs))}")

    model = build_model(mcfg, "cpu")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    items = [ds[i] for i in picks]
    b = {k: v for k, v in vars(collate(items)).items()}

    model.train()
    losses = []
    for step in range(1, a.steps + 1):
        logits = model(b["src"], b["src_mask"], b["tgt_in"], b["tgt_mask"])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               b["tgt_out"].reshape(-1),
                               ignore_index=mcfg.pad_id, label_smoothing=0.0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
        if step % 50 == 0:
            print(f"  step {step}: loss {losses[-1]:.4f}", flush=True)

    model.eval()
    hyps, refs = [], []
    for i in items:
        one = collate([i])
        one = type("B", (), {"__getattr__": None}) if False else one
        out = beam_search(model, one.src, one.src_mask, one.tgt_lang + LANG_OFFSET, beam=1,
                                  max_new_tokens=mcfg.max_len)
        hyps.append(tok.decode(out.tolist()[0][1:]))
        refs.append(tok.decode(one.tgt_out.tolist()[0]))

    score = corpus_chrf(hyps, refs)
    final = losses[-1]
    print(f"\n[overfit] 最终 loss={final:.4f}  重构 chrF={score:.1f}")
    for h, r in list(zip(hyps, refs))[:3]:
        print(f"   出: {h[:50]}\n   参: {r[:50]}")

    ok = final < 1.0 and score > 75
    print("\n[PASS] 管线正确，可以开训" if ok else
          "\n[FAIL] 背不下 8 条样本 = 管线有 bug，别开训（查：语言 ID、mask、编码是否一致）")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
