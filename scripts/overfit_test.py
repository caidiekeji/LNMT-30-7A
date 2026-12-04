"""过拟合测试：用少量样本训几百步，验证整条管线是否正确。

为什么值得先花这 10 分钟：
    标签错位、padding 没屏蔽、语言 ID 反了、BPE 编码不一致……
    这些 bug 在正常训练里要几小时后才表现为"分数很低"，你无法区分是
    bug 还是数据不够。而在 8 条样本上，模型必须能背下来。
    背不下来 = 管线有 bug，立刻停，只损失 10 分钟。

用法：
    python scripts/overfit_test.py --config configs/cpu_8core.yaml --data data/v3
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
from src import decode                                # noqa: E402
from src.data import PackedParallel, collate          # noqa: E402
from src.model import ModelConfig, build_model        # noqa: E402
from src.metrics import corpus_chrf                   # noqa: E402
from src.search import beam_search
from src.tokenizer import BPETokenizer, LANG_OFFSET                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cpu_8core.yaml")
    ap.add_argument("--data", default="data/v3")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--n", type=int, default=8, help="参与过拟合的样本数")
    ap.add_argument("--pair", default=None,
                    help="只测一个方向，如 en-zh。单方向 100 条最快，用于验证管线；"
                         "不传则铺满全部方向（慢 3-5 倍，能顺带验证方向映射）")
    ap.add_argument("--lr", type=float, default=3e-3, help="过拟合用高学习率")
    ap.add_argument("--target-loss", type=float, default=0.02,
                    help="早停阈值：loss 低于它就认为背熟了，不必跑满 --steps。"
                         "0.02 对应逐 token 准确率约 99.8%%，自回归 30 token 全对概率约 94%%")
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

    if a.pair:
        try:
            s_id, t_id = (meta["lang2id"][x] for x in a.pair.split("-"))
        except (KeyError, ValueError):
            raise SystemExit(f"[overfit] --pair={a.pair} 解析失败；"
                             f"可用方向：{'/'.join(sorted(meta['lang2id']))}")
        keep = (int(s_id), int(t_id))
        if keep not in per_dir:
            have = ", ".join(f"{inv[k[0]]}-{inv[k[1]]}" for k in sorted(per_dir))
            raise SystemExit(f"[overfit] 数据里没有 {a.pair} 方向；实际有：{have}")
        per_dir = {keep: per_dir[keep]}
        print(f"[overfit] 限定方向 {a.pair}，该方向共 {len(per_dir[keep])} 条")

    picks = []
    # 轮询取样，而不是"每方向取前 2 条再截断"：后者 n>24 时就取不满，
    # 而且 100 条会全部集中在文件顺序最靠前的几个方向。
    cursor = {k: 0 for k in per_dir}
    while len(picks) < a.n:
        added = False
        for key in sorted(per_dir):
            if len(picks) >= a.n:
                break
            if cursor[key] < len(per_dir[key]):
                picks.append(per_dir[key][cursor[key]])
                cursor[key] += 1
                added = True
        if not added:
            print(f"[overfit] 数据只有 {len(picks)} 条，少于请求的 {a.n} 条")
            break
    dirs = [f"{inv[int(ds.langs[i][0])]}->{inv[int(ds.langs[i][1])]}" for i in picks]
    print(f"[overfit] 取样 {len(picks)} 条，方向 {sorted(set(dirs))}")

    model = build_model(mcfg, "cpu")
    pos_cap = int(getattr(model.pos_emb, "num_embeddings", mcfg.max_len + 2))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    items = [ds[i] for i in picks]
    # 按源句长度排序后切微批。100 条挤成一个 batch 时，整个张量被最长那句
    # padding 到同一长度（实测有 200+ token 的长句），算力浪费三倍以上；
    # 微批 + 梯度累加在数学上与整批完全等价，只是不白算 padding。
    items.sort(key=lambda x: len(x[0]))
    BUDGET, micros, cur, cur_max = 1024, [], [], 0
    for it in items:
        m = max(cur_max, len(it[0]) + 1, len(it[1]))
        if cur and (len(cur) + 1) * m > BUDGET:
            micros.append(cur)
            cur, m = [], max(len(it[0]) + 1, len(it[1]))
        cur.append(it)
        cur_max = m
    if cur:
        micros.append(cur)
    # 100 条是固定集合，batch 拼装每步都一样：缓存一次，训练循环里直接复用。
    # 每步重拼 100 条 numpy→tensor 在 2 核上是实打实的开销。
    batches = [{k: v for k, v in vars(collate(mic)).items()} for mic in micros]
    real_tok = sum(int((b["tgt_out"] != mcfg.pad_id).sum() + b["src_mask"].sum())
                   for b in batches)
    pad_tok = sum(int(b["src"].numel() + b["tgt_in"].numel()) for b in batches)
    print(f"[overfit] {len(items)} 条切成 {len(micros)} 个微批，"
          f"每批 {[len(m) for m in micros]} 条；"
          f"真实 token {real_tok}，含 padding {pad_tok}（填充率 {1-real_tok/pad_tok:.1%}）",
          flush=True)

    model.train()
    losses = []
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for b in batches:
            logits = model(b["src"], b["src_mask"], b["tgt_in"], b["tgt_mask"])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   b["tgt_out"].reshape(-1),
                                   ignore_index=mcfg.pad_id, label_smoothing=0.0)
            (loss / len(batches)).backward()
            loss_val += float(loss.detach()) / len(batches)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss_val)
        if step % 50 == 0:
            print(f"  step {step}: loss {losses[-1]:.4f}", flush=True)
        if step >= 100 and loss_val < a.target_loss:
            print(f"  step {step}: loss {loss_val:.4f} < {a.target_loss}，已背熟，提前结束",
                  flush=True)
            break

    model.eval()
    hyps, refs, hit = [], [], 0
    for i in items:
        one = collate([i])
        # 生成长度按源句封顶：不封顶时每句都跑满 256 步，100 条在 2 核上要跑十几分钟，
        # 而且没收敛的模型会吐一长串重复 token，看不出问题在哪。
        src_max = int(one.src_mask.sum(1).max())
        # 与正式评测同一套 cap 规则（以前这里是第三套：min(256, 96, 2*src+8)）。
        cap = decode.DEFAULT.cap(src_max, mcfg.max_len, pos_cap)
        out = beam_search(model, one.src, one.src_mask, one.tgt_lang + LANG_OFFSET,
                          **decode.DEFAULT.with_(beam=1).kwargs(cap, scoring=True))
        h = tok.decode(out.tolist()[0][1:])
        r = tok.decode(one.tgt_out.tolist()[0])
        hyps.append(h)
        refs.append(r)
        hit += int(h.strip() == r.strip())

    score = corpus_chrf(hyps, refs)
    final = losses[-1]
    print(f"\n[overfit] 最终 loss={final:.4f}  重构 chrF={score:.1f}  "
          f"逐字完全一致={hit}/{len(items)}")
    for h, r in list(zip(hyps, refs))[:3]:
        print(f"   出: {h[:50]}\n   参: {r[:50]}")

    ok = final < 1.0 and score > 75
    print("\n[PASS] 管线正确，可以开训" if ok else
          f"\n[FAIL] 背不下 {len(items)} 条样本 = 管线有 bug，别开训"
          "（查：语言 ID、mask、编码是否一致）")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
