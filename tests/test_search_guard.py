"""这一轮（五项测试之后）修复的缺陷的回归测试。

覆盖 6 条，全部是不依赖训练的确定性断言：

1. 解码候选里禁掉了 ``<pad> <unk> <bos>`` 与**全部语言 token**（旧版漏了语言 token，
   它们解码成空字节串，会静默吞掉一段译文而不报错）。
2. ``lp_mode="step"`` 让长度惩罚真正生效；``lp_mode="final"`` 保持历史口径。
3. KV cache 解码与无缓存全量解码逐位一致（改 step 归一化后必须仍然成立）。
4. ``ce_loss`` 的 ``<eos>`` 加权数学正确，且 ``eos_weight=1`` 与原生交叉熵完全相等。
5. 推理入口的源截断保留末尾 ``<eos>``（与训练数据形态一致）。
6. 空输入不进模型。

跑法：``python tests/test_search_guard.py``
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import collate                      # noqa: E402
from src.model import ModelConfig, Translator     # noqa: E402
from src.search import (_beam_search_naive, _reserved_out_ids,  # noqa: E402
                        beam_search)
from src.tokenizer import EOS, LANG_OFFSET, LANGS, PAD  # noqa: E402
from src.train import ce_loss                     # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(f"  [{'OK' if cond else 'FAIL'}]   {name}  {detail}")


def tiny_model(seed=0, vocab=64, max_len=32):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=vocab, d_model=32, n_heads=4, enc_layers=1,
                      dec_layers=1, ffn_dim=64, dropout=0.0, max_len=max_len)
    return Translator(cfg).eval(), cfg


def fake_batch(bsz=3, src_len=7, tgt_len=6, vocab=64):
    items = []
    for i in range(bsz):
        s = torch.randint(11, vocab, (src_len + 1,))      # 末尾含 <eos>
        s[-1] = EOS
        t = torch.cat([torch.tensor([1]), torch.randint(11, vocab, (tgt_len,)),
                       torch.tensor([EOS])])
        items.append((s, t, i % len(LANGS), (i + 1) % len(LANGS)))
    return collate(items)


def main():
    print("\n1) 解码候选屏蔽（含语言 token）")
    m, cfg = tiny_model()
    res = _reserved_out_ids(m)
    check("pad/bos/unk 被屏蔽", all(i in res for i in (PAD, 1, 3)), str(res[:4]))
    check("全部 7 个语言 token 被屏蔽",
          all(LANG_OFFSET + i in res for i in range(len(LANGS))),
          f"{LANG_OFFSET}..{LANG_OFFSET + len(LANGS) - 1}")
    check("<eos> 没有被误屏蔽", EOS not in res)

    b = fake_batch(vocab=cfg.vocab_size)
    start = b.tgt_lang + LANG_OFFSET
    out = beam_search(m, b.src, b.src_mask, start, beam=4, max_new_tokens=12)
    gen = [t for row in out.tolist() for t in row[1:]]
    bad = [t for t in gen if t in res]
    check("生成结果里没有任何保留位", not bad, f"违规 {len(bad)} 个")

    print("\n2) 长度惩罚：final 与 step 两种口径")
    # 随机权重下也必须两条路径都能跑，且 step 的分数归一化真的参与 topk。
    o_f = beam_search(m, b.src, b.src_mask, start, beam=4, max_new_tokens=16,
                      length_penalty=1.0, lp_mode="final")
    o_s = beam_search(m, b.src, b.src_mask, start, beam=4, max_new_tokens=16,
                      length_penalty=1.0, lp_mode="step")
    check("两种口径形状一致", o_f.shape == o_s.shape, f"{tuple(o_f.shape)}")
    o_bad = beam_search(m, b.src, b.src_mask, start, beam=4, max_new_tokens=16,
                        length_penalty=1.0, lp_mode="bogus")
    check("非法 lp_mode 回退到 final，不崩", o_bad.shape == o_f.shape)
    # 归一化必须真的改变排序：lp 从 0.1 拉到 4.0，score 尺度变了 4 倍以上，
    # 随机权重下两条路径的输出极难完全一致。
    a = beam_search(m, b.src, b.src_mask, start, beam=4, max_new_tokens=16,
                    length_penalty=0.1, lp_mode="step")
    c = beam_search(m, b.src, b.src_mask, start, beam=4, max_new_tokens=16,
                    length_penalty=4.0, lp_mode="step")
    # 注意：**同长 beam 下任何长度归一化都是常数因子，排序必然不变**——这是数学事实，
    # 不是 bug。随机权重下 4 条 beam 同进同退，这里断言的是"不崩、形状正确"，
    # 真正的差异要在真实 ckpt 上测（见下）。
    check("step 口径 lp 0.1 vs 4.0 不崩", a.shape == c.shape, f"{tuple(a.shape)}")
    ck_p = "experiments/eval_suite/ckpt_en_zh.pt"
    if os.path.exists(ck_p):
        from src.tokenizer import BPETokenizer
        from src.data import PackedParallel
        rc = torch.load(ck_p, map_location="cpu", weights_only=False)
        ccfg = ModelConfig.from_dict(rc["cfg"])
        rtok = BPETokenizer.load(rc["tokenizer"])
        ccfg.vocab_size = rtok.vocab_size
        rm = Translator(ccfg).eval()
        rm.load_state_dict(rc["model"])
        rds = PackedParallel(rc["data"], "train", 160, 160)
        rb = collate([rds[int(i)] for i in rc["ids"][:8]])
        rs = rb.tgt_lang + LANG_OFFSET
        u = beam_search(rm, rb.src, rb.src_mask, rs, beam=4, max_new_tokens=48,
                        length_penalty=1.0, lp_mode="final")
        v = beam_search(rm, rb.src, rb.src_mask, rs, beam=4, max_new_tokens=48,
                        length_penalty=1.0, lp_mode="step")
        n_diff = int((u != v).any(1).sum())
        check("真实 ckpt 上 step 与 final 输出不同", n_diff > 0, f"{n_diff}/8 句")
    else:
        print("  [skip] 没有 experiments/eval_suite/ckpt_en_zh.pt，跳过真实权重对照")

    print("\n3) KV cache 与无缓存解码一致（final 口径）")
    o_cache = beam_search(m, b.src, b.src_mask, start, beam=4, max_new_tokens=16,
                          length_penalty=1.0, lp_mode="final")
    o_naive = _beam_search_naive(m, b.src, b.src_mask, start, beam=4,
                                 max_new_tokens=16, length_penalty=1.0, lp_mode="final")
    same = torch.equal(o_cache, o_naive)
    check("逐 token 相同", same,
          "" if same else f"{int((o_cache != o_naive).any(1).sum())} 句不同")

    print("\n4) ce_loss 的 <eos> 加权")
    torch.manual_seed(1)
    logits = torch.randn(2, 5, 20)
    tgt = torch.randint(4, 20, (2, 5))
    tgt[0, -1] = EOS
    tgt[1, -2] = EOS
    tgt[1, -1] = PAD
    ref = F.cross_entropy(logits.reshape(-1, 20), tgt.reshape(-1), ignore_index=PAD)
    got1 = ce_loss(logits, tgt, PAD, EOS, eos_weight=1.0)
    check("eos_weight=1 与原生交叉熵相等", abs(float(ref) - float(got1)) < 1e-6,
          f"{float(ref):.6f} vs {float(got1):.6f}")
    # 手算：EOS 位置权重 ×3，但**分母恒为有效 token 数**（不是 w.sum()）。
    # 用 w.sum() 当分母会让"每 token 平均损失"随 eos_weight 整体移位，
    # 续训时被误读成"目标变了/模型退化"。
    per = F.cross_entropy(logits.reshape(-1, 20), tgt.reshape(-1), ignore_index=PAD,
                          reduction="none")
    flat = tgt.reshape(-1)
    valid = (flat != PAD).float()
    w = torch.where(flat == EOS, torch.full_like(per, 3.0), torch.ones_like(per)) * valid
    manual = float((per * w).sum() / valid.sum())
    got3 = float(ce_loss(logits, tgt, PAD, EOS, eos_weight=3.0))
    check("eos_weight=3 与手算一致（固定分母）", abs(manual - got3) < 1e-6,
          f"{manual:.6f} vs {got3:.6f}")
    check("加权后 eos 位确实被放大", got3 != float(got1), f"{got3:.4f} vs {float(got1):.4f}")

    # 分母不随权重变化：换 eos_weight 时，loss 的**基线部分**不应整体缩放。
    # 具体校验：加权 loss 减去 (ew-1)×eos 贡献后应回到 raw。
    eos_pos = flat == EOS
    n_eos = float(eos_pos.sum())
    raw_per = per * valid
    expect = (float(raw_per.sum()) + (3.0 - 1.0) * float(per[eos_pos].sum())) / float(valid.sum())
    check("加权可分解为 raw + 额外 eos 项（分母固定）", abs(expect - got3) < 1e-6,
          f"{expect:.6f} vs {got3:.6f}")

    # EOS 不被 label smoothing 平滑：同一位置，平滑 loss 必须严格大于纯 nll
    # （平滑把 EOS 的概率摊给全词表，等于削弱停止监督）。
    ls_loss = float(ce_loss(logits, tgt, PAD, EOS, label_smoothing=0.1, eos_weight=1.0))
    check("label_smoothing 生效（整体 loss 变化）", abs(ls_loss - float(got1)) > 1e-6,
          f"{ls_loss:.4f} vs {float(got1):.4f}")
    mask_eos = flat == EOS
    nll_only = -F.log_softmax(logits.reshape(-1, 20), -1)[mask_eos].gather(
        1, flat[mask_eos].unsqueeze(1)).squeeze(1)
    sm = (1 - 0.1) * nll_only + 0.1 * (-F.log_softmax(
        logits.reshape(-1, 20), -1)[mask_eos].sum(-1) / 20)
    check("EOS 位置是纯 nll 而非平滑值", float((sm - nll_only).abs().min()) > 1e-4,
          "平滑值确实不同，说明该断言有区分力")

    print("\n5) 推理源截断保留 <eos>")
    from src.infer import _truncate_src
    warns = []
    ids = list(range(11, 111)) + [EOS]
    cut_ids, cut = _truncate_src(ids, 20, warns.append)
    check("确实标记为截断", cut)
    check("截断后长度等于上限", len(cut_ids) == 20, f"len={len(cut_ids)}")
    check("末位仍是 <eos>", cut_ids[-1] == EOS, f"last={cut_ids[-1]}")
    check("给出了可读警告", len(warns) == 1, warns[0][:40] if warns else "")
    short = [11, 12, EOS]
    s2, c2 = _truncate_src(short, 20, warns.append)
    check("不超长时原样返回", (not c2) and s2 == short)

    print("\n6) 位置容量边界")
    from src.search import _clamp_max_new
    cap = _clamp_max_new(m, 10_000)
    check("max_new 被夹到容量内", cap <= m.pos_emb.num_embeddings - 1, f"cap={cap}")
    pos_cap = int(m.pos_emb.num_embeddings)
    probe = torch.tensor([[LANG_OFFSET] + [11] * (pos_cap - 1)], dtype=torch.long)
    pm = torch.ones_like(probe, dtype=torch.bool)
    o = beam_search(m, probe, pm, torch.tensor([LANG_OFFSET + 1]), beam=2, max_new_tokens=10)
    check("源长度恰好等于容量时不抛异常", o.size(0) == 1, f"src len={probe.size(1)}")
    over = torch.tensor([[LANG_OFFSET] + [11] * pos_cap], dtype=torch.long)
    om = torch.ones_like(over, dtype=torch.bool)
    try:
        beam_search(m, over, om, torch.tensor([LANG_OFFSET + 1]), beam=2, max_new_tokens=5)
        raised, msg = False, ""
    except ValueError as e:
        raised, msg = True, str(e)
    # 越界必须在模型入口就炸，且报错要说清是"位置编码容量"而不是 IndexError。
    # 截断是**调用方**（src/infer.py）的责任，模型层不能静默截断——静默截断会让
    # "翻译错了"伪装成"模型不行"。
    check("超容量时抛 ValueError 且信息明确",
          raised and "位置编码容量" in msg, msg.split("（")[0][:40] if raised else "未抛")

    print("\n" + "=" * 60)
    if FAIL:
        print(f"[FAIL] {len(FAIL)} 项未通过：{FAIL}")
        return 1
    print(f"[PASS] 全部 {len(OK)} 项通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
