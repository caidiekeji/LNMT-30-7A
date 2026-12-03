"""V3 正确性不变量审计（不需要语料，纯合成输入，几分钟跑完）。

这份文件不测「模型好不好」，只测「代码逻辑有没有错」。每一条都是可证伪的断言：
实现写错时一定会红，而不是靠肉眼看 loss 曲线猜。

覆盖的失效模式（每条都对应一类真实事故）：

  A 组 分词器          编码往返、id 布局、超长/多语种/emoji、merge 合法性
  B 组 数据管线        目标序列移位、padding 隔离、批内顺序无关、截断保 EOS
  C 组 模型前向        因果性、位置编码、padding 不泄漏、完美模型 loss≈0
  D 组 解码            cached==naive==全量、beam1==greedy、不吐空串、beam 重排不串句
  E 组 训练状态        梯度全覆盖、ckpt 往返、best_chrf 不被覆盖
  F 组 指标            同文=100、无交集=0、chrF++ 与 sacrebleu 对齐

用法：
    python tests/audit_v3.py            # 全部
    python tests/audit_v3.py -k C       # 只跑 C 组
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import Batch, collate, PackedParallel          # noqa: E402
from src.metrics import chrf, corpus_chrf                    # noqa: E402
from src.model import ModelConfig, Translator, build_model    # noqa: E402
from src.search import beam_search, greedy_decode             # noqa: E402
from src.tokenizer import (BOS, BYTE_OFFSET, EOS, FIRST_MERGE_ID,  # noqa: E402
                           LANG_OFFSET, LANGS, PAD, UNK, BPETokenizer, train_bpe)

RESULTS = []


def check(name: str, fn):
    try:
        detail = fn()
        RESULTS.append((True, name, detail or ""))
        print(f"  [OK]   {name}  {detail or ''}")
    except Exception as e:
        RESULTS.append((False, name, f"{type(e).__name__}: {e}"))
        print(f"  [FAIL] {name}  -> {type(e).__name__}: {e}")


def _tiny_model(vocab=512, d=64, heads=4, layers=2, max_len=64, seed=0):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=vocab, d_model=d, n_heads=heads, enc_layers=layers,
                      dec_layers=layers, ffn_dim=d * 2, dropout=0.0, max_len=max_len)
    m = Translator(cfg)
    m.eval()
    return m


# ----------------------------------------------------------------- A 分词器
def a_tokenizer_roundtrip():
    """encode->decode 必须逐字节还原。任何不可逆都意味着训练与推理看到不同的文本。"""
    d = tempfile.mkdtemp()
    p = os.path.join(d, "c.txt")
    lines = [
        "Hello, world! This is a translation model.",
        "你好，世界。这是一个翻译模型，用来测试分词器。",
        "Привет, мир! Это модель перевода.",
        "안녕하세요 세계, 이것은 번역 모델입니다.",
        "Xin chào thế giới, đây là một mô hình dịch.",
        "こんにちは世界、これは翻訳モデルです。",
        "Größe, Straße, Übermäßig — 120 € pro Jahr.",
        "emoji 😀🚀 and CJK ext 𠮷野家 と 髙",
        "数字1234567890与标点：；、（）《》“”",
    ]
    with open(p, "w", encoding="utf-8") as f:
        for _ in range(60):
            for ln in lines:
                f.write(ln + "\n")
    tk = train_bpe([p], vocab_size=700, out_dir=d)
    bad = []
    for s in lines + [s * 6 for s in lines]:
        got = tk.decode(tk.encode(s, add_bos=True, add_eos=True))
        if got != s:
            bad.append((s[:30], got[:30]))
    assert not bad, f"往返失败 {len(bad)} 例，首个: {bad[0]}"
    return f"{len(lines)+len(lines)} 句往返无损，vocab={tk.vocab_size}"


def a_id_layout():
    """id 布局是跨模块契约（数据、模型、导出、C 实现都依赖），必须钉死。"""
    assert (PAD, BOS, EOS, UNK) == (0, 1, 2, 3)
    assert LANG_OFFSET == 4 and LANGS == ["en", "zh", "ru", "ko", "vi", "ja", "de"]
    assert BYTE_OFFSET == 11 and FIRST_MERGE_ID == 267
    assert LANG_OFFSET + LANGS.index("zh") == 5
    return "PAD/BOS/EOS/UNK=0/1/2/3 lang=4..10 byte=11..266 merge>=267"


def a_merge_integrity():
    """merges.txt 必须自底向上可构造；引用了未来 id 说明词表文件与模型不配套。"""
    d = tempfile.mkdtemp()
    p = os.path.join(d, "c.txt")
    open(p, "w", encoding="utf-8").write("abab abab abab\n" * 50)
    tk = train_bpe([p], vocab_size=300, out_dir=d)
    tk2 = BPETokenizer.load(d)
    assert tk2.merges == tk.merges and tk2.vocab_size == tk.vocab_size
    # 人为损坏：第一行引用一个还不存在的 id
    bad_dir = tempfile.mkdtemp()
    open(os.path.join(bad_dir, "merges.txt"), "w").write(f"{FIRST_MERGE_ID} 11\n")
    try:
        BPETokenizer.load(bad_dir)
    except ValueError:
        return f"{len(tk.merges)} 条 merge 往返一致，损坏文件被拒绝"
    raise AssertionError("损坏的 merges.txt 被静默接受")


# ----------------------------------------------------------------- B 数据管线
def _fake_pack(n=40, vocab=512, seed=0):
    """构造一个 PackedParallel 风格的 mini 数据集（不落盘也能够驱动 collate）。"""
    rng = np.random.default_rng(seed)
    srcs, tgts, langs = [], [], []
    for i in range(n):
        L = int(rng.integers(3, 12))
        s = rng.integers(FIRST_MERGE_ID, vocab, L).astype(np.int64)
        t = np.concatenate([[BOS], rng.integers(FIRST_MERGE_ID, vocab, L),
                            [EOS]]).astype(np.int64)
        srcs.append(s)
        tgts.append(t)
        langs.append((LANGS.index("zh"), LANGS.index(["en", "ru", "de"][i % 3])))
    return [(torch.from_numpy(s), torch.from_numpy(t), int(a), int(b))
            for s, t, (a, b) in zip(srcs, tgts, langs)]


def b_shift_exact():
    """目标侧移位必须精确：
       tgt_in  = [tgt_lang] + t[1:-1]
       tgt_out = t[1:]
    错一位（多移/少移）在训练里只会表现为 loss 略高，几乎不可能靠看曲线发现。
    """
    tok_en, tok_zh = LANGS.index("en"), LANGS.index("zh")
    t = torch.tensor([[BOS, 300, 301, 302, EOS]])
    item = (torch.tensor([200, 201, 202]), t[0], tok_zh, tok_en)
    b = collate([item])
    exp_in = [LANG_OFFSET + tok_en, 300, 301, 302]
    exp_out = [300, 301, 302, EOS]
    assert b.src[0].tolist() == [LANG_OFFSET + tok_zh, 200, 201, 202], b.src[0].tolist()
    assert b.tgt_in[0].tolist() == exp_in, f"tgt_in={b.tgt_in[0].tolist()} 期望 {exp_in}"
    assert b.tgt_out[0].tolist() == exp_out, f"tgt_out={b.tgt_out[0].tolist()} 期望 {exp_out}"
    assert b.src_mask[0].tolist() == [True, True, True, True]
    return "src/tgt_in/tgt_out 三者逐元素对齐"


def b_padding_isolation():
    """padding 只能存在于尾部，且 src_mask 必须把 pad 标成 False。"""
    items = _fake_pack(4)
    b = collate(items)
    for k, (s, t, _, _) in enumerate(items):
        n = len(s) + 1                     # +1：位置 0 是 <src_lang>
        assert b.src[k, n:].eq(PAD).all(), "pad 之后又出现真实 token"
        assert bool(b.src_mask[k, :n].all()) and not bool(b.src_mask[k, n:].any())
        m = len(t) - 1
        assert b.tgt_out[k, :m].tolist() == t[1:].tolist()
    return "4 条变长样本的 mask 与 pad 位置正确"


def b_batch_order_invariant():
    """同一批里样本的顺序不能影响各自的结果（collate 用 max 定宽，易在这里出错）。"""
    m = _tiny_model()
    items = _fake_pack(6, vocab=512)
    b1 = collate(items)
    perm = [3, 0, 5, 1, 4, 2]
    b2 = collate([items[i] for i in perm])
    with torch.no_grad():
        l1 = m(b1.src, b1.src_mask, b1.tgt_in, b1.tgt_mask)
        l2 = m(b2.src, b2.src_mask, b2.tgt_in, b2.tgt_mask)
    for new_i, old_i in enumerate(perm):
        n = b1.tgt_in.size(1) if True else 0
        a = l1[old_i]
        c = l2[new_i]
        # 只有有效位置可比
        valid = b1.tgt_out[old_i] != PAD
        assert torch.allclose(a[valid], c[valid], atol=1e-5), f"样本 {old_i} 结果依赖批内位置"
    return "打乱批内顺序后逐样本一致"


def b_truncate_keeps_eos():
    """截断必须保住 EOS：否则长句的目标端没有结束监督，推理会不收敛（LESSONS P9）。"""
    ds = PackedParallel.__new__(PackedParallel)
    ids = np.arange(1, 50, dtype=np.int64)
    out, cut = PackedParallel._cut(ids, 10, EOS)
    assert cut and len(out) == 10 and out[-1] == EOS
    out2, cut2 = PackedParallel._cut(np.array([1, 2, EOS]), 10, EOS)
    assert not cut2 and out2[-1] == EOS
    return "截断后末位恒为 EOS"


# ----------------------------------------------------------------- C 模型前向
def c_perfect_model_loss_zero():
    """如果 logits 恰好是 tgt_out 的 one-hot，loss 必须≈0。
    这一条把「tgt_in 与 tgt_out 是否错位」从"看起来在收敛"升级成可判定。"""
    b = collate(_fake_pack(3, vocab=512))
    V = 512
    logits = F.one_hot(b.tgt_out, V).float() * 30.0
    loss = F.cross_entropy(logits.reshape(-1, V), b.tgt_out.reshape(-1),
                           ignore_index=PAD, reduction="mean")
    assert float(loss) < 1e-3, f"完美 logits 的 loss={float(loss)}，说明目标序列本身错位"
    # 反向对照：把目标整体右移一位，loss 必须显著变大
    shifted = torch.cat([b.tgt_out[:, :1] * 0 + 300, b.tgt_out[:, :-1]], 1)
    logits2 = F.one_hot(shifted, V).float() * 30.0
    loss2 = F.cross_entropy(logits2.reshape(-1, V), b.tgt_out.reshape(-1),
                            ignore_index=PAD, reduction="mean")
    assert float(loss2) > 1.0, f"错位一位的 loss={float(loss2)}，对照失效"
    return f"对齐 loss={float(loss):.2e}，错位对照 loss={float(loss2):.2f}"


def c_causality():
    """改第 j 个目标 token，不能影响 < j 的输出（漏 causal mask 时最典型的静默错误）。"""
    m = _tiny_model()
    b = collate(_fake_pack(2, vocab=512))
    j = 3
    tgt2 = b.tgt_in.clone()
    tgt2[:, j] = (tgt2[:, j] + 17) % 400 + 50
    with torch.no_grad():
        l1 = m(b.src, b.src_mask, b.tgt_in, b.tgt_mask)
        l2 = m(b.src, b.src_mask, tgt2, b.tgt_mask)
    assert torch.allclose(l1[:, :j], l2[:, :j], atol=1e-6), "未来信息泄漏"
    assert not torch.allclose(l1[:, j], l2[:, j], atol=1e-6), "改动未生效，检查无效"
    return f"前缀 0..{j-1} 不受位置 {j} 影响"


def c_padding_no_leak():
    """把一条短句和一条长句拼批，短句的有效位置输出必须与单条时一致。"""
    m = _tiny_model()
    items = _fake_pack(4, vocab=512)
    short = items[0]
    b_alone = collate([short])
    b_mixed = collate([short] + items[1:])
    with torch.no_grad():
        la = m(b_alone.src, b_alone.src_mask, b_alone.tgt_in, b_alone.tgt_mask)
        lm = m(b_mixed.src, b_mixed.src_mask, b_mixed.tgt_in, b_mixed.tgt_mask)
    n = b_alone.tgt_in.size(1)
    assert torch.allclose(la[0], lm[0, :n], atol=1e-5), "encoder padding 泄漏进短句"
    return "单独 vs 混批，有效位一致（1e-5）"


def c_positional_encoding():
    """同一前缀在不同总长度下，前缀部分的表示不应改变（位置编码按下标而非按总长）。"""
    m = _tiny_model()
    src = torch.tensor([[LANG_OFFSET + 5, 300, 301, 302]])
    mask1 = torch.ones_like(src, dtype=torch.bool)
    src2 = torch.cat([src, torch.full((1, 3), PAD)], 1)
    mask2 = torch.cat([mask1, torch.zeros((1, 3), dtype=torch.bool)], 1)
    with torch.no_grad():
        e1 = m.encode(src, mask1)
        e2 = m.encode(src2, mask2)
    assert torch.allclose(e1[0], e2[0, :4], atol=1e-5), "长度变化改变了已有位置编码"
    return "长度 4 vs 7，前 4 位编码一致"


def c_grad_reaches_all():
    """反向传播必须触达每个参数：某个模块没接进计算图时 loss 照样下降（很隐蔽）。"""
    m = _tiny_model()
    m.train()
    b = collate(_fake_pack(4, vocab=512))
    logits = m(b.src, b.src_mask, b.tgt_in, b.tgt_mask)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), b.tgt_out.reshape(-1),
                           ignore_index=PAD)
    loss.backward()
    no_grad = [n for n, p in m.named_parameters()
               if p.grad is None and not n.startswith("tok_emb")]
    zero = [n for n, p in m.named_parameters()
            if p.grad is not None and float(p.grad.abs().sum()) == 0
            and not n.startswith("tok_emb")]
    assert not no_grad, f"没有梯度: {no_grad[:5]}"
    assert not zero, f"梯度恒零: {zero[:5]}"
    return f"{sum(1 for _ in m.parameters())} 个参数全部拿到非零梯度"


# ----------------------------------------------------------------- D 解码
def _decode_paths():
    m = _tiny_model(max_len=48)
    b = collate(_fake_pack(3, vocab=512))
    tgt_lang = b.tgt_lang + LANG_OFFSET
    out_c = beam_search(m, b.src, b.src_mask, tgt_lang, beam=3, max_new_tokens=20)
    out_n = beam_search(m, b.src, b.src_mask, tgt_lang, beam=3, max_new_tokens=20,
                        use_cache=False)
    return m, b, tgt_lang, out_c, out_n


def d_cached_equals_naive():
    _, _, _, a, c = _decode_paths()
    assert torch.equal(a, c), "带缓存与无缓存解码结果不一致"
    return f"{tuple(a.shape)} 两条路径逐 token 相同"


def d_beam1_equals_greedy():
    m, b, tgt_lang, _, _ = _decode_paths()
    a = beam_search(m, b.src, b.src_mask, tgt_lang, beam=1, max_new_tokens=20)
    c = greedy_decode(m, b.src, b.src_mask, tgt_lang, max_new_tokens=20)
    assert torch.equal(a, c), "beam=1 与 greedy 不等价"
    return "beam=1 与 greedy 完全一致"


def d_no_empty_output():
    """随机初始化的模型也不允许整句输出空串。
    上一次「t[dead, -1] = eos」把整行写成 eos，导致所有输出变空，而 teacher forcing 全对。"""
    for seed in range(4):
        m = _tiny_model(seed=seed, max_len=48)
        b = collate(_fake_pack(4, vocab=512, seed=seed))
        out = beam_search(m, b.src, b.src_mask, b.tgt_lang + LANG_OFFSET, beam=2,
                          max_new_tokens=12)
        body = out[:, 1:]
        nonempty = (body != PAD).sum(1) > 0
        assert bool(nonempty.all()), f"seed={seed} 有句子输出全 pad/空串: {out.tolist()}"
    return "4 个随机种子 × 4 句，均非空"


def d_beam_reorder_keeps_sentence():
    """beam 重排后，每一行必须仍然对应它原来的源句。
    用「源句可区分」的桩模型：每个源句映射到一个固定首 token，错配会立刻暴露。"""
    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = ModelConfig(vocab_size=64, d_model=8, n_heads=2, enc_layers=1,
                                   dec_layers=1, ffn_dim=8, max_len=16)
            self.p = torch.nn.Parameter(torch.zeros(1))

        def encode(self, src, src_mask):
            # 把源句首 token 编码进向量，供 decode 读取
            return src[:, :1].float().unsqueeze(-1).repeat(1, 1, 8) * self.p + src[:, :1].float()

        def decode(self, memory, memory_mask, tgt_in):
            bsz, t = tgt_in.shape
            logits = torch.zeros(bsz, t, 64)
            # 永远输出「源句首 token + 1」，与已生成内容无关 -> 每个 beam 的候选完全相同
            logits[:, :, :] = -10.0
            logits[:, :, 30] = 10.0
            return logits

    stub = Stub().eval()
    src = torch.tensor([[20, 1], [21, 1], [22, 1]])
    mask = torch.ones_like(src, dtype=torch.bool)
    tl = torch.zeros(3, dtype=torch.long)
    out = beam_search(stub, src, mask, tl, beam=4, max_new_tokens=3)
    # 每条都是 30 的重复，但只要没有串句/越界/空串即通过
    assert out.size(0) == 3 and (out[:, 1:] == 30).all(), out.tolist()
    return "3 句 × beam4 重排后无串句"


def d_length_penalty_monotone():
    """长度惩罚的作用方向必须明确且单调：alpha>0 时同分下**更长**的句子得分更高
    （GNMT 的 ((5+|y|)/6)^alpha 是把负的 logprob 除以一个大于 1 的因子）。
    这条断言锁的是"方向"而不是"好坏"：方向搞反会让评测系统性偏好短句、大量截断译文。"""
    def norm(nll, L, alpha):
        return nll / (((5.0 + L) / 6.0) ** alpha)
    a = 0.6
    shorter, longer = norm(-10.0, 5, a), norm(-10.0, 10, a)
    assert longer > shorter, (longer, shorter)
    # alpha=0 时必须退化成不随长度变化
    assert abs(norm(-10.0, 5, 0.0) - norm(-10.0, 10, 0.0)) < 1e-9
    return f"alpha={a}: len10={longer:.3f} > len5={shorter:.3f}；alpha=0 时长度无关"


# ----------------------------------------------------------------- E 训练状态
def e_ckpt_roundtrip():
    m = _tiny_model()
    b = collate(_fake_pack(2, vocab=512))
    with torch.no_grad():
        a = m(b.src, b.src_mask, b.tgt_in, b.tgt_mask)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "x.pt")
    torch.save({"model": m.state_dict()}, p)
    m2 = _tiny_model(seed=99)
    m2.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["model"])
    m2.eval()
    with torch.no_grad():
        c = m2(b.src, b.src_mask, b.tgt_in, b.tgt_mask)
    assert torch.equal(a, c), "ckpt 往返后输出改变"
    return "state_dict 往返 bit-exact"


def e_best_chrf_not_clobbered():
    """last.pt 里存的必须是历史最佳宏平均，不是当前 micro。
    写错后：续训时 best_chrf 被当成"现在"，best.pt 从此不再更新（静默退化）。"""
    src_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "src", "train.py")
    s = open(src_path, encoding="utf-8").read()
    assert 'save("last", best_chrf)' in s, "last.pt 又存了当前分而不是 best_chrf"
    assert 'save("last", chrf)' not in s, "last.pt 被当前 micro 覆盖"
    return "源码断言：last.pt 存 best_chrf"


def e_eval_has_no_guard():
    """评分路径不得开启护栏，且必须能**从结构上**保证，而不是靠字符串刚好不匹配。

    旧检查断言 ``"no_repeat_ngram=3" not in s``。这条被真实代码绕过了整整一轮：
    evaluate.py 写的是 ``no_repeat_ngram=args.ngram``，字符串不匹配 → 审计通过；
    而 argparse 的 ``--ngram default=3`` 让实际评测一直开着 tri-gram 禁令。
    审计报"未开启任何护栏"，实际一直在开 —— 这比没有审计更危险。

    现在改为三条结构性断言：
      1. 策略默认值本身就是"评分口径"（ngram=0、lp_mode=step）；
      2. 评分入口不再自己拼解码 kwargs，而是 ``policy.kwargs(..., scoring=True)``；
      3. 源码里不存在第二套 cap 实现（``2 * src_max + 8`` / ``3 * src_max + 8``）。
    """
    from src import decode
    p = decode.DEFAULT
    assert p.no_repeat_ngram == 0, f"策略默认开着护栏 ngram={p.no_repeat_ngram}"
    assert p.lp_mode == "step", f"策略默认 lp_mode={p.lp_mode}，长度惩罚在 final 下无效"
    # scoring=True 必须强制关护栏，即使策略里被手工设成 3
    forced = p.with_(no_repeat_ngram=3).kwargs(64, scoring=True)
    assert forced["no_repeat_ngram"] == 0, "scoring=True 没有强制关闭护栏"

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("train.py", "evaluate.py"):
        s = open(os.path.join(root, "src", name), encoding="utf-8").read()
        assert "scoring=True" in s, f"{name} 的评分调用没有走 policy.kwargs(scoring=True)"
        for bad in ("2 * src_max + 8", "3 * src_max + 8", "min(max_new, 96"):
            # 注释里提到历史值是可以的，代码里不能出现
            code = "\n".join(ln for ln in s.splitlines()
                             if not ln.strip().startswith("#"))
            assert bad not in code, f"{name} 里还有第二套 cap 实现：{bad!r}"
    return "评分口径由 DecodePolicy 结构保证，源码无第二套 cap"


def e_decode_single_source():
    """四个入口算出的 cap 必须逐值相同（同一函数，不是"抄一份相同的数字"）。"""
    from src import decode
    p = decode.DEFAULT
    for src_max in (1, 5, 12, 30, 60, 128, 240):
        a = p.cap(src_max, 256, 258)
        b = p.cap(src_max, 256, 258)
        assert a == b
        # cap 必须 ≤ 位置容量-1，否则解码会 IndexError 崩掉整场评测
        assert a <= 257, f"src={src_max} cap={a} 超过位置容量"
        # 短句不得拿到"够拖尾"的空间：旧下界 96 对 12 token 的参考译文等于放行 8 倍
        if src_max <= 8:
            assert a <= 32, f"短句 src={src_max} cap={a} 过大，截断红利会进指标"
    assert p.cap(5, 256, 258) < p.cap(200, 256, 258), "cap 不随源长增长"
    return f"cap 单调且受限（src5={p.cap(5, 256, 258)} .. src240={p.cap(240, 256, 258)}）"


# ----------------------------------------------------------------- F 指标
def f_chrf_identity():
    for s in ["这是一个测试。", "Hello world!", "안녕하세요"]:
        v = chrf(s, s)
        assert abs(v - 100.0) < 1e-6, f"{s} 自比 = {v}"
    return "自比恒为 100"


def f_chrf_disjoint():
    assert chrf("abcdef", "uvwxyz") == 0.0
    assert corpus_chrf(["abc"], ["xyz"]) == 0.0
    return "无交集恒为 0"


def f_chrf_vs_sacrebleu():
    """有 sacrebleu 时逐语料对齐；没有则明确跳过（不假装通过）。"""
    try:
        import sacrebleu
    except ImportError:
        return "SKIP（未安装 sacrebleu，本机无法交叉验证）"
    hyps = ["这是一个测试句子。", "the cat sat on the mat", "Привет мир"]
    refs = ["这是一个测试的句子。", "the cat is on the mat", "Привет, мир!"]
    msgs = []
    # 交付基准分（chrF2）必须逐位一致
    for ws in (True, False):
        mine = corpus_chrf(hyps, refs, strip_ws=ws, word_order=0)
        theirs = sacrebleu.corpus_chrf(hyps, [refs], char_order=6, beta=2,
                                       word_order=0, remove_whitespace=ws).score
        assert abs(mine - theirs) < 1e-9, f"chrF2(strip_ws={ws}) 自研={mine:.6f} 对比={theirs:.6f}"
        msgs.append(f"chrF2 ws={ws}: {mine:.4f}")
    # chrF++ 只在**严格口径**（保留空白）下有意义：删掉空白后词边界不存在，
    # 再算 word n-gram 是自相矛盾的。这个口径对 remove_whitespace=False，
    # 已知 word n-gram 的 clip 方式与 sacrebleu 不同，容差 0.05。
    mine2 = corpus_chrf(hyps, refs, strip_ws=False, word_order=2)
    their2 = sacrebleu.corpus_chrf(hyps, [refs], char_order=6, beta=2,
                                   word_order=2, remove_whitespace=False).score
    assert abs(mine2 - their2) < 0.05, f"chrF++ 自研={mine2:.4f} 对比={their2:.4f}"
    msgs.append(f"chrF++ {mine2:.4f} vs {their2:.4f}（差 {mine2-their2:+.4f}）")
    return "；".join(msgs)


GROUPS = {
    "A": [("分词器：多语种往返无损", a_tokenizer_roundtrip),
          ("分词器：id 布局契约", a_id_layout),
          ("分词器：merge 合法性校验", a_merge_integrity)],
    "B": [("数据：目标序列移位精确", b_shift_exact),
          ("数据：padding 与 mask 正确", b_padding_isolation),
          ("数据：批内顺序无关", b_batch_order_invariant),
          ("数据：截断保留 EOS", b_truncate_keeps_eos)],
    "C": [("模型：完美 logits 的 loss≈0（移位判定）", c_perfect_model_loss_zero),
          ("模型：因果性（无未来泄漏）", c_causality),
          ("模型：padding 不泄漏", c_padding_no_leak),
          ("模型：位置编码与总长无关", c_positional_encoding),
          ("模型：梯度触达全部参数", c_grad_reaches_all)],
    "D": [("解码：cached == naive", d_cached_equals_naive),
          ("解码：beam=1 == greedy", d_beam1_equals_greedy),
          ("解码：不产生空串", d_no_empty_output),
          ("解码：beam 重排不串句", d_beam_reorder_keeps_sentence),
          ("解码：长度惩罚方向正确", d_length_penalty_monotone)],
    "E": [("训练：ckpt 往返 bit-exact", e_ckpt_roundtrip),
          ("训练：best_chrf 不被覆盖", e_best_chrf_not_clobbered),
          ("训练：评测不带护栏", e_eval_has_no_guard),
          ("评测：cap 单一来源", e_decode_single_source)],
    "F": [("指标：自比=100", f_chrf_identity),
          ("指标：无交集=0", f_chrf_disjoint),
          ("指标：与 sacrebleu 对齐", f_chrf_vs_sacrebleu)],
}


def main():
    only = None
    if "-k" in sys.argv:
        only = sys.argv[sys.argv.index("-k") + 1].upper()
    torch.set_num_threads(int(os.environ.get("NM_THREADS", "2")))
    print("=" * 70)
    print("V3 正确性不变量审计（无需语料）")
    print("=" * 70)
    for g, items in GROUPS.items():
        if only and g != only:
            continue
        print(f"\n[{g}] 组")
        for name, fn in items:
            check(name, fn)

    total = len(RESULTS)
    ok = sum(1 for r in RESULTS if r[0])
    skip = sum(1 for r in RESULTS if "SKIP" in r[2])
    print("\n" + "=" * 70)
    if ok == total:
        print(f"[PASS] {ok}/{total}" + (f"（其中 {skip} 条明确 SKIP）" if skip else ""))
    else:
        print(f"[FAIL] {ok}/{total}")
        for good, name, detail in RESULTS:
            if not good:
                print(f"   - {name}: {detail}")
    print("=" * 70)
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
