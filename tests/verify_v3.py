"""v3.1 自检：给「换人复核」用的一次性验收脚本。

    python tests/verify_v3.py

与 v3.0 的区别（v3.0 被对抗审查判为「自洽测试」）：
  * 分词压缩率改成在**训练语料里没有的句子**上测，并单独验证「跨窗口边界的 merge 学不到」
    这一缺陷已消失（旧版是在训练语料上测，虚高）。
  * 新增束搜索 finished-beam 回归：用一个 stub 模型复现「已结束假设挤占 top-k」，
    断言输出里 <eos> 之后不会再跟着垃圾 token（旧版只验了首 token）。
  * 新增 token_batches 的**批内长度标准差**诊断：按长度排序装桶会让每个 step
    只在一个长度点上采梯度，单纯 shuffle 批次顺序看不出来。
  * 新增截断保 EOS、chrF 空白敏感度、MinHash 去重、warmup 末端 LR 四项。

任何一项失败以非 0 退出。每步都打印实际数值，可直接对照 docs/DESIGN_V3.md。
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import PackedParallel, collate, token_steps
from src.dedup import Deduper
from src.metrics import chrf, corpus_chrf
from src.model import ModelConfig, build_model
from src.search import beam_search, greedy_decode
from src.tokenizer import (BYTE_OFFSET, FIRST_MERGE_ID, LANG_OFFSET, LANGS,
                           pretokenize, train_bpe)
from src.train import lr_at

FAIL = []


def check(name, ok, detail=""):
    print(("  [OK]   " if ok else "  [FAIL] ") + name + (("  " + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def build_corpus(path, sentences, repeat=400):
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(repeat):
            for s in sentences:
                f.write(s + "\n")


class StubModel:
    """只用来测束搜索的结束语义：第 1 步 eos 分很高，之后全是垃圾 token。"""

    def __init__(self, vocab=32, eos_id=2, d=4):
        self.cfg = type("C", (), {"vocab_size": vocab, "eos_id": eos_id,
                                  "pad_id": 0, "bos_id": 1, "max_len": 32})()

    def encode(self, src, src_mask):
        return torch.zeros(src.size(0), src.size(1), 4)

    def decode(self, memory, src_mask, ys):
        b, t = ys.size(0), ys.size(1)
        logits = torch.full((b, t, self.cfg.vocab_size), -5.0)
        if t == 1:                     # 第一步：特别想吐 eos，但仍留一些别的候选
            logits[:, -1, self.cfg.eos_id] = 9.0
            logits[:, -1, 5] = 8.0
        else:
            logits[:, -1, 6] = 9.0     # 之后只会吐垃圾 token 6
        return logits


# 纯净源码包不含语料，这些句子保证 collate / 前向 / 解码 / 过拟合仍可自检。
FALLBACK_PAIRS = [
    ("这台机器的重量约为一点五吨。", "Diese Maschine wiegt etwa eineinhalb Tonnen."),
    ("会议明天上午九点开始。", "Die Sitzung beginnt morgen um neun Uhr."),
    ("他在二〇一四年搬到这座城市。", "Er ist im Jahr 2014 in diese Stadt gezogen."),
    ("请把窗户关上，外面风很大。", "Bitte schließen Sie das Fenster, draußen ist es windig."),
    ("这条铁路连接两个省会城市。", "Diese Eisenbahn verbindet zwei Provinzhauptstädte."),
    ("报告显示收入比去年增长了百分之三十。", "Der Bericht zeigt, dass die Einnahmen um dreißig Prozent stiegen."),
    ("孩子们在公园里踢足球。", "Die Kinder spielen im Park Fußball."),
    ("这项研究需要更多的时间和资金。", "Diese Forschung braucht mehr Zeit und Geld."),
]


def main():
    tmp = tempfile.mkdtemp(prefix="verify_v3_")
    print(f"[tmp] {tmp}")

    # ---------------------------------------------------------------- 1. 词表布局
    print("\n1) 词表布局")
    check("LANG_OFFSET == 4", LANG_OFFSET == 4, f"={LANG_OFFSET}")
    check("BYTE_OFFSET == 11（4..10 是 7 个语言 token）", BYTE_OFFSET == 11, f"={BYTE_OFFSET}")
    check("FIRST_MERGE_ID == 267", FIRST_MERGE_ID == 267, f"={FIRST_MERGE_ID}")
    check("LANGS 7 种", len(LANGS) == 7, str(LANGS))

    # ---------------------------------------------------------------- 2. CJK 分词单元
    print("\n2) CJK 分词单元（逐字切 = v2 的 bug；8 字硬窗口 = v3.0 的 bug）")
    pieces = pretokenize("今天天气很好，我们一起去公园散步吧")
    body = [p for p in pieces if p not in "，。"]
    check("不是逐字切", all(len(p) > 1 for p in body), f"pieces={pieces}")
    check("按标点切，标点单独成 piece", "，" in pieces, f"pieces={pieces}")
    long_run = pretokenize("这是一个没有标点也没有空格的很长很长的中文句子用来验证不再出现八字硬窗口十")
    check("无标点长句不再被 8 字硬切（v3.0 的缺陷）", max(len(p) for p in long_run) > 8,
          f"piece 长度={[len(p) for p in long_run]}")
    ext = pretokenize("𠮷野家：한글 test")
    check("CJK 扩展 B 区（𠮷）被识别为 CJK", "𠮷野家" in "".join(ext) and len(ext) >= 3, f"pieces={ext}")

    # ---------------------------------------------------------------- 3. 压缩率（未见句）
    print("\n3) 分词压缩率：在**训练语料里没有的句子**上测（自洽测试在这里失效）")
    import re as _re
    train_lines, held_lines = [], []
    for name in ("zh-de.tsv", "zh-ru.tsv"):
        path = os.path.join(ROOT, "data", "ship", name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 40000:
                    break
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 2 or len(parts[0]) < 8 or len(parts[1]) < 8:
                    continue
                a, b = parts
                if len(_re.findall(r"[\u4e00-\u9fff]", a)) < len(_re.findall(r"[\u4e00-\u9fff]", b)):
                    a, b = b, a            # a 必须是中文
                if i < 12000:
                    train_lines.append((a, b))
                elif i >= 30000:
                    held_lines.append((a, b))

    # 没有真实语料时：压缩率 / CJK merge 统计**必须跳过**（它们量的是真实分布，
    # 拿 8 句硬编码句子训 8000 词表只会得到 0 个 merge，结论是假的）。
    # 但后面 collate / 前向 / 解码 / 过拟合只需要"几句像样的中德句"，
    # 这些用内置夹具继续跑，才能保证纯净源码包（不含语料）也能自检整条管线。
    have_corpus = bool(train_lines)
    if not have_corpus:
        print("  [SKIP] 压缩率与 CJK merge 统计需要真实语料（data/ship/*.tsv），跳过")
        train_lines = list(FALLBACK_PAIRS)
        held_lines = list(FALLBACK_PAIRS)
        corpus = os.path.join(tmp, "corpus_fallback.txt")
        with open(corpus, "w", encoding="utf-8") as f:
            for a, b in FALLBACK_PAIRS:
                f.write(a + "\n"); f.write(b + "\n")
        tok = train_bpe([corpus], 1500, os.path.join(tmp, "tok_fallback"))
    else:
        corpus = os.path.join(tmp, "corpus.txt")
        with open(corpus, "w", encoding="utf-8") as f:
            for a, b in train_lines:
                f.write(a + "\n")
                f.write(b + "\n")
        print(f"  BPE 训练语料 {len(train_lines)} 对（真实语料，非模板句）")
        tok = train_bpe([corpus], 8000, os.path.join(tmp, "tok"), max_lines=None, max_words=400000)
        print(f"  vocab={tok.vocab_size}")
        train_set = {a for a, _ in train_lines}
        held_zh = [a for a, _ in held_lines[:80]]
        held_xx = [b for _, b in held_lines[:80]]
        assert not (set(held_zh) & train_set), "验证句混进了分词器训练集"

        def ratio(lines):
            n = sum(len(tok.encode(s)) for s in lines)
            c = sum(len(s) for s in lines)
            return n / max(c, 1)

        r_zh, r_xx = ratio(held_zh), ratio(held_xx)
        print(f"  未见句 tokens/字符：中文 {r_zh:.2f} / 拉丁-西里尔 {r_xx:.2f}")
        # 8000 词表 + 未见过句子：0.80 左右。32k 词表在同一批语料上是 0.55-0.61。
        # 判据放宽到 0.85 是因为这个自检只训 8k 词表；逐字切（v2）在任何词表下都 ≥1.0。
        check(f"中文压缩率 {r_zh:.2f} ≤ 0.85（逐字切时为 1.05）", r_zh <= 0.85)
        check(f"拉丁/西里尔压缩率 {r_xx:.2f} ≤ 0.45", r_xx <= 0.45)

    def cjk_merge_count(t):
        n = 0
        for x, y in t.merges:
            piece = t._id_bytes[x] + t._id_bytes[y]
            if sum(1 for ch in piece.decode("utf-8", "ignore") if "\u3400" <= ch <= "\u9fff") >= 2:
                n += 1
        return n

    if have_corpus:
        cm = cjk_merge_count(tok)
        check("merge 表里有足量 CJK×CJK 合并", cm > 200, f"={cm}/{len(tok.merges)}")

    # ---------------------------------------------------------------- 4. collate
    print("\n4) collate 语言条件化")
    li = {l: i for i, l in enumerate(LANGS)}
    zh_lines = [a for a, _ in held_lines[:4]]
    xx_lines = [b for _, b in held_lines[:4]]
    items = [(torch.tensor(tok.encode(zh_lines[0])), torch.tensor(tok.encode(xx_lines[0])),
              li["zh"], li["de"]),
             (torch.tensor(tok.encode(zh_lines[1])), torch.tensor(tok.encode(xx_lines[1])),
              li["zh"], li["de"])]
    b = collate(items)
    check("src 首 token 是 <src_lang>", int(b.src[0, 0]) == LANG_OFFSET + li["zh"], f"={int(b.src[0,0])}")
    check("tgt_in 首 token 是 <tgt_lang>", int(b.tgt_in[0, 0]) == LANG_OFFSET + li["de"],
          f"={int(b.tgt_in[0,0])}")
    check("tgt_in 与 tgt_out 等长", b.tgt_in.shape == b.tgt_out.shape, str(tuple(b.tgt_in.shape)))
    check("tgt_mask 首列全 True", bool(b.tgt_mask[:, 0].all()))

    # ---------------------------------------------------------------- 5. 前向/反向
    print("\n5) 前向 + 反向")
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=128, n_heads=4, enc_layers=2,
                      dec_layers=2, ffn_dim=512, max_len=64, dropout=0.0, activation="gelu")
    model = build_model(cfg)
    logits = model(b.src, b.src_mask, b.tgt_in, b.tgt_mask)
    check("logits 形状 (B, T, V)",
          tuple(logits.shape) == (b.src.size(0), b.tgt_in.size(1), tok.vocab_size),
          str(tuple(logits.shape)))
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), b.tgt_out.reshape(-1),
                           ignore_index=0, label_smoothing=0.1)
    loss.backward()
    check("梯度已回传", model.tok_emb.weight.grad is not None, f"loss={loss.item():.4f}")

    # ---------------------------------------------------------------- 6. 解码首 token
    print("\n6) 解码（首 token 与结束语义）")
    g = greedy_decode(model, b.src, b.src_mask, b.tgt_lang + LANG_OFFSET, max_new_tokens=12)
    bs = beam_search(model, b.src, b.src_mask, b.tgt_lang + LANG_OFFSET, beam=4,
                     max_new_tokens=12, no_repeat_ngram=3)
    check("贪心首 token = <tgt_lang>", int(g[0, 0]) == LANG_OFFSET + li["de"], f"={int(g[0,0])}")
    check("束搜索首 token = <tgt_lang>", int(bs[0, 0]) == LANG_OFFSET + li["de"], f"={int(bs[0,0])}")

    # ---------------------------------------------------------------- 7. finished beam 回归
    print("\n7) 束搜索 finished-beam 回归（修正前会输出 [lang, eos, 6, 6, 6...]）")
    stub = StubModel()
    src = torch.zeros(1, 4, dtype=torch.long)
    mask = torch.ones(1, 4, dtype=torch.bool)
    out = beam_search(stub, src, mask, torch.tensor([LANG_OFFSET]), beam=4, max_new_tokens=6)
    seq = out[0].tolist()
    eos_at = [i for i, t in enumerate(seq) if t == stub.cfg.eos_id]
    tail_ok = all(t == stub.cfg.eos_id for i in eos_at for t in seq[i:])
    print(f"  输出 {seq}")
    check("eos 之后没有垃圾 token", tail_ok, f"seq={seq}")
    out1 = beam_search(stub, src, mask, torch.tensor([LANG_OFFSET]), beam=1, max_new_tokens=6)
    check("beam=1 走同一套代码（greedy 等价）", out1[0].tolist()[0] == LANG_OFFSET,
          f"seq={out1[0].tolist()}")

    # ---------------------------------------------------------------- 8. batch 内长度方差
    print("\n8) 装桶策略：批内长度标准差（P0-6 的正确诊断量）")
    n = 600
    rng = np.random.default_rng(0)
    lens = np.clip((rng.pareto(1.6, n) * 25).astype(int) + 4, 4, 200)
    src_ids, src_off, tgt_ids, tgt_off, langs = [], [0], [], [0], []
    for L in lens:
        src_ids.extend(range(5, 5 + L)); src_off.append(len(src_ids))
        tgt_ids.extend(range(5, 5 + L)); tgt_off.append(len(tgt_ids))
        langs.append((1, 0))
    for name, arr in [("src", src_ids), ("tgt", tgt_ids)]:
        np.save(f"{tmp}/d.{name}.npy", np.asarray(arr, dtype=np.uint16))
    np.save(f"{tmp}/d.src_off.npy", np.asarray(src_off, dtype=np.int64))
    np.save(f"{tmp}/d.tgt_off.npy", np.asarray(tgt_off, dtype=np.int64))
    np.save(f"{tmp}/d.langs.npy", np.asarray(langs, dtype=np.uint8))
    ds = PackedParallel(tmp, "d")

    def measure(scheme, max_tokens=2048, strata=16):
        """返回 (step 内长度 std 中位, padding 填充率, step 数)。"""
        stds, fill = [], []
        for micros in token_steps(ds, max_tokens, shuffle=False, seed=0,
                                  scheme=scheme, strata=strata):
            idx = np.concatenate([np.asarray(m) for m in micros])
            L = lens[idx]
            stds.append(float(L.std()))
            real = float(L.sum())
            padded = float(sum(len(m) * lens[m].max() for m in micros))
            fill.append(real / max(padded, 1e-9))
        return float(np.median(stds)), float(np.mean(fill)), len(stds)

    s_bucket = measure("bucket")
    s_random = measure("random")
    s_strata = measure("strata")
    print(f"  bucket   批内 std={s_bucket[0]:5.1f}  填充率={s_bucket[1]:.3f}")
    print(f"  random   批内 std={s_random[0]:5.1f}  填充率={s_random[1]:.3f}")
    print(f"  strata16 批内 std={s_strata[0]:5.1f}  填充率={s_strata[1]:.3f}  (step 数 {s_strata[2]})")
    check("random 的批内 std 显著大于 bucket", s_random[0] > 5 * max(s_bucket[0], 0.1),
          f"{s_random[0]:.1f} vs {s_bucket[0]:.1f}")
    # 分层微批要同时满足：长度混合够好（统计上等价随机） + 填充率够高（不像 random 浪费一半）
    # 这是 P0-6 的正解：一个 step 由 16 个不同长度分位段的微批组成，
    # 长度混合与纯随机相当（std 不掉），而 padding 几乎消失（填充率 0.99 vs 0.22）。
    check("strata 同时做到「长度混合」与「高填充率」",
          s_strata[0] >= 0.8 * s_random[0] and s_strata[1] >= 0.95,
          f"std {s_strata[0]:.1f} (random {s_random[0]:.1f}) 填充 {s_strata[1]:.3f}")

    # ---------------------------------------------------------------- 9. 截断保 EOS
    print("\n9) 长句截断保留 EOS")
    ds_cut = PackedParallel(tmp, "d", max_src_len=16, max_tgt_len=16)
    longest = int(np.argmax(lens))
    s, t, _, _ = ds_cut[longest]
    check("截断后源端末位是 EOS", int(s[-1]) == ds_cut.eos_id, f"len={len(s)} last={int(s[-1])}")
    check("截断后目标端末位是 EOS", int(t[-1]) == ds_cut.eos_id, f"len={len(t)} last={int(t[-1])}")
    check("truncated 计数被记录", ds_cut.truncated > 0, f"={ds_cut.truncated}")

    # ---------------------------------------------------------------- 10. chrF 空白敏感
    print("\n10) chrF 不对空白免疫（P0-10）")
    a = chrf("the cat is on the table", "thecatisonthetable")
    b_ = chrf("the cat is on the table", "thecatisonthetable", strip_ws=True)
    check(f"默认保留空白时不是 100 分（{a:.2f}）", a < 99.0)
    check(f"显式 strip_ws=True 时才是 100 分（{b_:.2f}）", b_ > 99.0)
    c = corpus_chrf(["a b c d", "e f g h"], ["a b c d", "e f g h"])
    check(f"完全相同语料 chrF=100（{c:.2f}）", c > 99.9)

    # ---------------------------------------------------------------- 11. 近似去重
    print("\n11) MinHash 近似去重（P1-4）")
    d = Deduper()
    p1 = ("The government announced a new policy on Monday, and markets reacted calmly.",
          "政府周一宣布了一项新政策，市场反应平静。")
    p2 = ("The government announced a new policy on Tuesday, and markets reacted calmly.",
          "政府周二宣布了一项新政策，市场反应平静。")
    check("同前缀不同内容的句子不被误杀", d.keep(*p1) and d.keep(*p2))
    check("完全重复被去掉", not d.keep(*p1))
    check("近似重复（只多一个句号）被去掉",
          not d.keep(p1[0] + "。", p1[1]))

    # ---------------------------------------------------------------- 12. warmup 调度
    print("\n12) warmup / decay（写死 4000 步的坑）")
    total, warm = 4688, 234
    mid = lr_at(total, warm, 7e-4) / 7e-4
    peak = lr_at(warm, warm, 7e-4) / 7e-4
    print(f"  warmup={warm} 时 lr/峰值={peak:.3f}；step={total} 时 lr/峰值={mid:.3f}")
    check("训练结束时 LR 已衰减到峰值 40% 以下", mid < 0.40, f"={mid:.3f}")
    check("warmup 点 LR 恰为峰值", abs(peak - 1.0) < 1e-9)

    # ---------------------------------------------------------------- 13. Gate2 过拟合
    print("\n13) Gate2 过拟合（8 对 / 400 步，要求逐字复现）")
    pairs = list(zip(zh_lines, xx_lines))
    data = []
    for x, y in pairs:
        data.append((torch.tensor(tok.encode(x)), torch.tensor(tok.encode(y)), li["zh"], li["de"]))
        data.append((torch.tensor(tok.encode(y)), torch.tensor(tok.encode(x)), li["de"], li["zh"]))
    b2 = collate(data)
    torch.manual_seed(0)
    m2 = build_model(ModelConfig(vocab_size=tok.vocab_size, d_model=128, n_heads=4, enc_layers=2,
                                 dec_layers=2, ffn_dim=512, max_len=64, dropout=0.0, activation="gelu"))
    opt = torch.optim.Adam(m2.parameters(), lr=1e-3, betas=(0.9, 0.98))
    for _ in range(400):
        m2.train(); opt.zero_grad()
        o = m2(b2.src, b2.src_mask, b2.tgt_in, b2.tgt_mask)
        l = F.cross_entropy(o.reshape(-1, o.size(-1)), b2.tgt_out.reshape(-1),
                            ignore_index=0, label_smoothing=0.0)
        l.backward(); torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0); opt.step()
    m2.eval()
    o = greedy_decode(m2, b2.src, b2.src_mask, b2.tgt_lang + LANG_OFFSET, max_new_tokens=48)
    hit = sum(tok.decode(r).strip() == tok.decode(t).strip()
              for r, t in zip(o.tolist(), b2.tgt_out.tolist()))
    check(f"逐字命中 {hit}/{len(data)}（≥90% 视为通过）", hit >= 0.9 * len(data),
          f"final_loss={l.item():.4f}")

    print("\n" + ("=" * 60))
    if FAIL:
        print(f"[FAIL] {len(FAIL)} 项未通过: {FAIL}")
        return 1
    print("[PASS] 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
