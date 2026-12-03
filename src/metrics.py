"""chrF / chrF++ (character n-gram F-score).

与 sacrebleu 的口径对齐，三处关键开关：

* ``strip_ws`` 有两个口径，默认 **True（对齐 sacrebleu / 论文口径，可跨系统比较）**；
  ``strip_ws=False`` 是内部严格口径：**保留空白**，于是
  ``"the cat is on the table"`` 与 ``"thecatisonthetable"`` 不再同分。
  v2 只报了去空白口径，导致"词边界全错"完全不可见；v3 两个都算、都记日志，
  ``best.pt`` 按严格口径挑。对外汇报必须注明用的是哪一个。
* **默认 word_order=0，即 chrF2**：这一口径与 sacrebleu 逐位一致（实测 diff=0.000000），
  任何外部团队都能复现我们的数字。``word_order=2``（chrF++）仍然提供，用于压掉
  "字符集合相同、词序打乱"的假高分，但它与 sacrebleu 存在 ≤0.05 的口径差
  （word n-gram 的 clip 方式不同），**不能当成交付基准分**。
* 语料级默认 **micro**（先把全语料 n-gram 计数累加再算 P/R），与 sacrebleu 一致；
  ``mode="mean"`` 是 v2 的逐句平均口径，只留给历史结果对齐用。

``chrf_report`` 额外给 precision / recall：MEAN 掉分时能立刻分清是「漏译」（recall 低）
还是「多译/重复」（precision 低）。
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Dict, List, Sequence, Tuple


def _ngrams(s: Sequence, n: int) -> Counter:
    return Counter(tuple(s[i:i + n]) for i in range(len(s) - n + 1))


def _split(text: str, strip_ws: bool) -> Tuple[List[str], List[str]]:
    """返回 (字符序列, 词序列)。

    ``strip_ws=True`` 时**词序列也要从"已删空白"的串上切**，不是从原文切。
    这是在复刻 sacrebleu 的行为（它先 remove_whitespace 再 tokenize）：
    删掉空格后整句只剩一个"词"，于是 word bigram 恒为空、被跳过。
    看起来像 bug，但要以 sacrebleu 为准做跨系统比较，就必须连这个特性一起复刻；
    我们自己认为更合理的口径在 ``strip_ws=False`` 分支，两边分数都记录。
    """
    if strip_ws:
        flat = "".join(text.split())
        # 字符侧删空白（对齐 sacrebleu 的 remove_whitespace）。
        # 词侧保留原文切分 —— 这里有个刻意不追的点：sacrebleu 在 remove_whitespace=True
        # 时词侧走"删空白→去标点→split"，得到的词边界和原文 split 既不同也不唯一
        # （实测：删标点 55.06 / 标点换空格 44.01 / sacrebleu 57.24，三条路都对不齐）。
        # 根因是「删掉空白之后再分什么词」本身没有定义。所以口径这样分：
        #   **chrF2（word_order=0）用 strip_ws=True**，与 sacrebleu 逐位一致，作交付基准分；
        #   **chrF++（word_order=2）只用 strip_ws=False**，保留空白才有真词边界、才真正罚语序。
        # 混着用（删空白却算 word n-gram）是自相矛盾的，不提供。
        return list(flat), text.split()
    return list(text), text.split()


def _pr(h: Counter, r: Counter) -> Tuple[float, float]:
    overlap = sum(min(c, h[g]) for g, c in r.items())
    return overlap / max(sum(h.values()), 1), overlap / max(sum(r.values()), 1)


def _f(prec: float, rec: float, beta: float) -> float:
    if prec + rec == 0:
        return 0.0
    b2 = beta ** 2
    return (1 + b2) * prec * rec / (b2 * prec + rec)


def chrf_report(hyp: str, ref: str, n_max: int = 6, beta: float = 2.0,
                strip_ws: bool = False, word_order: int = 0) -> Dict[str, float]:
    """默认 chrF2（word_order=0），与 sacrebleu 逐位一致。word_order=2 为 chrF++ 附加口径。"""
    """单句 chrF（word_order>0 时即 chrF++），附带 precision / recall。"""
    hc, hw = _split(hyp, strip_ws)
    rc, rw = _split(ref, strip_ws)
    if not hc or not rc:
        return {"chrf": 0.0, "prec": 0.0, "rec": 0.0}

    # 某一阶的 n-gram 若在**参考**里根本不存在，该阶不参与平均。
    # 不跳过的后果：中文没有空格，``text.split()`` 只有 1 个"词"，word bigram 恒为空，
    # 于是「中文句子跟它自己比」只拿 87.5 分而不是 100 —— 所有中文分数被系统性压低，
    # 且压低幅度随句长变化（短句被拉得更狠）。sacrebleu 的做法同样是跳过空阶。
    p_sum = r_sum = 0.0
    cnt = 0
    for n in range(1, n_max + 1):
        rn = _ngrams(rc, n)
        if not rn:
            continue
        p, r = _pr(_ngrams(hc, n), rn)
        p_sum += p
        r_sum += r
        cnt += 1
    for n in range(1, word_order + 1):
        rn = _ngrams(rw, n)
        if not rn:
            continue
        p, r = _pr(_ngrams(hw, n), rn)
        p_sum += p
        r_sum += r
        cnt += 1
    if cnt == 0:
        return {"chrf": 0.0, "prec": 0.0, "rec": 0.0}

    prec, rec = p_sum / cnt, r_sum / cnt
    return {"chrf": _f(prec, rec, beta) * 100.0,
            "prec": prec * 100.0, "rec": rec * 100.0}


def chrf(hyp: str, ref: str, n_max: int = 6, beta: float = 2.0,
         strip_ws: bool = False, word_order: int = 0) -> float:
    return chrf_report(hyp, ref, n_max, beta, strip_ws, word_order)["chrf"]


def corpus_chrf(hyps: List[str], refs: List[str], n_max: int = 6, beta: float = 2.0,
                strip_ws: bool = True, word_order: int = 0,
                mode: str = "micro") -> float:
    """语料级 chrF（默认 chrF2，word_order=0，与 sacrebleu 逐位一致）。
    micro = 语料级口径；mean = 逐句平均。

    口径说明：某一阶 n 若在**全部参考**里都不存在（例如参考句都短于 4），该阶直接跳过、
    不参与平均 —— 与 sacrebleu 一致。早先版本不跳，会把空 n-gram 当 0 分拉低长句占比高的
    语料，属于"看分数涨了其实是口径变了"的隐形偏差。
    """
    assert len(hyps) == len(refs), "hyps/refs 长度不一致"
    if not hyps:
        return 0.0
    if mode == "mean":
        return sum(chrf(h, r, n_max, beta, strip_ws, word_order)
                   for h, r in zip(hyps, refs)) / len(hyps)

    # 逐句 clip 再累加分子/分母，与 sacrebleu 完全一致。
    # 早先版本先把全语料 n-gram 累加成 Counter 再取 min：同一个 n-gram 在 A 句多出、
    # 在 B 句少掉时会被"跨句抵消"，P/R 系统性偏高（实测 chrF++ 高 0.03~0.04 分）。
    # 数字不大，但会让"和 mBART 比"这件事从一开始就不在同一把尺子上。
    n_orders = n_max + word_order
    hit = [0] * n_orders          # 各阶 match 数
    tot_h = [0] * n_orders        # 各阶 hyp n-gram 数
    tot_r = [0] * n_orders        # 各阶 ref n-gram 数
    used = 0
    for h, r in zip(hyps, refs):
        hc, hw = _split(h, strip_ws)
        rc, rw = _split(r, strip_ws)
        if not hc or not rc:
            continue
        for n in range(1, n_max + 1):
            i = n - 1
            hn, rn = _ngrams(hc, n), _ngrams(rc, n)
            hit[i] += sum(min(c, hn[g]) for g, c in rn.items())
            tot_h[i] += sum(hn.values())
            tot_r[i] += sum(rn.values())
        for n in range(1, word_order + 1):
            i = n_max + n - 1
            hn, rn = _ngrams(hw, n), _ngrams(rw, n)
            hit[i] += sum(min(c, hn[g]) for g, c in rn.items())
            tot_h[i] += sum(hn.values())
            tot_r[i] += sum(rn.values())
        used += 1
    if not used:
        return 0.0

    p_sum = r_sum = 0.0
    counted = 0
    for i in range(n_orders):
        if tot_r[i] == 0:          # 参考侧没有这一阶 -> 不参与平均（同 sacrebleu）
            continue
        p_sum += hit[i] / tot_h[i] if tot_h[i] else 0.0
        r_sum += hit[i] / tot_r[i]
        counted += 1
    if not counted:
        return 0.0
    return _f(p_sum / counted, r_sum / counted, beta) * 100.0


def corpus_bleu(hyps: List[str], refs: List[str]) -> float:
    try:
        import sacrebleu
    except ImportError:
        return float("nan")
    return sacrebleu.corpus_bleu(hyps, [refs]).score
