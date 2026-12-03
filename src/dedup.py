"""语料近似去重（MinHash-LSH）。

放在 src/ 而不是 scripts/ 里，是因为 tests/verify_v3.py 要直接测它：
prep.py 会 import hf_source / prepare_data，那两个模块依赖数据集下载库，
在自检环境里不该被迫装上。
"""

from __future__ import annotations

import re
import zlib

import numpy as np

# ---------------------------------------------------------------- 近似去重
# 旧实现用 h2 = md5(s[:40])：拉丁文本前 40 字符约等于前 7 个词，
# "The government announced …" 开头的**不同句子**会互相误杀，中文前 40 字又几乎就是整句，
# 于是同一条规则一头太松一头太紧。这里换成 MinHash-LSH：
#   1) 取源句（去空白、小写）前 400 字的字符 5-gram 集合
#   2) 8 个 MinHash 签名的每一位是独立置换的最小值 → 估计 Jaccard
#   3) 4 个 band × 2 位做 LSH 取候选，候选上要求 8 位全等（≈J≳0.95）
# 阈值刻意conservative：句子级语料改一个词 Jaccard 就有 0.7，0.7 会把
# 「周一宣布」和「周二宣布」判成重复。宁可少去（仍有精确去重兜底），也不误杀。
# 复杂度 O(句长)，不存倒排集合，700 万句量级内存也在百 MB 内。
_MH_M, _MH_B = 8, 4
_A = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5,
               0x85EBCA77C2B2AE63, 0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53],
              dtype=np.uint64)
_Bv = np.array([0x1F83D9ABFB41BD6B, 0x5BE0CD19137E2179, 0x9B05688C2B3E6C1F, 0x510E527FADE682D1,
                0x3B4B4B4B3B4B4B4B, 0x7A2B5C6D8E9F0A1B, 0x2468ACE013579BDF, 0xFEDCBA9876543210],
               dtype=np.uint64)


def signature(s: str) -> np.ndarray:
    t = re.sub(r"\s+", "", s.lower())[:400]
    if len(t) < 8:
        t = (t * 8)[:8]
    h = np.fromiter((zlib.crc32(t[i:i + 5].encode()) & 0xFFFFFFFF
                     for i in range(len(t) - 4)), dtype=np.uint64)
    return ((h * _A[:, None] + _Bv[:, None]) >> np.uint64(1)).min(axis=1)


class Deduper:
    """单方向内的精确 + 近似去重。12 个方向各自一个实例：
    同一句中文配英文和配德文是两条合法语料，跨方向去重会把它们杀掉。"""

    __slots__ = ("exact", "bands", "sigs")

    def __init__(self):
        self.exact = set()
        self.bands = [dict() for _ in range(_MH_B)]
        self.sigs: list[np.ndarray] = []

    def keep(self, s: str, t: str) -> bool:
        key = (s, t)
        if key in self.exact:
            return False
        sig = signature(s)
        cands = set()
        for b in range(_MH_B):
            k = (b, sig[2 * b:b * 2 + 2].tobytes())
            cands.update(self.bands[b].get(k, ()))
        for i in cands:
            if int((sig == self.sigs[i]).sum()) >= _MH_M:       # 8 位全等 ≈ J≳0.95
                return False
        self.exact.add(key)
        idx = len(self.sigs)
        self.sigs.append(sig)
        for b in range(_MH_B):
            self.bands[b].setdefault((b, sig[2 * b:b * 2 + 2].tobytes()), []).append(idx)
        return True


