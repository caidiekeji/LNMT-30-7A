"""Byte-level BPE tokenizer (GPT-2 style), designed to be portable to C on MCU.

Why byte-level BPE instead of SentencePiece
-------------------------------------------
* No NFKC normalization / unicode tables on device: every string is just UTF-8 bytes.
* Zero OOV: any input (any of the 7 languages, emoji, typos) is representable.
* The device only needs: a merge table (pair -> (rank, new_id)) and a greedy merge loop,
  which is a few hundred lines of C and is fully reimplementable in any runtime.

Fixed id layout
---------------
0 <pad>   1 <bos>   2 <eos>   3 <unk>
4 .. 259      raw bytes 0x00..0xFF  (id = 4 + byte)
260 ..        learned merges, in rank order
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

PAD, BOS, EOS, UNK = 0, 1, 2, 3

# 切分规则版本号。**改 pretokenize 的切分方式就必须改这个字符串**。
# 它被写进 tokenizer.json 与数据集 meta.json，训练启动时会比对：
# 切分变了、词表却还是旧的，token id 就对不上，训练会"正常下降"但输出全乱。
# v3.0 = CJK 8 字硬窗口；v3.2 = CJK 按标点切（8 字窗口已证明会切断词）。
TOKENIZER_VERSION = "v3.2-punct"
N_SPECIALS = 4

# Language tokens, mBART / NLLB style: prepended to the encoder input and used as
# the decoder start token, so language is carried by a *token* rather than by an
# embedding added to every position (adding it to the residual stream is noisy and
# the signal decays through depth).
LANGS = ["en", "zh", "ru", "ko", "vi", "ja", "de"]
NUM_LANGS = len(LANGS)
LANG_OFFSET = N_SPECIALS              # lang_id -> 4 + lang_id
BYTE_OFFSET = LANG_OFFSET + NUM_LANGS  # byte b -> 11 + b
FIRST_MERGE_ID = BYTE_OFFSET + 256     # 267

# CJK / kana / hangul：把「同一个文字系统的一段连续文本」作为一个 piece，
# 让 BPE 能在字与字之间合并（"我"+"们" -> 我们）。逐字切开会让 merge 层完全失效（v2 的病根）。
#
# 覆盖范围（v3.1 补全）：
#   U+3400–9FFF  CJK 基本区
#   U+3040–30FF  平假名/片假名
#   U+AC00–D7AF  谚文音节
#   U+1100–11FF  谚文字母（Jamo）
#   U+3130–318F  谚文兼容字母
#   U+F900–FAFF  CJK 兼容汉字
#   U+FF00–FFEF  全角形式（全角逗号/句号/括号等）
#   U+20000–2FA1F CJK 扩展 B–F（人名地名常用，如 𠮷、𨭎）
_CJK_RANGE = ("\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af\u1100-\u11ff"
              "\u3130-\u318f\uf900-\ufaff\u3000-\u303f\uff00-\uffef"
              "\U00020000-\U0002FA1F")
_CJK_RUN = re.compile(f"[{_CJK_RANGE}]+|[^{_CJK_RANGE}]+")
_PIECE = re.compile(r"\s*[^\s]+")

# CJK piece 的切分依据：标点。**不再用固定字宽硬切**。
# 固定窗口（v3.0 的 8 字）会把词从中间劈开：窗口边界落在「公|园」上，
# 跨边界的 2-gram 在任何 piece 内部都不存在，merge("公园") 无论语料多少遍都学不到；
# 拉丁文按空格切、没有这个限制，等于只给 CJK 加了额外损失。
# 实测 4 句长中文的 97 个相邻字对里，W=8 有 11.3% 永久不可学，W=16 降到 4.1%，不切为 0。
_CJK_BREAKS = set("，。！？；：、（）《》〈〉「」『』【】—…·~～,.;:!?()[]{}<>\"'/\\|")
_CJK_PIECE_MAX = 40   # 仅防御超长无标点段落（新闻长句里极少），不参与正常分词决策


def _is_cjk(cp: int) -> bool:
    """与 _CJK_RANGE 保持同一套区间，改一处必须两处同步（tests/verify_v3.py 会验证 𠮷）。"""
    return (0x3400 <= cp <= 0x9FFF or 0x3040 <= cp <= 0x30FF
            or 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF
            or 0x3130 <= cp <= 0x318F or 0xF900 <= cp <= 0xFAFF
            or 0x3000 <= cp <= 0x303F or 0xFF00 <= cp <= 0xFFEF
            or 0x20000 <= cp <= 0x2FA1F)


def _split_cjk_run(run: str):
    """把一段连续 CJK 按标点切成 piece；标点本身单独成 piece。

    只切标点，不切固定字宽 —— 跨标点的合并没有语言学意义，跨窗口边界的合并则是纯损失。
    超长无标点段落用 _CJK_PIECE_MAX 兜底，避免单个 piece 长到拖慢 BPE 训练。
    """
    out, buf = [], []
    for ch in run:
        if ch in _CJK_BREAKS:
            if buf:
                out.append("".join(buf))
                buf = []
            out.append(ch)
        else:
            buf.append(ch)
            if len(buf) >= _CJK_PIECE_MAX:
                out.append("".join(buf))
                buf = []
    if buf:
        out.append("".join(buf))
    return out


def pretokenize(text: str) -> List[str]:
    """切分成 BPE 训练单元。前导空格粘在 token 上，保证 detokenize 无损（同 GPT-2）。

    非 CJK：按空白切词。
    CJK：一段连续文本作为一个 piece（按标点细分），使 BPE 能合并多字子词。
    """
    out: List[str] = []
    for chunk in _PIECE.findall(text):
        if not any(_is_cjk(ord(c)) for c in chunk):
            out.append(chunk)
            continue
        # 前导空白要粘在第一个 piece 上，否则 " 오늘" 会变成 [" ", "오늘"]，
        # 空格与词的边界被拆到两个 piece 里，merge 永远学不到「空格+词首」。
        lead = chunk[:len(chunk) - len(chunk.lstrip())]
        body = chunk[len(lead):]
        first = True
        for run in _CJK_RUN.findall(body):
            if not run:
                continue
            pieces = _split_cjk_run(run) if _is_cjk(ord(run[0])) else [run]
            if first and lead:
                pieces[0] = lead + pieces[0]
                first = False
            out.extend(pieces)
            first = first and False
    return out


def lang_token_id(lang: str) -> int:
    """'zh' -> 5. Must match LANGS order used by the data pipeline."""
    try:
        return LANG_OFFSET + LANGS.index(lang)
    except ValueError:
        raise KeyError(f"unknown language {lang!r}, expected one of {LANGS}")


def _word_counts(files: Sequence[str], max_lines: int | None = None) -> Counter:
    counter: Counter = Counter()
    for path in files:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if max_lines and i >= max_lines:
                    break
                for piece in pretokenize(line.rstrip("\n")):
                    counter[tuple(piece.encode("utf-8"))] += 1
    return counter


def train_bpe(files: Sequence[str], vocab_size: int, out_dir: str,
              max_lines: int | None = None, max_words: int = 200_000,
              min_pair_freq: int = 2) -> "BPETokenizer":
    """Learn byte-level BPE merges. Returns a ready-to-use tokenizer.

    For corpora beyond ~50M lines prefer HuggingFace `tokenizers` (Rust) with the same
    byte-level settings; the exported vocab.json/merges.txt are format-compatible.
    """
    import heapq

    os.makedirs(out_dir, exist_ok=True)
    num_merges = vocab_size - FIRST_MERGE_ID
    if num_merges <= 0:
        raise ValueError(f"vocab_size must be > {FIRST_MERGE_ID}")

    counts = _word_counts(files, max_lines=max_lines)
    print(f"[bpe] {len(counts)} unique pieces, cap {max_words}")
    top = counts.most_common(max_words)
    words: List[Tuple[Tuple[int, ...], int]] = [
        (tuple(BYTE_OFFSET + b for b in w), f) for w, f in top
    ]

    stats: Counter = Counter()
    where: Dict[Tuple[int, int], set] = defaultdict(set)
    for i, (w, f) in enumerate(words):
        for pair in zip(w, w[1:]):
            stats[pair] += f
            where[pair].add(i)

    heap = [(-f, p) for p, f in stats.items()]
    heapq.heapify(heap)
    merges: List[Tuple[int, int]] = []

    while len(merges) < num_merges and heap:
        neg, pair = heapq.heappop(heap)
        if stats.get(pair, 0) != -neg:        # stale entry
            continue
        if -neg < min_pair_freq:
            break
        new_id = FIRST_MERGE_ID + len(merges)
        merges.append(pair)

        touched = set()
        for i in where.pop(pair, ()):
            w, f = words[i]
            for p in zip(w, w[1:]):
                stats[p] -= f
                if stats[p] <= 0:
                    stats.pop(p, None)
                s = where.get(p)
                if s:
                    s.discard(i)
            merged, j = [], 0
            while j < len(w):
                if j + 1 < len(w) and (w[j], w[j + 1]) == pair:
                    merged.append(new_id)
                    j += 2
                else:
                    merged.append(w[j])
                    j += 1
            nw = tuple(merged)
            words[i] = (nw, f)
            for p in zip(nw, nw[1:]):
                stats[p] += f
                where[p].add(i)
                touched.add(p)
        for p in touched:
            heapq.heappush(heap, (-stats[p], p))

    tok = BPETokenizer(merges)
    tok.save(out_dir)
    print(f"[bpe] learned {len(merges)} merges -> vocab {tok.vocab_size}")
    return tok


class BPETokenizer:
    def __init__(self, merges: Sequence[Tuple[int, int]]):
        self.merges: List[Tuple[int, int]] = list(merges)
        self.ranks: Dict[Tuple[int, int], int] = {p: r for r, p in enumerate(self.merges)}
        self.new_ids: Dict[Tuple[int, int], int] = {
            p: FIRST_MERGE_ID + r for r, p in enumerate(self.merges)
        }
        self.vocab_size = FIRST_MERGE_ID + len(self.merges)
        self._id_bytes: List[bytes] = [b""] * self.vocab_size
        for b in range(256):
            self._id_bytes[BYTE_OFFSET + b] = bytes([b])
        for r, (a, c) in enumerate(self.merges):
            self._id_bytes[FIRST_MERGE_ID + r] = self._id_bytes[a] + self._id_bytes[c]

    # ---------------------------------------------------------------- io
    def save(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
            for a, b in self.merges:
                f.write(f"{a} {b}\n")
        meta = {"format": "byte-bpe-v1", "tokenizer_version": TOKENIZER_VERSION,
                "vocab_size": self.vocab_size, "n_merges": len(self.merges),
                "specials": {"pad": PAD, "bos": BOS, "eos": EOS, "unk": UNK}}
        with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, out_dir: str) -> "BPETokenizer":
        merges = []
        with open(os.path.join(out_dir, "merges.txt"), encoding="utf-8") as f:
            for r, line in enumerate(f):
                parts = line.split()
                if len(parts) != 2:
                    raise ValueError(f"merges.txt 第 {r+1} 行格式错误: {line!r}")
                a, b = int(parts[0]), int(parts[1])
                # 合并是自底向上的：新 id 只能由「已经定义过的 id」构成。
                # 不校验的话，词表与 merges.txt 不配套时会静默拼出错误字节串（译文看似正常但字是错的）。
                limit = FIRST_MERGE_ID + r
                if not (0 <= a < limit and 0 <= b < limit):
                    raise ValueError(
                        f"merges.txt 第 {r+1} 行引用了未来 id ({a},{b})，limit={limit}："
                        f"词表文件损坏或与训练时的 vocab_size 不匹配")
                merges.append((a, b))
        return cls(merges)

    @property
    def max_token_bytes(self) -> int:
        return max((len(b) for b in self._id_bytes), default=1)

    # ------------------------------------------------------------ encode
    def _bpe(self, ids: List[int]) -> List[int]:
        while len(ids) > 1:
            best_rank, best_i = None, -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_i < 0:
                break
            ids = ids[:best_i] + [self.new_ids[(ids[best_i], ids[best_i + 1])]] + ids[best_i + 2:]
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = True) -> List[int]:
        ids: List[int] = [BOS] if add_bos else []
        for piece in pretokenize(text):
            ids.extend(self._bpe([BYTE_OFFSET + b for b in piece.encode("utf-8")]))
        if add_eos:
            ids.append(EOS)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        buf = bytearray()
        for i in ids:
            i = int(i)
            if i < FIRST_MERGE_ID:
                # 0..3 specials, 4..10 language tokens: not part of the text stream
                if skip_special and i < BYTE_OFFSET:
                    continue
                buf += self._id_bytes[i]
            elif i < self.vocab_size:
                buf += self._id_bytes[i]
        return buf.decode("utf-8", errors="replace")


if __name__ == "__main__":  # tiny self-test
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "c.txt")
    with open(p, "w", encoding="utf-8") as f:
        for _ in range(200):
            f.write("Hello world, this is a translation model.\n你好，世界，这是一个翻译模型。\n")
    tk = train_bpe([p], vocab_size=400, out_dir=d)
    for s in ["Hello world", "这是一个翻译模型。", "Привет мир"]:
        enc = tk.encode(s)
        print(s, "->", enc, "->", repr(tk.decode(enc)))
