"""语料清洗：把 PDF / 网页抓取的残留从训练数据里剥掉。

**这不是可选的"美化"步骤，而是必须在分词器和训练之前发生的清洗。** 实测
`data/ship/zh-ru.tsv`（515,055 行）里有 **37,174 行（7.2%）** 带 HTML 实体
（`&quot;`），因为原始语料是 PDF 抽取出来的；还有 1,524 行整段"目录页"被当成了
句对（中文标题 → 英文标题 + 页码）。如果不清理：

* BPE 会把 `&quot;` 学成一个 token，模型于是学会在俄语译文里输出 `&quot;`；
* 目录页的"译文"其实是英语，等于用错误的目标语训练（`--pairs zh-ru` 里塞英语）；
* 零宽空格（U+200B）会打断 BPE 的相邻对合并，制造大量无意义的单字 token。

清洗是**幂等**的：``normalize(normalize(x)) == normalize(x)``。这一点有单测保证，
因为重复清洗会出现在"先清洗再切分再清洗"的管线里。
"""

from __future__ import annotations

import html
import re

# 繁简统一。**这是本模块里影响最大的一步，不是可选项。**
# 实测 `data/ship/zh-de.tsv` 有 11.94%（61,299 行）中文侧混着繁体，
# `zh-ru.tsv` 有 5.15%（26,533 行）。不统一的三个连锁后果：
#   1. 词表被劈开：「這」和「这」是两个 token，等价于把中文数据砍掉一部分；
#   2. 模型输出繁简随机，而参考译文是简体 —— chrF 按字符对齐，直接扣分；
#   3. 同一句话的两种写法在 MinHash 里不算重复，去重漏掉真实重复。
try:
    import opencc as _opencc
    _T2S = _opencc.OpenCC("t2s")
except Exception:          # 没装也不该让整条管线崩，但要能被 preflight 发现
    _T2S = None

# 只在命中这些高频繁简异形字时才调用转换器：对德语/俄语文本做 t2s 是纯浪费，
# 而全语料 50 万行 × 每行一次 convert 在 CPU 上要跑十几分钟。
_TRAD_HINT = frozenset(
    "這個們時說會對後裡麼為國學發現開關實現點還經與員動產經濟業務問題"
    "應該聯繫電話網絡電視節目處理報告標準數據系統這麼那裏應該")

# 残留标签：<br>、</p>、<a href=...> 这类。限定长度，避免把真正的数学比较
# 符号（"a < b"）当成标签 —— 后者中间没有字母或斜杠。
_TAG = re.compile(r"<[a-zA-Z/!][^>]{0,60}>")

# URL 连标点一起删：语料里常见 "见 https://x.y/z，另见"。
_URL = re.compile(r"(?:https?://|www\.)[^\s，。；、）)\]]+")

# 控制字符 + 零宽 / 方向控制符 / BOM。U+200B（零宽空格）在 PDF 抽取里极常见，
# 它会让 BPE 把 "电​​子" 切成两个 piece。
_CTRL = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f"
    r"\u200b-\u200f\u202a-\u202e\u2060\ufeff]"
)

# 全角/变体连字符统一成 ASCII：PDF 里的 "MAGION－1"、"1.15−2.45" 是排版替换，
# 不统一会在中文侧造出 OOV 词。**不动中文破折号 ——**（U+2014 连续两个），那是标点。
_DASH = str.maketrans({"－": "-", "‑": "-", "−": "-"})

_WS = re.compile(r"[ \t\u00a0\u3000]{2,}")

# `&quot; Интернет &quot;` 是 PDF 排版把引号两侧加空格留下的。必须**在 unescape
# 之前**按实体整体吃掉两侧空白：先 unescape 再处理，会变成两个独立的 `"` 各自
# 吞空格，第二次清洗结果又不一样（实测破坏幂等），而且会误伤英文 `he said "hi"`。
_ENTITY_QUOTE = re.compile(r'\s*(?:&quot;|&#34;)')
# 引号后紧跟汉字时去掉空格（`&quot; 好` -> `"好`）；后面是拉丁/西里尔时**保留**
# 一个空格，否则会把 `&quot; для` 粘成 `"для`，制造一个不存在的词。
_QUOTE_CJK = re.compile(r'"\s+(?=[\u3400-\u9fff])')

# 目录页：标题 + 点线引导 + 尾部页码。
_LEADER = re.compile(r"(?:\.\s*){4,}|(?:·\s*){4,}")
# 目录行真正的标志是「页码范围 + 页码」：`附件 12-136 6`、`26 - 27 17`。
_PAGE_RANGE = re.compile(r"\d{1,4}\s*[-–—]\s*\d{1,4}\s+\d{1,4}\s*$")
# 单个尾部页码只在「标题本身也带编号点」时才可信：`澳大利亚. 4`、`Q. 世界知识产权组织. 78 21`。
_PAGE_TAIL = re.compile(r"\s+\d{1,3}\s*$")
_NUM_DOT = re.compile(r"[.．]\s*\d")
# 章节序号开头：`一．`、`二、`、`(d)`、`IV.`。目录行几乎都长这样，正文极少。
_SECTION = re.compile(r"^\s*(?:[一二三四五六七八九十百]{1,3}[.．、]|[（(]?[a-zA-Z0-9]{1,4}[)）]?[.．、])")


def normalize(text: str) -> str:
    """把一条句子洗成可直接进入分词器的形态。"""
    if not text:
        return ""
    t = _ENTITY_QUOTE.sub('"', text)
    # 语料里有**双重转义**：`&amp;quot;` 只解开一次会留下 `&quot;`（zh-de 实测 3 条）。
    # 最多解三层，解开后还要再按实体引号收一次空白 —— 否则第二层的空格又会留下。
    for _ in range(3):
        nxt = html.unescape(t)
        if nxt == t:
            break
        t = nxt
    t = _ENTITY_QUOTE.sub('"', t)
    t = _QUOTE_CJK.sub('"', t)
    t = _TAG.sub(" ", t)
    t = _URL.sub(" ", t)
    t = _CTRL.sub("", t)
    t = t.translate(_DASH)
    t = _WS.sub(" ", t)
    return t.strip()


def _is_zh(text: str) -> bool:
    """判断该往哪一侧套简繁转换。

    不能只看"中文字符占比 > 50%"：实测 `所有使用者應該使用 ACS 2.0。` 里中文只占 44%，
    就被判成非中文而漏转，繁体原样进了训练集（这类含型号/拉丁术语的句子在字幕里很常见）。
    改为「绝对中文字数 >= 4」或「占比 > 0.2」，两者满足其一即按中文处理。
    """
    if not text:
        return False
    n = sum(1 for c in text if "\u3400" <= c <= "\u9fff")
    return n >= 4 or (n / len(text)) > 0.2


def to_simplified(text: str) -> tuple[str, bool]:
    """繁体 -> 简体；返回 (结果, 是否改动)。幂等：简体再转不会变。"""
    if _T2S is None or not text:
        return text, False
    # 不做"是否含繁体字"的预筛：靠一个高频字集预筛会漏（实测 zh-ru 上漏掉 99%），
    # 而 opencc 的 t2s 在纯简体文本上几乎是正则匹配，代价远小于漏转的后果。
    out = _T2S.convert(text)
    return out, out != text


def is_toc(src: str, tgt: str, max_short: int = 30) -> bool:
    """目录页判定：点线引导符，或「页码区间 + 页码」，或「带编号的标题 + 尾部页码」。

    实测 `zh-ru` 里有 1,524 行是"一．讲习班的日程 / I. Programme of the Workshop 17"：
    中文侧是标题，目标侧是**英语**标题加页码。这类行混进 zh-ru 等于教模型
    "俄语长这样"，必须整行丢掉。

    判据必须收得很紧：最早一版写成"短句 + 目标侧以数字结尾"，把
    "最具影响力的儿童和青少年在2014年 / Die einflussreichsten Kinder ... 2014"
    这类**正常句子**也当成目录页丢了（zh-de 上 1,780 条丢弃里一大半是误杀）。
    """
    if _LEADER.search(src) or _LEADER.search(tgt):
        return True
    if _PAGE_RANGE.search(tgt):
        return True
    if len(src) <= max_short and _PAGE_TAIL.search(tgt) and (_NUM_DOT.search(src)
                                                             or _SECTION.match(src)):
        return True
    return False


def clean_pair(src: str, tgt: str) -> tuple[str, str] | None:
    """清洗一条句对；返回 None 表示这条应该整行丢掉（目录页 / 洗成空串）。"""
    s, t = normalize(src), normalize(tgt)
    if not s or not t:
        return None
    if is_toc(s, t):
        return None
    # 繁简统一放在最后：先剥掉 HTML/零宽字符，再判断是不是中文，避免
    # `&quot;這個...` 这类行因为标签字符拉低中文字符占比而漏转。
    if _is_zh(s):
        s, _ = to_simplified(s)
    if _is_zh(t):
        t, _ = to_simplified(t)
    if not s or not t:
        return None
    return s, t
