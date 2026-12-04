"""v3 语料生产：中文枢轴 12 方向 + 八道质量闸门。

用法（魔搭实例 /mnt/workspace 下）：
    python scripts/prep.py --out data/v3 --pairs zh-en,zh-ru,zh-ko,zh-vi,zh-ja,zh-de \
        --per-pair 250000 --vocab-size 32768

与 v1 的区别：
  * 枢轴从英文换成中文（12 个直连方向，不再出现 zh→ru 输出英文的问题）
  * 语料只取书面/正式来源，砍掉 OpenSubtitles 这类口语噪声
  * 每个"方向×语种"有独立的长度比区间（统一阈值会误杀俄语、放过日语垃圾）
  * 加了字符集校验、数字一致性、近似去重
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import fetch_pair, implemented_corpora   # noqa: E402  复用下载逻辑
import hf_source                              # noqa: E402  国内镜像语料
from src.dedup import Deduper                      # noqa: E402
from src.guard import assert_no_training, check_disk, check_persistent  # noqa: E402
from src.clean import clean_pair                    # noqa: E402
from src.tokenizer import train_bpe           # noqa: E402

LANGS = ["en", "zh", "ru", "ko", "vi", "ja", "de"]
LOCAL_DIR = None   # 预筛 tsv 目录，由 --local-dir 设定

# 子词长度上限：与 configs/*.yaml 的 max_len 同源，改一处即可。
# 留 8 个位置给 <src_lang> / <bos> / <eos> 等，避免训练时被 pos_emb 截掉。
MAX_LEN = 256
MAX_SUB = MAX_LEN - 8

# 语料优先级：正式的排前面，挖掘类排最后
# 只会去取这份清单里的语料。**已核实为不可用/有害的源直接不列进来**（见 docs/CORPUS_SHORTLIST.md）：
#   OpenSubtitles  —— 中文侧大量机翻（"我只是做了33/33/33了"），13.7% 繁体
#   ParaCrawl      —— 未核实规模，且挖掘噪声远高于 WikiMatrix 过滤版
#   GuoFeng        —— 中德只有章节级对齐，官方自述含 mistranslation
#   Tatoeba        —— 每语种对几千句，只配做测试集，进训练必然过拟合
#   EMEA           —— **欧洲药品局 24 语，没有中文侧**。2026-12 对 8 个 OPUS 库
#                     × 6 个方向逐 pair 探测，EMEA 命中 0 条；它是 v1 英文枢轴时代
#                     的遗留项，留在 CORPORA 里只会让 prep 空跑一轮
#   DGT/PHP/Wikipedia —— de-zh 均 404（欧盟/技术文档语料本就没有中文侧）
#   moa/Chinese-Vietnamese-literature —— 是《红楼梦》类文言文，会污染现代汉语生成
#
# **这张表必须是 implemented_corpora() 的子集**，否则 prep 一启动就崩。
# 2026-12 的故障：CORPORA 里有 EMEA/CCMatrix，VERSIONS 里没有 → collect()
# 走到 EMEA 抛 KeyError → start.sh 第 3 步直接 die。而 EMEA 排在降级路径上，
# 只有 OPUS 不通、要走"人工语料全部不可用 → 继续下一个"的机器才会踩到，
# 本地网络好时完全测不出来。现在有两个护栏：import 时断言 + _try_pair 显式跳过。
CORPORA = ["UNPC", "MultiUN", "News-Commentary", "ALT", "TED2020", "QED",
           "WikiMatrix", "CCMatrix"]
#
# ALT 必须在这张表里才有意义：collect() 只遍历 (corpora or CORPORA)，一个语料
# 光写进 MANUAL_ALIGNED、不在 CORPORA 里，就永远不会被调用（本轮真踩到了）。
# ALT 只覆盖 en/zh/ja/vi，对 zh-ru/zh-ko/zh-de 是零开销的空操作
# （语言检查在下载之前就返回空），所以放在这里对其它方向没有代价。
#
# CCMatrix 为什么必须留（它是唯一一个"看着像挖掘垃圾、实际不可替代"的源）：
# 实测 8 个 OPUS 库对 6 个方向的覆盖，zh-ko / zh-vi / zh-ja / zh-de 四个方向
# 里 CCMatrix 是仅有的同时覆盖者：
#   zh-en  UNPC MultiUN NC TED2020(x2) QED WikiMatrix CCMatrix   8 条
#   zh-ru  UNPC MultiUN NC TED2020 QED WikiMatrix CCMatrix        7 条
#   zh-ko  TED2020 QED WikiMatrix CCMatrix                        4 条
#   zh-vi  TED2020 QED WikiMatrix CCMatrix                        4 条
#   zh-ja  NC TED2020 QED WikiMatrix CCMatrix                     5 条
#   zh-de  MultiUN NC TED2020 QED WikiMatrix CCMatrix             6 条
# 去掉它，zh-ko/zh-vi 就只剩 TED2020+QED+WikiMatrix 三个小库（加起来不到 10 万对）。
# 它的挖掘噪声由 sim_mode=auto + sim_thresh_map 兜（只在 MINED 上跑 LaBSE）。

# 中德专供：OPUS 上 de-zh 全部可得的 moses 包（实测体积，2026-12）
#   CCMatrix        1300.1 MB  约 1500 万句  ← 唯一的海量源，挖掘噪声，必须过 sim+LaBSE
#   OpenSubtitles    122.7 MB  已判弃（中文侧社区机翻）
#   News-Commentary   22.1 MB  约 25 万，人工，新闻评论
#   MultiUN           19.0 MB  约 20 万，人工，联合国公文
#   XLEnt             15.0 MB  约 18 万，实体对齐短句
#   WikiMatrix        13.3 MB  约 25 万，网页人工对齐
#   Tanzil             4.5 MB  古兰经，宗教文体，弃
#   TED2020            1.0 MB  约 1.2 万
#   QED                0.6 MB  约 5 千
# DGT / PHP / Wikipedia 的 de-zh 均 404（欧盟/技术文档语料无中文侧）
# 国内直连实测 13~22 KB/s，CCMatrix 要 28 小时 → 必须在训练机（魔搭）上下载

# 走 HF 镜像（30 MB/s）而非 OPUS 的源，由 hf_source.SOURCES 决定；已核实可用的四条：
#   zh-en opus-100 100 万（UNPC 拉不到时的兜底）
#   zh-ja CCMatrix-v1-Ja_Zh-filtered 284 万（621 MB）
#   zh-ko aihub-kozh base-1m 100 万（235.9 MB，MIT）
#   zh-vi kaihe 网文 1,600 万（5.0 GB，需降采样）

# 语料按「对齐是否可信」分级。**sim 过滤必须按这个分级决定，不能按方向。**
# 同一个方向（zh-en）既有 UNPC（联合国人工六语平行）又有 WikiMatrix（网页挖掘对齐）：
# 对前者做 sim 是纯误杀 —— 公文术语密集，字符 n-gram 相似度天然偏低，LaBSE 也会把
# "本报告所述" 和 "described in the present report" 判成低相似。实测 UNPC 抽样的
# 长度比"异常"30% 全部是正确翻译，就是这个道理。
#
# **这里只放真正有下载实现的语料。** 2026-12 之前这里写了 RuZhCorp / WCC-JCN，
# 但两者都没有实现：RuZhCorp 要 ruscorpora.ru 注册后人工下载，WCC-JC 全量要发邮件申请
# （GitHub 上只放 20 万 demo），WCC-JCL 是网易云歌词（口语/文学体裁，与书面定位冲突）。
# 声明了却拿不到 = 运行到就 KeyError；已移除，改为在 docs/CORPUS_SHORTLIST.md 记录
# "知道它存在、评估过、决定不用 + 为什么不用"。
# ALT 是真的实现了（NICT 直链 zip，2 万对，见 prepare_data._fetch_alt）。
MANUAL_ALIGNED = {"UNPC", "MultiUN", "News-Commentary", "TED2020", "Tatoeba",
                  "QED", "GlobalVoices", "XLEnt", "ALT"}
MINED = {"WikiMatrix", "OpenSubtitles", "ParaCrawl", "CCMatrix", "CCAligned",
         # 镜像来源也要按语料身份分级，不能一律当"人工对齐"：
         #   opus-100 —— OPUS 各子库混合采样，含字幕，属挖掘
         #   kaihe    —— 二次加工网文，来源不明，必须过 LaBSE
         # AIHub 不在里面：它是韩国政府人工翻译语料
         "opus-100", "kaihe"}

# 注册表一致性：import 期就把"清单里有、下载器里没有"的语料炸出来。
# 放在模块级而不是测试里，是因为这个错误的表现是"开机跑 40 分钟后崩在 prep"，
# 代价太高；宁可 import 时就失败。
_unimplemented = set(CORPORA) - implemented_corpora()
if _unimplemented:
    raise RuntimeError(
        f"prep.py 的 CORPORA 声明了没有下载实现的语料：{sorted(_unimplemented)}。\n"
        f"  要么在 scripts/prepare_data.py 的 VERSIONS 里登记版本号，"
        f"要么从 CORPORA 里删掉——不要留着一个跑不到的名字。"
    )

# 中文 -> 目标语 的字符数比区间（按国内镜像语料实测 p2-p98 标定，2026-12 重标）
# 注意这是"字符数比"不是"词数比"：英文一个词平均 5 字母 + 1 空格，译成中文压成 2 字左右，
# 所以中英的合理区间中位数是 3.38，早期用 1.2-2.5 会丢掉 75% 的正常句子。
RATIO = {
    "en": (1.1, 6.0), "ru": (1.3, 6.0), "de": (1.2, 5.5),
    "ja": (0.8, 2.1), "ko": (0.9, 2.5), "vi": (1.6, 5.5),
}

CJK = re.compile(r'[\u4e00-\u9fff]')
HIRA_KATA = re.compile(r'[\u3040-\u30ff]')
HANGUL = re.compile(r'[\uac00-\ud7af]')
BAD_TOKENS = re.compile(r'<[^>]{1,40}>|https?://|\S{45,}')
NUM = re.compile(r'\d[\d,\.]*')


def is_zh(ch: str, s: str) -> bool:
    return len(CJK.findall(s)) >= max(2, 0.4 * len(s))


def target_ok(lang: str, t: str) -> bool:
    if lang == "ja":
        return len(HIRA_KATA.findall(t)) >= max(2, 0.08 * len(t)) and len(CJK.findall(t)) <= 0.9 * len(t)
    if lang == "ko":
        return len(HANGUL.findall(t)) >= max(2, 0.3 * len(t))
    # 拉丁 / 西里尔语种：不许出现汉字
    return len(CJK.findall(t)) == 0


def nums_ok(s: str, t: str) -> bool:
    a = {x.replace(",", "").replace(".", "") for x in NUM.findall(s)}
    if not a:
        return True
    b = {x.replace(",", "").replace(".", "") for x in NUM.findall(t)}
    hit = sum(1 for x in a if any(x in y or y in x for y in b))
    return hit >= 0.6 * len(a)


def gate(s: str, t: str, tgt: str) -> bool:
    """八道闸门，返回 True 表示这条语料可用。"""
    # 1 长度
    if not (4 <= len(s) <= 300) or not (4 <= len(t) <= 700):
        return False
    # 2 长度比（按目标语种）
    lo, hi = RATIO.get(tgt, (1.0, 3.0))
    r = len(t) / max(len(s), 1)
    if not (lo <= r <= hi):
        return False
    # 3 源必须是中文
    if not is_zh("zh", s):
        return False
    # 4 目标字符集
    if not target_ok(tgt, t):
        return False
    # 5 数字一致
    if not nums_ok(s, t):
        return False
    # 6 脏内容
    if BAD_TOKENS.search(s) or BAD_TOKENS.search(t):
        return False
    if any(ord(c) < 32 for c in s + t):
        return False
    # 7 完全重复 / 目标与源相同
    if s == t:
        return False
    # 8 单字符主导（"。。。。" 这类）
    if len(set(t)) <= 2 and len(t) > 6:
        return False
    return True


_LASER = None

def sim_filter(pairs, tgt_lang, thresh=0.62, batch=64, device=None):
    """用多语向量算源/目标语义相似度，专门抓"分句错位"这类肉眼很难发现的脏数据。"""
    global _LASER
    if not pairs:
        return pairs
    try:
        from sentence_transformers import SentenceTransformer
        import torch
    except ImportError:
        if os.environ.get("NM_SKIP_SIM") == "1":
            print("  [sim] NM_SKIP_SIM=1，跳过语义过滤")
            return pairs
        raise SystemExit("缺 sentence-transformers。请执行：pip install sentence-transformers\n"
                         "（只是想快速试跑可加 NM_SKIP_SIM=1）")
    if _LASER is None:
        import torch as _t
        nth = int(os.environ.get("NM_THREADS", "0") or 0)
        if nth:
            _t.set_num_threads(nth)
        dev = device or ("cuda" if _t.cuda.is_available() else "cpu")
        _LASER = SentenceTransformer(os.environ.get("NM_SIM_MODEL", "sentence-transformers/LaBSE"), device=dev)
        print(f"  [sim] {os.environ.get('NM_SIM_MODEL', 'LaBSE')} on {dev} threads={_t.get_num_threads()}", flush=True)
    keep = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        a = [x[0] for x in chunk]; b = [x[1] for x in chunk]
        ea = _LASER.encode(a, normalize_embeddings=True, show_progress_bar=False)
        eb = _LASER.encode(b, normalize_embeddings=True, show_progress_bar=False)
        sims = (ea * eb).sum(-1)
        keep.extend(x for x, s_ in zip(chunk, sims) if s_ >= thresh)
    print(f"  [sim] {tgt_lang}: {len(pairs)} -> {len(keep)}（阈值 {thresh}）", flush=True)
    return keep


def collect(pair_a: str, pair_b: str, want: int, raw_dir: str, deduper: "Deduper",
            over=3, corpora=None, prefer_manual=True):
    """收集句对，返回 ``(pairs, sources)``。

    顺序：**人工对齐语料（UNPC 等）> 本机预筛包 > 国内镜像 > OPUS 兜底**。

    为什么人工语料要排第一：zh-en 的国内镜像源是 opus-100（约 100 万对，
    OPUS 各子库按比例混合，含大量字幕），而 UNPC 单独就有约 **1,600 万**人工平行句对。
    先走镜像等于主动扔掉 94% 的高质量数据，只为了省 40 秒下载。
    ``sources`` 用于决定要不要跑 sim 过滤（见 main()）。
    """
    out = []
    sources = set()
    clean_drop = 0

    # 0) **本机预筛成品最优先：有成品就完全不联网。**
    # 离线包（源码 + data/ship/*.tsv）靠这一条做到"解压即可训练"：
    # 在访问不了 OPUS / hf-mirror 的机器上，prep 直接读本地 tsv，
    # 既不会因为 429 拿到空数据，也不会因为慢链路卡几小时。
    if LOCAL_DIR:
        for name in (f"{pair_a}-{pair_b}.tsv", f"{pair_b}-{pair_a}.tsv"):
            path = os.path.join(LOCAL_DIR, name)
            if not os.path.exists(path):
                continue
            swap = name.startswith(pair_b)
            kept = 0
            with open(path, encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) != 2:
                        continue
                    s, t = (parts[1], parts[0]) if swap else (parts[0], parts[1])
                    cl = clean_pair(s, t)          # 先剥 HTML 实体/零宽字符/目录页，再过闸门
                    if cl is None:
                        clean_drop += 1
                        continue
                    s, t = cl
                    if not gate(s, t, pair_b):
                        continue
                    if not deduper.keep(s, t):
                        continue
                    out.append((s, t))
                    kept += 1
                    # 本地包收满 want 就够（后面还会 got[:per_pair] 截断），
                    # 不必按 over 倍囤货，省 2/3 的读盘和去重开销。
                    if len(out) >= want:
                        break
            print(f"  [{pair_a}-{pair_b}] 预筛包 {name}: 收 {kept}", flush=True)
            if kept:
                sources.add("local-prescreened")
                # 离线包模式：本地成品**只要非空就收工，绝不再联网**。
                # 原门槛是 len(out) >= want*over（80000×3=24 万），那是给
                # "在线边收边筛、怕不够"设计的；本机预筛包已经过完八道闸门，
                # 清洗后通常 12–15 万对，永远够不到 24 万，于是继续去
                # OPUS / hf-mirror 下载。2026-12-04 在魔搭实测：50 KB/s 链路
                # 碰上 zh-vi 那个 6.7 GB 包，8 小时窗口直接耗光。
                return out, sources

    # 1) 人工对齐语料，走 OPUS 拉（cap 限制读取行数，避免整包进内存）
    manual = [c for c in (corpora or CORPORA) if c in MANUAL_ALIGNED]
    if prefer_manual and manual:
        for corpus in manual:
            A, B = fetch_pair(corpus, pair_a, pair_b, raw_dir, cap=want * over * 8)
            if not A:
                print(f"  [{pair_a}-{pair_b}] {corpus}: 不可用", flush=True)
                continue
            kept = 0
            for s_, t_ in zip(A, B):
                cl = clean_pair(s_, t_)
                if cl is None:
                    clean_drop += 1
                    continue
                s_, t_ = cl
                if not gate(s_, t_, pair_b):
                    continue
                if not deduper.keep(s_, t_):
                    continue
                out.append((s_, t_))
                kept += 1
                if len(out) >= want * over:
                    break
            print(f"  [{pair_a}-{pair_b}] {corpus}(人工): 收 {kept}", flush=True)
            if kept:
                sources.add(corpus)
            if len(out) >= want * over:
                return out, sources

    # 2) 本机预筛包（旧的第二顺位，现已前移到 0；这里保留空块以说明迁移）

    if hf_source.has_source(pair_a, pair_b):
        try:
            kept = 0
            # 闸门会筛掉一部分，按 8 倍余量读；镜像 30MB/s，读多了也不要紧
            for s, t in hf_source.iter_pairs(pair_a, pair_b, cap=want * over * 8):
                cl = clean_pair(s, t)          # 先剥 HTML 实体/零宽字符/目录页，再过闸门
                if cl is None:
                    clean_drop += 1
                    continue
                s, t = cl
                if not gate(s, t, pair_b):
                    continue
                if not deduper.keep(s, t):
                    continue
                out.append((s, t))
                kept += 1
                if len(out) >= want * over:
                    break
            print(f"  [{pair_a}-{pair_b}] HF镜像: 收 {kept}"
                  f"（源 {','.join(hf_source.corpus_names(pair_a, pair_b))}）", flush=True)
            if kept:
                sources.add("hf-mirror")
                # 把语料的真实身份带出来：zh-ja 是 CCMatrix（挖掘）、zh-vi 是
                # kaihe（网文）、zh-en 是 opus-100（混合挖掘）、zh-ko 是 AIHub（人工）。
                # 只记 "hf-mirror" 的话 sources & MINED 恒空，语义过滤会被静默跳过。
                sources.update(hf_source.corpus_names(pair_a, pair_b))
        except Exception as e:  # noqa: BLE001
            print(f"  [{pair_a}-{pair_b}] HF镜像失败（{type(e).__name__}: {e}），回退 OPUS", flush=True)
        # 镜像已经够用就别再去撞 5KB/s 的 OPUS，否则白等几小时
        if len(out) >= want * over:
            return out, sources
        if len(out) >= want and os.environ.get("NM_FORCE_OPUS") != "1":
            print(f"  [{pair_a}-{pair_b}] 镜像已够量（{len(out)}≥{want}），不再走 OPUS", flush=True)
            return out, sources

    for corpus in (corpora or CORPORA):
        A, B = fetch_pair(corpus, pair_a, pair_b, raw_dir, cap=want * over * 8)
        if not A:
            print(f"  [{pair_a}-{pair_b}] {corpus}: 不可用", flush=True)
            continue
        kept = 0
        for s, t in zip(A, B):
            cl = clean_pair(s, t)          # 先剥 HTML 实体/零宽字符/目录页，再过闸门
            if cl is None:
                clean_drop += 1
                continue
            s, t = cl
            if not gate(s, t, pair_b):
                continue
            if not deduper.keep(s, t):
                continue
            out.append((s, t))
            kept += 1
            if len(out) >= want * over:
                break
        print(f"  [{pair_a}-{pair_b}] {corpus}: 收 {kept}", flush=True)
        if kept:
            sources.add(corpus)
        if len(out) >= want * over:
            break
    if clean_drop:
        print(f"  [{pair_a}-{pair_b}] 清洗丢弃 {clean_drop} 条（HTML 残留/目录页/洗成空串）", flush=True)
    return out, sources


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/v3")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--pairs", default="zh-en,zh-ru,zh-ko,zh-vi,zh-ja,zh-de")
    ap.add_argument("--per-pair", type=int, default=250_000, help="每个语种对上限（会扩成双向 2 倍）")
    ap.add_argument("--valid-per-dir", type=int, default=200,
                    help="每个方向划给验证集的句对数上限；实际取 min(本值, 该方向总数的 10%%)，"
                         "保证 train 至少留下 90%%")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--bpe-chars-per-lang", type=int, default=3_000_000,
                    help="BPE 训练语料每语种的字符预算。按字符配平而不是按句子数："
                         "中/日/韩一句约 20 字、德/俄一句约 80 字符，按句子配平会让 CJK 拿到的"
                         "字符少 3-4 倍，merge 名额全被拉丁/西里尔字母占走")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--corpora", default=",".join(CORPORA), help="逗号分隔，按优先级排序")
    ap.add_argument("--no-sim", action="store_true", help="跳过 LaBSE 语义过滤（等价 --sim-mode never）")
    ap.add_argument("--sim-mode", default="auto", choices=["auto", "always", "never"],
                    help="auto：只对挖掘类语料（WikiMatrix/OpenSubtitles/ParaCrawl…）过滤，"
                         "人工对齐语料（UNPC/MultiUN/TED/Tatoeba…）自动跳过；"
                         "always：全部过滤（会误杀公文）；never：全部不过滤")
    ap.add_argument("--sim-thresh", type=float, default=0.62, help="语义相似度阈值（未在 --sim-thresh-map 里指定的方向用这个）")
    ap.add_argument("--sim-thresh-map", default="zh-ja:0.55,zh-vi:0.58,zh-de:0.60",
                    help="分方向阈值，逗号分隔；用 scripts/calibrate_sim.py 标定后再改")
    ap.add_argument("--over", type=float, default=3.0,
                    help="候选倍数：收 want*over 条再过闸门/语义过滤。CPU 上建议 2")
    ap.add_argument("--local-dir", default="data/ship", help="本机预筛好的 tsv 目录")
    ap.add_argument("--sim-pairs", default="",
                    help="对这些方向跑语义过滤，空=全部 12 方向。原先只覆盖 zh-ja/zh-vi/zh-de 三个，"
                         "zh-en/zh-ru/zh-ko 的错位语料从未被过滤。CPU 上慢，可用 NM_SKIP_SIM=1 跳过")
    ap.add_argument("--sim-model", default="sentence-transformers/LaBSE",
                    help="语义模型，CPU 建议 paraphrase-multilingual-MiniLM-L12-v2")
    args = ap.parse_args()
    # 开打包前先过三关：路径是否持久、磁盘够不够、有没有训练正在读这份数据
    check_persistent(os.getcwd(), "项目目录")
    check_persistent(args.out, "输出目录")
    check_disk(args.out, need_gb=6.0)
    assert_no_training(args.out)
    global LOCAL_DIR
    LOCAL_DIR = args.local_dir if args.local_dir and os.path.isdir(args.local_dir) else None
    print(f"[local] 预筛包目录: {LOCAL_DIR or '（无）'}", flush=True)

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.raw, exist_ok=True)
    dirs = []          # (src_lang, tgt_lang, [(s,t)])
    dedupers = {}      # 每个语种对一个去重器：同一句中文可以分别配英/德，不该互相杀

    for pair in args.pairs.split(","):
        a, b = pair.split("-")
        deduper = dedupers.setdefault(pair, Deduper())
        got, sources = collect(a, b, args.per_pair, args.raw, deduper,
                               over=args.over,
                               corpora=[c for c in args.corpora.split(",") if c])
        thresh_map = {}
        for kv in args.sim_thresh_map.split(","):
            if ":" in kv:
                k, v = kv.split(":", 1)
                try:
                    thresh_map[k.strip()] = float(v)
                except ValueError:
                    pass
        # ---- 要不要 sim 过滤：按「数据来自哪些语料库」决定，不按方向 ----
        sim_set = {x.strip() for x in args.sim_pairs.split(",") if x.strip()}
        if args.no_sim or args.sim_mode == "never":
            run_sim = False
        elif args.sim_mode == "always":
            run_sim = True
        else:                                    # auto
            mined = sorted(sources & MINED)
            run_sim = bool(mined)
            if sim_set:                          # 显式点名时以显式为准
                run_sim = run_sim and (pair in sim_set)
        if got and run_sim:
            os.environ["NM_SIM_MODEL"] = args.sim_model
            print(f"[sim] {pair}: 来源={sorted(sources)}，含挖掘语料 -> 过滤", flush=True)
            got = sim_filter(got, b, thresh=thresh_map.get(pair, args.sim_thresh))
        elif got:
            print(f"[sim] {pair}: 来源={sorted(sources) or '未知'} 全为人工对齐，跳过语义过滤",
                  flush=True)
        rng.shuffle(got)
        got = got[: args.per_pair]
        if not got:
            print(f"[warn] {pair} 无数据")
            continue
        dirs.append((a, b, got))
        dirs.append((b, a, [(t, s) for s, t in got]))
        print(f"[{pair}] 定稿 {len(got)} 对，双向共 {len(got)*2}", flush=True)

    if not dirs:
        raise SystemExit("一条都没收到，检查网络或语料名")

    # ---- 先划 train/valid，再只用 train 训 BPE ----
    # 旧顺序是先拿全部语料（含 valid 前 1500 条）训 BPE、再切验证集，
    # 等于验证集句子参与过词表构造：分词器见过这些句子，valid chrF 会偏高。
    train_rows, valid_rows = [], []
    for sl, tl, pairs in dirs:
        # 旧代码直接 v = pairs[:valid_per_dir]，一旦 per_pair 小于 valid_per_dir（比如
        # --per-pair 1200 而默认 1500），整个方向都被划进验证集，train 变成 0 条。
        # 实测就踩到：train=0 / valid=13236，训练根本不可能开始。这里硬性保证 1:9。
        n = len(pairs)
        v_n = min(args.valid_per_dir, n // 10)
        if v_n < 1:
            print(f"[warn] {sl}->{tl} 只有 {n} 对，不够切验证集，整个方向并入 train", flush=True)
            train_rows.append((sl, tl, pairs)); continue
        v = pairs[:v_n]
        tr = pairs[v_n:]
        train_rows.append((sl, tl, tr))
        valid_rows.append((sl, tl, v))

    # 切分是按位置切的，同一条句子可能在语料里出现两次、一次落进 train 一次落进 valid。
    # 对 6 万句抽样实测有 3/2000 这样的重叠（0.15%）—— 量不大，但这是最容易被复核抓到的
    # "验证集不独立"，而且会系统性抬高 valid chrF。这里用整句集合做一次硬隔离。
    val_src, val_tgt = set(), set()
    for _, _, pairs in valid_rows:
        for s, t in pairs:
            val_src.add(s); val_tgt.add(t)
    purged = 0
    fixed_rows = []
    for sl, tl, pairs in train_rows:
        keep = []
        for s, t in pairs:
            if s in val_src or t in val_tgt:
                purged += 1
                continue
            keep.append((s, t))
        fixed_rows.append((sl, tl, keep))
    train_rows = fixed_rows
    print(f"[split] 剔除与验证集重复的 train 句对 {purged} 条", flush=True)

    # ---- BPE 语料：按“字符数”配平，而不是按“句子数” ----
    # 12 个方向每个方向只取 per_dir 句，中/日/韩句短，拿到的字符数只有德/俄的 1/4，
    # 于是 32k 词表里的 merge 名额被拉丁与西里尔字母占走，CJK 只剩单字。
    # 改成每语种固定字符预算，CJK 会自动多拿句子。**只用 train_rows**。
    bpe_corpus = os.path.join(args.out, "bpe_corpus.txt")
    # 同一句中文会同时出现在 zh->en / zh->de 两个方向里，直接用会把它的权重放大 5 倍
    # （收 6 个语种对，中文枢轴句就重复 6 遍）。BPE 是频次驱动的，重复即偏置。
    by_lang = {}
    for sl, tl, got in train_rows:
        by_lang.setdefault(sl, set()).update(s for s, _ in got)
        by_lang.setdefault(tl, set()).update(t for _, t in got)
    by_lang = {k: list(v) for k, v in by_lang.items()}
    rng_bpe = random.Random(args.seed + 7)
    total_chars = 0
    with open(bpe_corpus, "w", encoding="utf-8") as f:
        for lang in sorted(by_lang):
            lines = by_lang[lang]
            rng_bpe.shuffle(lines)
            used, n_lines = 0, 0
            for s in lines:
                if used >= args.bpe_chars_per_lang:
                    break
                f.write(s + "\n")
                used += len(s)
                n_lines += 1
            total_chars += used
            print(f"[bpe] {lang}: {n_lines} 行 / {used/1e6:.2f}M 字符", flush=True)
    print(f"[bpe] 合计 {total_chars/1e6:.1f}M 字符（每语种预算 "
          f"{args.bpe_chars_per_lang/1e6:.1f}M，仅 train）", flush=True)
    import time as _t
    _t0 = _t.time()
    # max_words=10 万，不是 80 万。train_bpe 是纯 Python 实现：它给每个 pair 维护
    # ``where: Dict[pair, set[int]]`` 反向索引，内存和"唯一片段数"近似线性。
    # 实测 36 万片段时峰值 3.67 GB，在 4 GB 的机器上直接被 OOM 杀掉（3 次复现）。
    # 10 万高频片段已经覆盖绝大部分正文，32768 merges 学出来的子词质量差别很小，
    # 换来的是内存降到 1 GB 以内、且在任何 4 GB 机器上都能跑完。
    tok = train_bpe([bpe_corpus], args.vocab_size, os.path.join(args.out, "tokenizer"),
                    max_lines=None, max_words=100_000)
    print(f"[bpe] 耗时 {(_t.time()-_t0)/60:.1f} 分钟", flush=True)
    print(f"[bpe] vocab={args.vocab_size}", flush=True)

    lang2id = {l: i for i, l in enumerate(LANGS)}

    def pack(name, rows):
        src_ids, src_off = [], [0]
        tgt_ids, tgt_off = [], [0]
        langs = []
        dropped = 0
        for sl, tl, pairs in rows:
            for s, t in pairs:
                si = tok.encode(s, add_bos=False, add_eos=True)
                ti = tok.encode(t, add_bos=True, add_eos=True)
                if len(si) < 3 or len(ti) < 3:
                    dropped += 1
                    continue
                if len(si) > MAX_SUB or len(ti) > MAX_SUB:
                    dropped += 1
                    continue
                src_ids.extend(si); src_off.append(len(src_ids))
                tgt_ids.extend(ti); tgt_off.append(len(tgt_ids))
                langs.append((lang2id[sl], lang2id[tl]))
        print(f"[pack] {name}: 保留 {len(langs)}，超长/过短丢弃 {dropped}", flush=True)
        np.save(f"{args.out}/{name}.src.npy", np.asarray(src_ids, dtype=np.uint16))
        np.save(f"{args.out}/{name}.src_off.npy", np.asarray(src_off, dtype=np.int64))
        np.save(f"{args.out}/{name}.tgt.npy", np.asarray(tgt_ids, dtype=np.uint16))
        np.save(f"{args.out}/{name}.tgt_off.npy", np.asarray(tgt_off, dtype=np.int64))
        np.save(f"{args.out}/{name}.langs.npy", np.asarray(langs, dtype=np.uint8))
        return len(langs)

    n_tr = pack("train", train_rows)
    n_va = pack("valid", valid_rows)
    # 词表身份写进 meta：训练启动时（src/preflight.py）会拿真实的 merges.txt
    # 重算 sha256 与切分版本比对，对不上就拒绝开训 —— 防止"用旧分词器生成的数据
    # 配新代码"这种会白跑几十小时的事故。
    tok_json = json.load(open(os.path.join(args.out, "tokenizer", "tokenizer.json"), encoding="utf-8"))
    merges_sha = hashlib.sha256(
        open(os.path.join(args.out, "tokenizer", "merges.txt"), "rb").read()).hexdigest()
    meta = {
        "lang2id": lang2id, "vocab_size": tok.vocab_size,
        "tokenizer_version": tok_json.get("tokenizer_version"),
        "merges_sha256": merges_sha,
        "max_sub_len": MAX_SUB,
        "counts": {"train": n_tr, "valid": n_va},
        "dirs": [f"{a}->{b}" for a, b, _ in dirs],
        "tokenizer_dir": os.path.join(args.out, "tokenizer"),
        "source": "OPUS: " + ",".join(CORPORA),
    }
    json.dump(meta, open(f"{args.out}/meta.json", "w"), ensure_ascii=False, indent=2)
    print(f"[done] train={n_tr} valid={n_va} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
