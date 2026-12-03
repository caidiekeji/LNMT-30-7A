"""构建**独立测试集**（不来自训练用的 OPUS 语料），用于真正的泛化评测。

训练/验证数据都来自 OPUS（UNPC / MultiUN / News-Commentary / TED2020 / EMEA / QED / WikiMatrix）。
在同一批语料里切出来的 valid 只能证明"没记错"，证明不了"会翻译"。这里用
**Tatoeba**（社区语料，来源与领域都不同，CC-BY）建 12 个方向各 N 句的测试集。

    python scripts/fetch_heldout.py --out data/heldout --tokenizer data/v3/tokenizer \
        --pairs zh-en,zh-de,zh-ru,zh-ko,zh-ja,zh-vi --n 800

实现要点：
  * 只下载「按语言导出的句表」+「该语言对的链接表」，zh-en 约 25 MB，不需要整站 dump；
  * 编码复用**训练用的同一个分词器**（必须！否则 token id 对不上）；
  * 主动剔除与训练集重复的句子：抽样解码训练 pack，得到文本集合后做硬过滤；
  * 只用于评测，不参与训练；`preflight` 见到 `test` split 会单独标注来源。

Tatoeba 的领域是日常口语、句子偏短，和 OPUS 的新闻/联合国文本不同 —— 这正是它的价值：
两个分数一起看，能区分"在同一语料上过拟合"和"真的会翻译"。
"""

from __future__ import annotations

import argparse
import bz2
import json
import os
import re
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tokenizer import BPETokenizer, LANGS  # noqa: E402

BASE = "https://downloads.tatoeba.org/exports/per_language"
# Tatoeba 的语种代码与项目 LANGS 的映射
TAT = {"zh": "cmn", "en": "eng", "de": "deu", "ru": "rus", "ko": "kor", "ja": "jpn", "vi": "vie"}
CJK = re.compile(r"[\u3400-\u9fff]")
KANA = re.compile(r"[\u3040-\u30ff]")
HANGUL = re.compile(r"[\uac00-\ud7af]")


def fetch(url: str, path: str) -> str:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"  [get] {url}", flush=True)
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)
    return path


def read_sentences(path: str) -> dict:
    """Tatoeba 句表：id \t lang \t text"""
    out = {}
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                out[parts[0]] = parts[2]
    return out


def read_links(path: str):
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                yield parts[0], parts[1]


def target_ok(lang: str, s: str) -> bool:
    if lang == "zh":
        return len(CJK.findall(s)) >= max(2, 0.4 * len(s))
    if lang == "ja":
        return len(KANA.findall(s)) >= 2 and len(CJK.findall(s)) <= 0.9 * len(s)
    if lang == "ko":
        return len(HANGUL.findall(s)) >= max(2, 0.3 * len(s))
    return len(CJK.findall(s)) == 0 and len(s) >= 8


def train_texts(data_dir: str, n: int = 3000) -> set:
    """抽样解码训练集，用于剔除与训练重复的测试句。"""
    tok = BPETokenizer.load(f"{data_dir}/tokenizer")
    seen = set()
    try:
        ds_src = np.load(f"{data_dir}/train.src.npy")
        ds_off = np.load(f"{data_dir}/train.src_off.npy")
    except FileNotFoundError:
        return seen
    step = max(1, len(ds_off) // n)
    for i in range(0, len(ds_off) - 1, step):
        ids = ds_src[ds_off[i]:ds_off[i + 1]]
        seen.add(tok.decode(ids.tolist()).strip())
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/heldout")
    ap.add_argument("--tokenizer", default="data/v3/tokenizer", help="必须与训练用同一个分词器")
    ap.add_argument("--train-data", default="data/v3", help="用于排除与训练重复的句子")
    ap.add_argument("--pairs", default="zh-en,zh-de,zh-ru,zh-ko,zh-ja,zh-vi")
    ap.add_argument("--n", type=int, default=800, help="每方向句数")
    ap.add_argument("--raw", default="data/tatoeba")
    ap.add_argument("--max-words", type=int, default=60, help="超长句不要（Tatoeba 长句多是拼接）")
    args = ap.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    lang2id = {l: i for i, l in enumerate(LANGS)}
    banned = train_texts(args.train_data)

    src_ids, src_off, tgt_ids, tgt_off, langs = [], [0], [], [0], []
    stats = {}
    for pair in args.pairs.split(","):
        a, b = pair.split("-")
        la, lb = TAT[a], TAT[b]
        link = fetch(f"{BASE}/{la}/{la}-{lb}_links.tsv.bz2", f"{args.raw}/{la}-{lb}.links.bz2")
        sa = fetch(f"{BASE}/{la}/{la}_sentences.tsv.bz2", f"{args.raw}/{la}.sent.bz2")
        sb = fetch(f"{BASE}/{lb}/{lb}_sentences.tsv.bz2", f"{args.raw}/{lb}.sent.bz2")
        A, B = read_sentences(sa), read_sentences(sb)
        got = 0
        for ida, idb in read_links(link):
            if got >= args.n * 2:
                break
            x, y = A.get(ida), B.get(idb)
            if not x or not y:
                continue
            x, y = x.strip(), y.strip()
            if not (6 <= len(x) <= 200) or not (6 <= len(y) <= 200):
                continue
            if len(x.split()) > args.max_words or len(y.split()) > args.max_words:
                continue
            if not target_ok(a, x) or not target_ok(b, y):
                continue
            if x in banned or y in banned:      # 与训练语料重复的直接丢
                continue
            for sl, tl, s, t in ((a, b, x, y), (b, a, y, x)):
                si = tok.encode(s, add_bos=False, add_eos=True)
                ti = tok.encode(t, add_bos=True, add_eos=True)
                if len(si) > 248 or len(ti) > 248:
                    continue
                src_ids.extend(si); src_off.append(len(src_ids))
                tgt_ids.extend(ti); tgt_off.append(len(tgt_ids))
                langs.append((lang2id[sl], lang2id[tl]))
            got += 1
        stats[pair] = got
        print(f"  [{pair}] {got} 对", flush=True)

    os.makedirs(args.out, exist_ok=True)
    # 把分词器一起放进测试集目录：eval 只认 {data}/tokenizer，测试集必须自包含，
    # 否则换了机器就"找不到 merges.txt"（这就是刚才实际踩到的坑）。
    import shutil
    if os.path.abspath(args.tokenizer) != os.path.abspath(f"{args.out}/tokenizer"):
        shutil.copytree(args.tokenizer, f"{args.out}/tokenizer", dirs_exist_ok=True)
    for name, arr, dt in (("test.src", src_ids, np.uint16), ("test.src_off", src_off, np.int64),
                          ("test.tgt", tgt_ids, np.uint16), ("test.tgt_off", tgt_off, np.int64),
                          ("test.langs", langs, np.uint8)):
        np.save(f"{args.out}/{name}.npy", np.asarray(arr, dtype=dt))
    meta = {"lang2id": lang2id, "vocab_size": tok.vocab_size, "counts": {"test": len(langs)},
            "source": "Tatoeba（独立于训练用的 OPUS 语料）", "pairs": stats,
            "tokenizer_version": json.load(open(os.path.join(args.tokenizer, "tokenizer.json"))).get("tokenizer_version")}
    json.dump(meta, open(f"{args.out}/meta.json", "w"), ensure_ascii=False, indent=2)
    print(f"[done] test={len(langs)} 句 -> {args.out}", flush=True)
    print("  评测：python -m src.evaluate --ckpt runs/v3/best.pt --data "
          f"{args.out} --split test --n 200 --beam 4", flush=True)


if __name__ == "__main__":
    main()
