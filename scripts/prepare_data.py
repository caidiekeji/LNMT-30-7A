"""下载 OPUS 平行语料 -> 清洗 -> 训练分词器 -> 打包成训练用的 npy。

以英语为枢轴（pivot），把 7 种语言两两 42 个方向压缩成 12 个方向：

    en -> zh / ru / ko / vi / ja / de
    zh / ru / ko / vi / ja / de -> en

这在小模型上是必须的：42 个方向意味着每个方向分到的数据和参数只有 1/3.5，
而 3M 参数根本喂不饱。

示例：
    python scripts/prepare_data.py --out data/processed --vocab-size 16384 \
        --pairs en-zh,en-ru,en-ko,en-vi,en-ja,en-de --corpora Tatoeba,TED2020,QED \
        --max-pairs 300000
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import random
import sys
import urllib.request
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tokenizer import BOS, EOS, train_bpe  # noqa: E402

OPUS = "https://object.pouta.csc.fi/OPUS-{corpus}/{version}/moses/{pair}.txt.zip"
VERSIONS = {
    "Tatoeba": "v2023-04-12",
    "TED2020": "v1",
    "QED": "v2.0a",
    "XLEnt": "v1.2",
    "WikiMatrix": "v1",
    "OpenSubtitles": "v2018",
    "GlobalVoices": "v2018q4",
    "News-Commentary": "v16",
    "UNPC": "v1.0",
    "MultiUN": "v1",
}
LANG_ALIASES = {"zh": ["zh_cn", "zh"], "ko": ["ko", "kor"], "ja": ["ja", "jpn"]}
LANGS = ["en", "zh", "ru", "ko", "vi", "ja", "de"]


def candidates(lang: str):
    return LANG_ALIASES.get(lang, [lang])


def _remote_size(url: str) -> int:
    """HEAD 拿 Content-Length；拿不到返回 -1（不阻断下载，只是无法校验）。"""
    try:
        out = subprocess.run(["curl", "-sIL", "-m", "30", url],
                             capture_output=True, text=True).stdout
        sizes = [int(m) for m in re.findall(r"(?i)^content-length:\s*(\d+)", out, re.M)]
        return sizes[-1] if sizes else -1
    except Exception:  # noqa: BLE001
        return -1


def download(url: str, dst: str, retries: int = 3) -> bool:
    """下到 .part 再原子改名，并按 Content-Length 校验。

    早先用 ``urllib.request.urlretrieve`` + "文件 >1024 字节就算下载完成"：
    本机走 HTTP 代理时 urllib 会 502，留下一个 2.7 MB 的残缺 zip，而校验逻辑
    认为"够大了"直接跳过，于是 zipfile 打不开、静默返回空语料 —— 表现为
    "这个语料库是空的"，实际是下载坏了。curl 在本机可用，改用它。
    """
    want = _remote_size(url)
    if os.path.exists(dst) and want > 0 and os.path.getsize(dst) == want:
        return True
    if os.path.exists(dst) and want <= 0 and os.path.getsize(dst) > 1024:
        return True
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    for attempt in range(retries):
        tmp = dst + ".part"
        print(f"[dl] {url}  -> {dst}" + (f"  ({want/2**20:.0f} MB)" if want > 0 else ""))
        # --speed-limit/--speed-time：90 秒内均速低于 30 KB/s 直接放弃。
        # 实测对象存储在国内约 5–50 KB/s，UNPC 中英包 1.53 GB 要跑几小时；
        # 不设闸门的话训练会静默卡在这里，看起来像"卡死"而不是"在下慢包"。
        r = subprocess.run(["curl", "-L", "--fail", "--retry", "2", "-m", "3600",
                            "--speed-limit", "30000", "--speed-time", "90",
                            "-o", tmp, url], capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(tmp):
            got = os.path.getsize(tmp)
            if want <= 0 or got == want:
                os.replace(tmp, dst)
                return True
            print(f"[dl] 大小不符 {got} != {want}，第 {attempt+1} 次重试")
        else:
            print(f"[dl] curl rc={r.returncode} {r.stderr.strip()[:160]}")
            if want > 50 * 2**20:
                print(f"[dl] 该包 {want/2**20:.0f} MB 太大且直连过慢（国内约 5–50 KB/s）。\n"
                      f"     两个选择：\n"
                      f"       ① 在国际带宽机器上跑同一命令，再把 data/raw/*.zip 拷过来（推荐，能用满 1,600 万对）；\n"
                      f"       ② 去掉 --corpora 里的 UNPC，改用 HF 镜像 —— 那是 opus-100 混合采样，\n"
                      f"          质量低于纯 UNPC，且已经掺了字幕类语料。")
        if os.path.exists(tmp):
            os.remove(tmp)
    return False


def fetch_pair(corpus: str, a: str, b: str, raw_dir: str, cap: int | None = None):
    """Return (lines_a, lines_b) or ([], []) if unavailable.

    ``cap`` 限制读取行数（None = 全读）。**必须传 cap**：UNPC 中英解压后
    英文 2.75 GB + 中文 2.14 GB，整包 ``z.read()`` 在本机 3 GB 内存上直接 OOM。
    """
    for ca in candidates(a):
        for cb in candidates(b):
            # OPUS 的 pair 名按字母序（de-en 而不是 en-de），两种顺序都试
            for pair in (f"{ca}-{cb}", f"{cb}-{ca}"):
                ok = _try_pair(corpus, ca, cb, pair, raw_dir, cap=cap)
                if ok[0]:
                    return ok
    return [], []
def _try_pair(corpus, ca, cb, pair, raw_dir, cap=None):
    url = OPUS.format(corpus=corpus, version=VERSIONS[corpus], pair=pair)
    zpath = os.path.join(raw_dir, f"{corpus}.{pair}.zip")
    if not download(url, zpath):
        return [], []
    try:
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
            fa = next((n for n in names if n.endswith(f".{ca}") and "README" not in n), None)
            fb = next((n for n in names if n.endswith(f".{cb}") and "README" not in n), None)
            if not fa or not fb:
                return [], []
            # 流式逐行读：zipfile 的 open() 只解压当前行所在的块，内存占用与语料总量无关。
            A, B = [], []
            with z.open(fa) as f_a, z.open(fb) as f_b:
                for la, lb in zip(f_a, f_b):
                    A.append(la.decode("utf-8", "replace").rstrip("\r\n"))
                    B.append(lb.decode("utf-8", "replace").rstrip("\r\n"))
                    if cap and len(A) >= cap:
                        break
        if A and B and len(A) == len(B):
            return A, B
    except Exception as e:  # noqa: BLE001
        print(f"[zip] {corpus} {pair}: {e}")
    return [], []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--pairs", default="en-zh,en-ru,en-ko,en-vi,en-ja,en-de")
    ap.add_argument("--corpora", default="TED2020,QED,WikiMatrix")
    ap.add_argument("--max-pairs", type=int, default=300_000, help="每个方向的上限")
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--valid-size", type=int, default=1000, help="每个方向的验证集句数")
    ap.add_argument("--bpe-sample-lines", type=int, default=3_000_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.raw, exist_ok=True)

    dirs = []   # (src_lang, tgt_lang, [(s, t), ...])
    for pair in args.pairs.split(","):
        a, b = pair.split("-")
        collected = []
        for corpus in args.corpora.split(","):
            A, B = fetch_pair(corpus, a, b, args.raw)
            if not A:
                continue
            seen = set()
            for s, t in zip(A, B):
                c = clean_pair(s, t)
                if not c:
                    continue
                h = hashlib.md5((c[0] + "\u0001" + c[1]).encode()).digest()[:8]
                if h in seen:
                    continue
                seen.add(h)
                collected.append(c)
                if len(collected) >= args.max_pairs * 4:
                    break
            print(f"[{pair}] +{corpus}: {len(collected)} candidate pairs")
            if len(collected) >= args.max_pairs * 4:
                break
        rng.shuffle(collected)
        collected = collected[: args.max_pairs]
        if not collected:
            print(f"[warn] {pair}: no data, skipped")
            continue
        dirs.append((a, b, collected))
        dirs.append((b, a, [(t, s) for s, t in collected]))

    if not dirs:
        raise SystemExit("no data downloaded — check network or corpus names")

    lang2id = {l: i for i, l in enumerate(LANGS)}
    tok_dir = os.path.join(args.out, "tokenizer")
    bpe_corpus = os.path.join(args.out, "bpe_corpus.txt")
    with open(bpe_corpus, "w", encoding="utf-8") as f:
        n = 0
        for _, _, pairs in dirs[::2]:
            for s, t in pairs:
                f.write(s + "\n" + t + "\n")
                n += 2
                if n >= args.bpe_sample_lines:
                    break
            if n >= args.bpe_sample_lines:
                break
    tok = train_bpe([bpe_corpus], args.vocab_size, tok_dir,
                    max_lines=args.bpe_sample_lines, max_words=80_000)

    def pack(name, rows):
        src_ids, src_off = [], [0]
        tgt_ids, tgt_off = [], [0]
        langs = []
        for s_lang, t_lang, pairs in rows:
            for s, t in pairs:
                si = tok.encode(s, add_bos=False, add_eos=True)
                ti = tok.encode(t, add_bos=True, add_eos=True)
                src_ids.extend(si)
                src_off.append(len(src_ids))
                tgt_ids.extend(ti)
                tgt_off.append(len(tgt_ids))
                langs.append((lang2id[s_lang], lang2id[t_lang]))
        np.save(f"{args.out}/{name}.src.npy", np.asarray(src_ids, dtype=np.uint16))
        np.save(f"{args.out}/{name}.src_off.npy", np.asarray(src_off, dtype=np.int64))
        np.save(f"{args.out}/{name}.tgt.npy", np.asarray(tgt_ids, dtype=np.uint16))
        np.save(f"{args.out}/{name}.tgt_off.npy", np.asarray(tgt_off, dtype=np.int64))
        np.save(f"{args.out}/{name}.langs.npy", np.asarray(langs, dtype=np.uint8))
        return len(langs)

    train_rows, valid_rows = [], []
    for s_lang, t_lang, pairs in dirs:
        v = min(args.valid_size, max(1, len(pairs) // 20))
        valid_rows.append((s_lang, t_lang, pairs[:v]))
        train_rows.append((s_lang, t_lang, pairs[v:]))

    n_train = pack("train", train_rows)
    n_valid = pack("valid", valid_rows)

    meta = {"lang2id": lang2id, "vocab_size": tok.vocab_size,
            "pairs": [f"{a}->{b}" for a, b, _ in dirs],
            "train": n_train, "valid": n_valid, "tokenizer_dir": tok_dir}
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[done] train={n_train} valid={n_valid} vocab={tok.vocab_size} -> {args.out}")

if __name__ == "__main__":
    print("本模块只提供 fetch_pair / download，不再自己产数据集。")
    print("数据生产请用： python scripts/prep.py --out data/v3 --pairs zh-en,zh-ru")
    raise SystemExit(2)
