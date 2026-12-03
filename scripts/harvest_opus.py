"""把 opus 原站的 zip 语料在本机（国际带宽好）过闸门，产出极小的 tsv，再上传 CDN。

原因：魔搭实例在境内，直连 object.pouta.csc.fi 实测 5KB/s；
本机实测 14MB/s。1.9GB 的 UNPC ru-zh 本机 2 分钟下完，
过完闸门只剩几十 MB，上传后实例几秒就能拿到。

用法：
    python scripts/harvest_opus.py --zip /tmp/opus/UNPC_v1.0_moses_ru-zh.txt.zip \
        --lang ru --out data/ship/zh-ru.tsv --cap 600000
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import gate, is_zh  # noqa: E402


def read_lines(zf, name):
    with zf.open(name) as f:
        for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
            yield line.rstrip("\n")


def pick(zf, lang):
    """在 zip 里挑出中文文件和其他语言文件（opus 命名：Corpus.pair.lang）。"""
    names = [n for n in zf.namelist() if not n.endswith("/")]
    zh = next(n for n in names if n.endswith(".zh") or n.endswith("zh_cn"))
    other = next(n for n in names if n.endswith("." + lang) or n.endswith("_" + lang))
    return zh, other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--lang", required=True, help="目标语，如 ru / de / ko")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=600_000)
    ap.add_argument("--dedup-src", action="store_true", default=True)
    args = ap.parse_args()

    zf = zipfile.ZipFile(args.zip)
    zh_name, other_name = pick(zf, args.lang)
    print(f"[in] {os.path.basename(zh_name)} + {os.path.basename(other_name)}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    seen = set()
    n = kept = 0
    with open(args.out, "w", encoding="utf-8") as fo:
        for s, t in zip(read_lines(zf, zh_name), read_lines(zf, other_name)):
            n += 1
            s, t = s.strip(), t.strip()
            if not s or not t:
                continue
            if args.dedup_src:
                h = hash(s[:60])
                if h in seen:
                    continue
                seen.add(h)
            if not gate(s, t, args.lang):
                continue
            fo.write(s + "\t" + t + "\n")
            kept += 1
            if kept >= args.cap:
                break
            if n % 500_000 == 0:
                print(f"  ...{n} 行 / 留 {kept}", flush=True)
    print(f"[out] {args.out}: 读 {n} 行，留 {kept} 对，{os.path.getsize(args.out)/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
