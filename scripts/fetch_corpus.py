#!/usr/bin/env python3
"""把语料白名单里的大包从 OPUS 拉到 data/raw/。

为什么单独写一个下载器、而不复用 prepare_data.download()：
那份是给"单方向临时取一份"用的，这里是"整批把 4.7 GB 落盘"，需要清单、体积
校验、断点续传和可读的进度。两者共用同一条纪律：**curl + Content-Length 校验 +
.part 原子改名**。绝不用 urllib —— 本机走代理时它会拿到 502 的 2.7 MB 残缺 zip
并当成下载成功，训练跑到一半才发现 zip 损坏（LESSONS P22）。

用法：
    python scripts/fetch_corpus.py --list                 # 看清单和体积
    python scripts/fetch_corpus.py                        # 全部下载
    python scripts/fetch_corpus.py --only unpc-en-zh      # 只下一份
    python scripts/fetch_corpus.py --dir data/raw         # 指定落盘目录
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

# 每个条目 = 一份 OPUS moses 包。pair 用来给 prep 判断方向，mb 是实测体积（2026-12）。
CATALOG = [
    dict(key="unpc-en-zh", pair="zh-en", tier="主源", mb=1465,
         url="https://object.pouta.csc.fi/OPUS-UNPC/v1.0/moses/en-zh.txt.zip",
         note="联合国公文 中英 约 1600 万句对，本批最值钱的一项"),
    dict(key="unpc-ru-zh", pair="zh-ru", tier="主源", mb=1845,
         url="https://object.pouta.csc.fi/OPUS-UNPC/v1.0/moses/ru-zh.txt.zip",
         note="联合国公文 中俄，同量级"),
    dict(key="ccmatrix-de-zh", pair="zh-de", tier="主源", mb=1300,
         url="https://object.pouta.csc.fi/OPUS-CCMatrix/v1/moses/de-zh.txt.zip",
         note="中德唯一海量源（约 1500 万句，挖掘噪声，必须过 sim+LaBSE）"),
    dict(key="news-commentary-de-zh", pair="zh-de", tier="高质量补充", mb=22,
         url="https://object.pouta.csc.fi/OPUS-News-Commentary/v16/moses/de-zh.txt.zip",
         note="新闻评论，人工对齐，约 25 万"),
    dict(key="multiun-de-zh", pair="zh-de", tier="高质量补充", mb=19,
         url="https://object.pouta.csc.fi/OPUS-MultiUN/v1/moses/de-zh.txt.zip",
         note="联合国公文，人工对齐，约 20 万"),
    dict(key="wikimatrix-de-zh", pair="zh-de", tier="高质量补充", mb=13,
         url="https://object.pouta.csc.fi/OPUS-WikiMatrix/v1/moses/de-zh.txt.zip",
         note="网页人工对齐，约 25 万"),
    dict(key="ted-de-zh", pair="zh-de", tier="小包", mb=1,
         url="https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/de-zh.txt.zip",
         note="TED 演讲，约 1.2 万"),
    dict(key="ted-ja-zh", pair="zh-ja", tier="小包", mb=1,
         url="https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/ja-zh.txt.zip",
         note="TED 演讲 中日"),
    dict(key="ted-ko-zh", pair="zh-ko", tier="小包", mb=1,
         url="https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/ko-zh.txt.zip",
         note="TED 演讲 中韩"),
    dict(key="ted-vi-zh", pair="zh-vi", tier="小包", mb=1,
         url="https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/vi-zh.txt.zip",
         note="TED 演讲 中越"),
]

# 走 HF 镜像、不落盘的语料（hf_source.py 流式读），这里只做提示：
HF_NOTE = """\
另有 4 个方向不经过这里，由 scripts/hf_source.py 从 hf-mirror 流式读取（不落盘）：
  zh-ja  larryvrh/CCMatrix-v1-Ja_Zh-filtered   284 万（621 MB）
  zh-ko  traintogpb/aihub-kozh-...-base-1m     100 万（236 MB，MIT）
  zh-vi  thevan2404/zh-vi-translation          6.7 GB，来源不明需强过滤
  zh-en  Helsinki-NLP/opus-100                 100 万（UNPC 拉不到时的兜底）
"""


def human(mb: float) -> str:
    return f"{mb/1024:.2f} GB" if mb >= 1024 else f"{mb:.0f} MB"


def head_size(url: str) -> int:
    """拿远端 Content-Length；拿不到返回 -1（不阻断，只降级为"无校验"）。"""
    try:
        out = subprocess.run(
            ["curl", "-sIL", "--http1.1", "-m", "20", url],
            capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return -1
    for line in reversed(out.splitlines()):
        if line.lower().startswith("content-length:"):
            try:
                return int(line.split(":")[1].strip())
            except ValueError:
                return -1
    return -1


def download(url: str, dst: str) -> bool:
    """断点续传 + 体积校验 + .part 原子改名。返回是否成功。"""
    part = dst + ".part"
    if os.path.exists(dst):
        print(f"    已存在，跳过（{human(os.path.getsize(dst)/2**20)}）")
        return True

    expect = head_size(url)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if expect > 0 and have == expect:
        os.replace(part, dst)
        print("    上次已下完，直接转正")
        return True
    if have:
        print(f"    断点续传：已有 {human(have/2**20)} / {human(expect/2**20) if expect>0 else '?'}")

    t0 = time.time()
    cmd = ["curl", "-L", "--http1.1", "-C", "-", "-o", part,
           "--retry", "5", "--retry-delay", "3",
           "--connect-timeout", "20",
           "--speed-limit", "10240", "--speed-time", "120",   # 2 分钟内低于 10KB/s 就放弃
           "-w", "%{size_download}", url]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except Exception as e:
        print(f"    curl 启动失败: {e}")
        return False
    got = os.path.getsize(part) if os.path.exists(part) else 0
    if r.returncode != 0 and got == 0:
        print(f"    下载失败 rc={r.returncode} {r.stderr.strip()[:160]}")
        return False
    if expect > 0 and got != expect:
        print(f"    体积不符：拿到 {got} 字节，远端 {expect}（保留 .part，可重跑续传）")
        return False
    os.replace(part, dst)
    dt = max(time.time() - t0, 1e-9)
    print(f"    完成 {human(got/2**20)}  {got/2**20/dt:.1f} MB/s")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/raw", help="落盘目录")
    ap.add_argument("--only", default=None, help="只下这些 key（逗号分隔）")
    ap.add_argument("--list", action="store_true", help="只打印清单")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    args = ap.parse_args()

    items = CATALOG
    if args.only:
        want = {k.strip() for k in args.only.split(",") if k.strip()}
        items = [c for c in CATALOG if c["key"] in want]
        miss = want - {c["key"] for c in items}
        if miss:
            print(f"未知 key: {sorted(miss)}")
            return 2

    total = sum(c["mb"] for c in items)
    print(f"{'key':<24}{'pair':<9}{'体积':>10}  说明")
    print("-" * 96)
    for c in items:
        print(f"{c['key']:<24}{c['pair']:<9}{human(c['mb']):>10}  {c['note']}")
    print("-" * 96)
    print(f"合计 {human(total)}   落盘目录 {os.path.abspath(args.dir)}")
    if args.list:
        print()
        print(HF_NOTE)
        return 0

    os.makedirs(args.dir, exist_ok=True)
    free = shutil.disk_usage(args.dir).free / 2**30
    print(f"\n磁盘可用 {free:.1f} GB（本批需约 {total/1024:.1f} GB）")
    if free < total / 1024 * 1.3:
        print("磁盘余量不足 1.3 倍，先清理再跑")
        return 1

    ok, bad = [], []
    for i, c in enumerate(items, 1):
        dst = os.path.join(args.dir, os.path.basename(c["url"]))
        print(f"\n[{i}/{len(items)}] {c['key']}  ({human(c['mb'])})")
        print(f"    {c['url']}")
        if download(c["url"], dst):
            ok.append(c["key"])
        else:
            bad.append(c["key"])

    print("\n" + "=" * 60)
    print(f"成功 {len(ok)}/{len(items)}")
    if bad:
        print(f"失败：{bad}")
        print("重跑同一条命令即可续传（.part 会保留）")
        return 1
    print("下一步：python scripts/prep.py --help  看打包参数")
    return 0


if __name__ == "__main__":
    sys.exit(main())
