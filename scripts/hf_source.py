"""国内镜像（hf-mirror.com）平行语料读取器。

为什么需要这个：
    魔搭数据集（modelscope.cn）不托管机器翻译平行语料，搜 opus / 平行语料 / wmt
    返回的全是 LLM 指令数据、中文维基、语音语料，没有可用句对。
    而 OPUS 官方站（object.pouta.csc.fi，芬兰）在国内实测只有 5KB/s，
    1.5GB 的中英包要下三天。

    实测 hf-mirror.com 是 27-38MB/s（同一个 1.5GB 只要 40 秒），
    而且镜像上还有几份比 OPUS 更干净的中文直连语料（AIHub 韩中、CCMatrix 日中）。

用法：
    from hf_source import iter_pairs
    for s, t in iter_pairs("zh", "ko", cap=750_000):
        ...

约定：返回值统一是 (中文, 目标语) 顺序，由 prep.py 决定要不要反向。
"""
from __future__ import annotations

import csv
import io
import zipfile

HF = "https://hf-mirror.com/datasets/{repo}/resolve/main/{path}"

# 每个语种对可用的国内镜像源，按质量排序（官方语料 -> 挖掘语料）
SOURCES = {
    ("zh", "en"): [
        dict(repo="Helsinki-NLP/opus-100", path="en-zh/train-00000-of-00001.parquet",
             kind="parquet", cols=("zh", "en"),
             corpus="opus-100", mined=True),
    ],
    ("zh", "ko"): [
        # AIHub 韩中翻译（韩国政府语料库），比 OPUS 的 zh-ko 干净得多
        dict(repo="traintogpb/aihub-kozh-translation-integrated-base-1m", path="train.csv",
             kind="csv", cols=("zh", "ko"),
             corpus="AIHub", mined=False),
    ],
    ("zh", "ja"): [
        dict(repo="larryvrh/CCMatrix-v1-Ja_Zh-filtered",
             path="data/train-00000-of-00002-739bbfaf551c350f.parquet",
             kind="parquet", cols=("zh", "ja"),
             corpus="CCMatrix", mined=True),
        dict(repo="larryvrh/CCMatrix-v1-Ja_Zh-filtered",
             path="data/train-00001-of-00002-4fdf27994637b32a.parquet",
             kind="parquet", cols=("zh", "ja"),
             corpus="CCMatrix", mined=True),
    ],
    ("zh", "vi"): [
        # 二次加工语料，来源不明，靠闸门 + LaBSE 兜底
        dict(repo="thevan2404/zh-vi-translation", path="train.csv", kind="csv", cols=("zh", "vi"),
             corpus="kaihe", mined=True),
    ],
    # zh-de / zh-ru：镜像上没有可用源（DAComp 是评测基准不是语料，已剔除），
    # 改用本机预筛包 data/ship/*.tsv（由国际带宽好的机器下 OPUS 后过闸门）
}
#
# **corpus / mined 这两个字段不是装饰。**
# collect() 靠 ``sources & MINED`` 决定要不要跑 LaBSE 语义过滤。原先这里只有
# repo/path，collect() 统一记成 "hf-mirror"，这个标签不在 MINED 里，于是
# zh-ja 的 CCMatrix（网页挖掘）和 zh-vi 的 kaihe（网文）全部被当成"人工对齐"、
# 跳过了语义过滤，挖掘噪声直接进训练集；日志还会打印"全为人工对齐"这种
# 完全相反的结论。现在把语料身份一路带到 collect() 里。

DESC = {
    ("zh", "en"): "opus-100 中英 100 万",
    ("zh", "ko"): "AIHub 韩中 100 万（官方）",
    ("zh", "ja"): "CCMatrix 日中 284 万",
    ("zh", "vi"): "zh-vi 二次加工（需过滤）",
}


def _url(src):
    return HF.format(repo=src["repo"], path=src["path"])


def _open_stream(url, timeout=60):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    return urllib.request.urlopen(req, timeout=timeout)


def _iter_parquet(src, cap):
    """流式读 parquet：按 row group 解，读到 cap 就停（不落盘，省 137MB-330MB 盘）。"""
    import pyarrow.parquet as pq
    url = _url(src)
    print(f"  [hf] {url}", flush=True)
    resp = _open_stream(url)
    buf = io.BytesIO(resp.read())
    f = pq.ParquetFile(buf)
    # 兼容两种常见结构：struct 列 translation{xx,yy} 或扁平列
    names = [n for n in f.schema_arrow.names]
    a_key, b_key = src["cols"]
    n = 0
    for rg in range(f.num_row_groups):
        tbl = f.read_row_group(rg, columns=names)
        for row in tbl.to_pylist():
            if a_key in row and b_key in row:
                a, b = row[a_key], row[b_key]
            else:
                tr = row.get("translation") or {}
                a, b = tr.get(a_key), tr.get(b_key)
            if not a or not b:
                continue
            yield str(a), str(b)
            n += 1
            if n >= cap:
                return


def _iter_csv(src, cap):
    """流式读 csv：边下边解析，够数就断开，1.7GB 也不用等全下完。"""
    url = _url(src)
    print(f"  [hf] {url}", flush=True)
    resp = _open_stream(url)
    a_key, b_key = src["cols"]
    n = 0
    text = io.TextIOWrapper(resp, encoding="utf-8", errors="replace", newline="")
    reader = csv.DictReader(text)
    if not reader.fieldnames:
        return
    for row in reader:
        a, b = row.get(a_key), row.get(b_key)
        if not a or not b:
            continue
        yield a.strip(), b.strip()
        n += 1
        if n >= cap:
            return


def _iter_zip(src, cap):
    """zip 包（DAComp 是文章级 JSON，按行切句后配对；结构不认识就跳过）。"""
    import json
    url = _url(src)
    print(f"  [hf] {url}", flush=True)
    resp = _open_stream(url, timeout=120)
    buf = io.BytesIO(resp.read())
    zf = zipfile.ZipFile(buf)
    a_key, b_key = src["cols"]
    n = 0
    for info in zf.infolist():
        if info.is_dir() or not info.filename.endswith((".jsonl", ".json", ".tsv")):
            continue
        raw = zf.read(info)
        for line in raw.decode("utf-8", "replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            pairs = obj.get("pairs") or obj.get("segments") or []
            for p in pairs if isinstance(pairs, list) else []:
                a = p.get(a_key) or p.get("src")
                b = p.get(b_key) or p.get("tgt")
                if a and b:
                    yield str(a), str(b)
                    n += 1
                    if n >= cap:
                        return


_READERS = {"parquet": _iter_parquet, "csv": _iter_csv, "zip": _iter_zip}


def has_source(a, b):
    return (a, b) in SOURCES or (b, a) in SOURCES


def corpus_names(a, b):
    """这个方向在镜像上有哪些语料（"CCMatrix" / "kaihe" / …）。
    collect() 拿它写进 sources，决定要不要跑 LaBSE 过滤。"""
    key = (a, b) if (a, b) in SOURCES else (b, a)
    return sorted({s.get("corpus", "unknown") for s in SOURCES.get(key, [])})


def is_mined(a, b):
    """镜像源的任一条是挖掘/二次加工语料就算 True。"""
    key = (a, b) if (a, b) in SOURCES else (b, a)
    return any(s.get("mined", True) for s in SOURCES.get(key, []))


def iter_pairs(a, b, cap=1_500_000):
    """按 (zh, xx) 约定产出句对；a/b 顺序反过来也支持。"""
    key = (a, b) if (a, b) in SOURCES else (b, a)
    if key not in SOURCES:
        return
    swap = key != (a, b)
    got = 0
    for src in SOURCES[key]:
        reader = _READERS[src["kind"]]
        for s, t in reader(src, cap - got):
            yield (t, s) if swap else (s, t)
            got += 1
        if got >= cap:
            return
