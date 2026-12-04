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
import os
import tempfile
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


def _open_stream(url, timeout=60, retries=5):
    """打开镜像流，遇到限流/临时故障退避重试。

    hf-mirror 对连续请求会回 429。原先这里直接 urlopen，一次 429 就把整个方向
    判为"HF 镜像失败"然后回退 OPUS——zh-ko 因此拿到 0 对数据、zh-vi 只剩 ALT 的
    1.1 万对。429 是"等一会儿再来"，不是"没有这个语料"。
    """
    import time
    import urllib.error
    import urllib.request

    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 500, 502, 503, 504):
                wait = min(90, 8 * (2 ** i))       # 8,16,32,64,90
                print(f"  [hf] HTTP {e.code}（限流/临时故障），{wait}s 后重试 "
                      f"{i+1}/{retries}", flush=True)
                time.sleep(wait)
                continue
            raise
        except Exception as e:  # noqa: BLE001  连接重置/超时同样值得重试
            last = e
            wait = min(60, 5 * (2 ** i))
            print(f"  [hf] {type(e).__name__}，{wait}s 后重试 {i+1}/{retries}", flush=True)
            time.sleep(wait)
    raise last if last else RuntimeError("open_stream 失败")


def _iter_parquet(src, cap):
    """按 row group 流式读 parquet，**内存占用与文件大小无关**。

    原先这里是 ``buf = io.BytesIO(resp.read())``：整包读进内存。
    CCMatrix-ja 的 328 MB 包在 arrow 里展开后峰值接近 2 GB，在只有 3 GB 内存的
    机器上直接 OOM（魔搭 32 GB 看不出来，但数据生产不该假设有 32 GB）。
    现在先落盘（磁盘比内存便宜得多），再用 ParquetFile 逐 row group 解，
    内存只和一个 row group 成正比。
    """
    import pyarrow.parquet as pq
    url = _url(src)
    cache = os.path.join(tempfile.gettempdir(), "hf_corpus_cache")
    os.makedirs(cache, exist_ok=True)
    fname = f"{src['repo'].replace('/', '_')}__{os.path.basename(src['path'])}"
    path = os.path.join(cache, fname)
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        print(f"  [hf] 下载 {url}", flush=True)
        tmp = path + ".part"
        resp = _open_stream(url, timeout=120)
        with open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)      # 1 MB 一块，边下边写
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, path)
    else:
        print(f"  [hf] 复用缓存 {fname}", flush=True)

    f = pq.ParquetFile(path)
    # 兼容两种常见结构：struct 列 translation{xx,yy} 或扁平列
    names = list(f.schema_arrow.names)
    a_key, b_key = src["cols"]
    # 只读要用的两列（列式存储下能省一大截 IO 和解码内存）
    cols = [a_key, b_key] if all(c in names for c in (a_key, b_key)) else names
    n = 0
    for rg in range(f.num_row_groups):
        tbl = f.read_row_group(rg, columns=cols)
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
