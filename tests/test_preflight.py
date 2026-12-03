"""开训体检的"防呆"测试：证明 src/preflight.py 真的会拦住会白跑的那几种情况。

    python tests/test_preflight.py

五个用例，前一个必须过，后四个必须被拦：
  1. 正常数据                      -> 通过
  2. meta 声称切分版本是 v3.0       -> 拦（数据集来自旧分词器）
  3. merges.txt 被换掉（sha 不符）  -> 拦（词表文件与记录不一致）
  4. 用"逐字切"分词器生成的数据     -> 拦（中文多字 token 占比恒为 0.000，这正是 v2 的病根）
  5. valid 里混进 &quot; 实体          -> 拦（抓取残留没清洗，评测尺子被污染）

第 4 条是关键：它不依赖任何声明，直接量 tokens/字符。就算有人把版本号改成 v3.2，
只要数据是逐字切出来的，压缩率就骗不过去。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.preflight import check_data
from src.tokenizer import LANGS, TOKENIZER_VERSION, train_bpe

# 用真实语料（data/ship/zh-de.tsv）构造夹具，而不是手写几个句子：
# 手写句子 + 小词表会让中文退化成字节级（2.31 tokens/字符），压缩率判据就失去可比性。
# 真实语料 + 6k 词表得到的中文压缩率在 0.8 上下，和线上 32k 词表的 0.55-0.61 同量级。
SHIP = os.path.join(ROOT, "data", "ship", "zh-de.tsv")


def load_real(n_pairs=900):
    zh, xx = [], []
    if not os.path.exists(SHIP):
        return None
    with open(SHIP, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            a, b = parts
            if len(a) < 15 or len(b) < 20:
                continue
            # a 必须是中文
            if sum(1 for ch in a if "\u4e00" <= ch <= "\u9fff") < len(a) * 0.4:
                continue
            zh.append(a); xx.append(b)
            if len(zh) >= n_pairs:
                break
    return zh, xx


def train_tok(tmp, per_char=False, vocab=6000):
    got = load_real(6000)
    if got is None:
        raise SystemExit("缺 data/ship/zh-de.tsv，无法构造真实夹具")
    zh, xx = got
    corpus = os.path.join(tmp, "c.txt")
    with open(corpus, "w", encoding="utf-8") as f:
        for a, b in zip(zh, xx):
            if per_char:      # 模拟 v2：每个汉字单独成 piece，BPE 学不到跨字合并
                a = "".join(ch if not ("\u3400" <= ch <= "\u9fff") else f" {ch} " for ch in a)
            f.write(a + "\n"); f.write(b + "\n")
    return train_bpe([corpus], vocab, os.path.join(tmp, "tokenizer"), max_lines=None, max_words=400000)


def build(tmp, tok, n_per_dir=40, version=TOKENIZER_VERSION):
    got = load_real(900)
    if got is None:
        raise SystemExit("缺 data/ship/zh-de.tsv，无法构造真实夹具")
    zh, xx = got
    tr_pairs = list(zip(zh[:480], xx[:480]))
    va_pairs = list(zip(zh[480:672], xx[480:672]))
    src, so, tgt, to, langs = [], [0], [], [0], []

    def add(sl, tl, a, b):
        si, ti = tok.encode(a), tok.encode(b)
        src.extend(si); so.append(len(src))
        tgt.extend([1] + ti + [2]); to.append(len(tgt))
        langs.append((sl, tl))

    for i, sl in enumerate(range(len(LANGS))):
        for tl in range(len(LANGS)):
            if sl == tl:
                continue
            for k in range(n_per_dir):
                z, x = tr_pairs[(i * 7 + k) % len(tr_pairs)]
                # 源/目标按真实语种取文本，否则 de->zh 的"源"会是中文，压缩率判据被喂错数据
                a = z if LANGS[sl] == "zh" else x
                b = z if LANGS[tl] == "zh" else x
                add(sl, tl, a, b)
    n_tr = len(langs)
    np.save(f"{tmp}/train.src.npy", np.asarray(src, dtype=np.uint16))
    np.save(f"{tmp}/train.src_off.npy", np.asarray(so, dtype=np.int64))
    np.save(f"{tmp}/train.tgt.npy", np.asarray(tgt, dtype=np.uint16))
    np.save(f"{tmp}/train.tgt_off.npy", np.asarray(to, dtype=np.int64))
    np.save(f"{tmp}/train.langs.npy", np.asarray(langs, dtype=np.uint8))

    src, so, tgt, to, langs = [], [0], [], [0], []
    for i, sl in enumerate(range(len(LANGS))):
        for tl in range(len(LANGS)):
            if sl == tl:
                continue
            for k in range(max(4, n_per_dir // 4)):
                z, x = va_pairs[(i * 3 + k) % len(va_pairs)]
                a = z if LANGS[sl] == "zh" else x
                b = z if LANGS[tl] == "zh" else x
                add(sl, tl, a, b)
    np.save(f"{tmp}/valid.src.npy", np.asarray(src, dtype=np.uint16))
    np.save(f"{tmp}/valid.src_off.npy", np.asarray(so, dtype=np.int64))
    np.save(f"{tmp}/valid.tgt.npy", np.asarray(tgt, dtype=np.uint16))
    np.save(f"{tmp}/valid.tgt_off.npy", np.asarray(to, dtype=np.int64))
    np.save(f"{tmp}/valid.langs.npy", np.asarray(langs, dtype=np.uint8))
    sha = hashlib.sha256(open(f"{tmp}/tokenizer/merges.txt", "rb").read()).hexdigest()
    json.dump({"lang2id": {l: i for i, l in enumerate(LANGS)}, "vocab_size": tok.vocab_size,
               "tokenizer_version": version, "merges_sha256": sha,
               "counts": {"train": n_tr, "valid": len(langs)}},
              open(f"{tmp}/meta.json", "w"), ensure_ascii=False)
    return n_tr


def expect(name, fn, should_pass):
    try:
        fn()
        got = True
        msg = ""
    except SystemExit as e:
        got = False
        msg = str(e).splitlines()[0]
    ok = (got == should_pass)
    print(("  [OK]   " if ok else "  [FAIL] ") + name +
          ("" if got else f"   -> {msg[:90]}"))
    return ok


def main():
    if not os.path.exists(SHIP):
        print(f"[SKIP] 缺 {SHIP}（预筛语料，体积大不随源码包分发）。")
        print("       先跑 scripts/prep.py 生成 data/v3，或解压 data/ship 后再跑本测试；")
        print("       在此之前，这套闸门测试的结论不算已验证。")
        return 0
    ok = True
    # 1. 正常
    t1 = tempfile.mkdtemp(prefix="pf1_")
    tok = train_tok(t1)
    build(t1, tok)
    print(f"\n1) 正常数据（词表 {TOKENIZER_VERSION}）")
    ok &= expect("通过", lambda: check_data(t1, min_per_dir=10, verbose=False), True)

    # 2. 版本伪造
    t2 = tempfile.mkdtemp(prefix="pf2_")
    shutil.copytree(t1, t2, dirs_exist_ok=True)
    m = json.load(open(f"{t2}/meta.json"))
    m["tokenizer_version"] = "v3.0"
    json.dump(m, open(f"{t2}/meta.json", "w"))
    print("\n2) 数据集 meta 声称切分版本是 v3.0")
    ok &= expect("被拦", lambda: check_data(t2, min_per_dir=10, verbose=False), False)

    # 3. merges 被换
    t3 = tempfile.mkdtemp(prefix="pf3_")
    shutil.copytree(t1, t3, dirs_exist_ok=True)
    with open(f"{t3}/tokenizer/merges.txt", "a", encoding="utf-8") as f:
        f.write("300 301\n")
    print("\n3) merges.txt 被替换（sha256 与记录不符）")
    ok &= expect("被拦", lambda: check_data(t3, min_per_dir=10, verbose=False), False)

    # 4. 逐字切的数据（版本号故意写对，靠实测压缩率抓）
    t4 = tempfile.mkdtemp(prefix="pf4_")
    tok4 = train_tok(t4, per_char=True)
    build(t4, tok4)
    print("\n4) 逐字切分词器生成的数据（版本号写对，只靠压缩率抓）")
    ok &= expect("被拦", lambda: check_data(t4, min_per_dir=10, verbose=False), False)

    # 5. valid 里混进未清洗的 HTML 实体（train 集干净，只有 valid 脏）
    t5 = tempfile.mkdtemp(prefix="pf5_")
    shutil.copytree(t1, t5, dirs_exist_ok=True)
    ids = np.load(f"{t5}/valid.src.npy")
    offs = np.load(f"{t5}/valid.src_off.npy")
    bad = np.asarray(tok.encode('&quot; 未清洗的抓取残留', add_bos=False, add_eos=True),
                     dtype=ids.dtype)
    first = int(offs[1] - offs[0])
    new = np.concatenate([bad, ids[offs[1]:]])
    o2 = offs.copy()
    o2[1] = len(bad)
    o2[2:] = offs[2:] + (len(bad) - first)
    np.save(f"{t5}/valid.src.npy", new)
    np.save(f"{t5}/valid.src_off.npy", o2)
    print("\n5) valid 里混进 &quot; 实体（train 干净）")
    ok &= expect("被拦", lambda: check_data(t5, min_per_dir=10, verbose=False), False)

    print("\n" + "=" * 60)
    if ok:
        print("[PASS] 5/5：体检能过正常数据，也能拦住四种会白跑的输入")
        return 0
    print("[FAIL] 体检没有按预期工作")
    return 1


if __name__ == "__main__":
    sys.exit(main())
