"""语料注册表一致性测试（不联网，秒级）。

为什么需要这一份：`audit_v3.py` 的 24 条全部通过，但 `start.sh` 第 3 步仍然
会崩——因为它测的是模型/解码/指标，**没有一条覆盖"数据生产入口能不能跑"**。

2026-12 的真实事故：
    prep.CORPORA      = [..., "EMEA", "QED", "WikiMatrix", "CCMatrix"]
    prepare_data.VERSIONS 里没有 EMEA / CCMatrix
    → collect() 遍历到 EMEA → _try_pair 里 VERSIONS["EMEA"] → KeyError
    → collect() 没有 try → prep.py 整个进程退出 → start.sh die
    而且 EMEA 排在"降级路径"上：只有前面的人工语料全部拿不到时才会走到，
    所以本地网络好、UNPC 能下的时候完全复现不出来。

这份测试把"清单"和"下载实现"绑在一起，任何一边改动不同步就红。

覆盖：
  R1  注册表      CORPORA ⊆ implemented_corpora()
  R2  注册表      MANUAL_ALIGNED ⊆ implemented_corpora()
  R3  注册表      每个登记语料都有非空版本号或专用抓取器
  R4  健壮性      6 方向 × 全部语料，fetch_pair 不抛异常、只返回空
  R5  健壮性      未注册语料（RuZhCorp）静默跳过而不是崩
  R6  健壮性      collect() 在全部下载失败时不崩（端到端复现原事故）
  R7  ALT 解析    单 zip 多语种、按行对齐、剥 ID、cap 生效
  R8  ALT 边界    不支持的方向（zh-ru/zh-ko/zh-de）返回空而不是乱取

用法：
    python tests/test_corpus_registry.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import prep                                             # noqa: E402
import prepare_data                                     # noqa: E402
from prepare_data import ALT_FILES, ALT_MEMBER, implemented_corpora  # noqa: E402

RESULTS = []
DIRS = ["en", "ru", "ko", "vi", "ja", "de"]


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"抛异常 {type(e).__name__}: {e}"
    RESULTS.append((bool(ok), name, detail))
    print(f"  [{'OK' if ok else 'FAIL'}]   {name}  {detail}")


def _stub_all_down():
    """把所有出网路径都关掉：OPUS 返回失败、HF 镜像无源。"""
    prepare_data.download = lambda *a, **k: False
    prepare_data._remote_size = lambda url: -1
    prep.fetch_pair = prepare_data.fetch_pair
    orig = prep.hf_source.has_source
    prep.hf_source.has_source = lambda a, b: False
    return orig


def r1_corpora_subset():
    unimpl = set(prep.CORPORA) - implemented_corpora()
    return (not unimpl), (f"{len(prep.CORPORA)} 个语料全部有实现" if not unimpl
                          else f"缺实现: {sorted(unimpl)}")


def r2_manual_subset():
    unimpl = prep.MANUAL_ALIGNED - implemented_corpora()
    return (not unimpl), (f"{len(prep.MANUAL_ALIGNED)} 个人工语料全部有实现" if not unimpl
                          else f"缺实现: {sorted(unimpl)}")


def r3_each_has_version():
    bad = []
    for c in prep.CORPORA:
        if c == "ALT":
            continue
        if not prepare_data.VERSIONS.get(c):
            bad.append(c)
    return (not bad), ("每个 OPUS 语料都有版本号" if not bad else f"无版本号: {bad}")


def r4_no_raise_any_direction():
    """最核心的一条：任何方向 × 任何语料，都必须安静地返回空。"""
    _stub_all_down()
    raised = []
    for c in sorted(implemented_corpora()):
        for d in DIRS:
            try:
                a, b = prepare_data.fetch_pair(c, "zh", d, "/tmp/_nonexistent", cap=8)
            except Exception as e:  # noqa: BLE001
                raised.append(f"{c}/zh-{d}: {type(e).__name__}: {e}")
    return (not raised), (f"{len(implemented_corpora())}×{len(DIRS)} 组合无异常" if not raised
                          else f"{len(raised)} 处抛异常，首个: {raised[0]}")


def r5_unregistered_is_skipped():
    """RuZhCorp 这类"知道存在但没有自动化获取"的，必须跳过而不是崩。"""
    _stub_all_down()
    a, b = prepare_data.fetch_pair("RuZhCorp", "zh", "ru", "/tmp/_nonexistent", cap=8)
    return (a == [] and b == []), "未注册语料返回空，未抛异常"


def r6_collect_end_to_end():
    """端到端复现 2026-12 事故场景：所有源都不可用，collect 必须走完而不是崩。"""
    _stub_all_down()
    from src.dedup import Deduper
    bad = []
    for d in DIRS:
        try:
            pairs, srcs = prep.collect("zh", d, want=100, raw_dir="/tmp/_nonexistent",
                                       deduper=Deduper(), over=3)
            if pairs:
                bad.append(f"zh-{d} 应该 0 对，实际 {len(pairs)}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"zh-{d} 崩溃 {type(e).__name__}: {e}")
    return (not bad), ("6 方向全部正常走完" if not bad else f"失败: {bad[:2]}")


def _make_fake_alt(tmpdir, n=5):
    """造一个和 NICT 真包结构一致的迷你 zip。"""
    path = os.path.join(tmpdir, "alt_fake.zip")
    with zipfile.ZipFile(path, "w") as z:
        for lang in ("zh", "ja", "vi", "en"):
            lines = [f"SNT.{i}.1\t{lang}句子{i}" for i in range(n)]
            z.writestr(f"{ALT_MEMBER}/{ALT_FILES[lang]}", "\n".join(lines) + "\n")
    return path


def r7_alt_parser():
    with tempfile.TemporaryDirectory() as td:
        fake = _make_fake_alt(td, n=5)
        # 让 download 把造好的包放到 _fetch_alt 期望的位置
        prepare_data.download = lambda url, dst, *a, **k: (
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True),
            __import__("shutil").copy(fake, dst), True)[-1]
        A, B = prepare_data._fetch_alt("zh", "ja", td, cap=10)
        ok = (len(A) == 5 and len(B) == 5
              and A[0] == "zh句子0" and B[0] == "ja句子0"
              and A[4] == "zh句子4" and B[4] == "ja句子4")
        # cap 截断
        A2, B2 = prepare_data._fetch_alt("zh", "vi", td, cap=2)
        ok = ok and len(A2) == 2 and len(B2) == 2
        return ok, f"剥 ID 正确、按行对齐、cap 生效（{A[0]} ↔ {B[0]}）"


def r8_alt_unsupported_dirs():
    """ALT 只有 en/zh/ja/vi；zh-ru / zh-ko / zh-de 必须干净地返回空。"""
    with tempfile.TemporaryDirectory() as td:
        bad = []
        for d in ("ru", "ko", "de"):
            a, b = prepare_data._fetch_alt("zh", d, td, cap=5)
            if a or b:
                bad.append(d)
        return (not bad), ("zh-ru/ko/de 均返回空" if not bad else f"意外返回数据: {bad}")


def r9_hf_source_identity():
    """HF 镜像源必须带语料身份，否则语义过滤会被静默跳过。

    这修的是"日志说'全为人工对齐'、实际灌进 CCMatrix 挖掘噪声"：collect()
    原先统一把镜像来源记成 "hf-mirror"，这个标签不在 MINED 里，
    于是 zh-ja（CCMatrix）和 zh-vi（kaihe）全部绕过了 LaBSE。
    """
    from hf_source import SOURCES, corpus_names, is_mined
    bad = []
    for pair, srcs in SOURCES.items():
        for s in srcs:
            if "corpus" not in s or "mined" not in s:
                bad.append(f"{pair[0]}-{pair[1]} 缺 corpus/mined 字段")
    for pair in [("zh", "ja"), ("zh", "vi"), ("zh", "en")]:
        if not is_mined(*pair):
            bad.append(f"zh-{pair[1]} 应判为挖掘/二次加工")
        if not set(corpus_names(*pair)) & prep.MINED:
            bad.append(f"zh-{pair[1]} 的语料名不在 MINED 里，过滤会被跳过")
    if is_mined("zh", "ko"):
        bad.append("zh-ko 的 AIHub 是人工语料，不该判为挖掘")
    return (not bad), ("镜像源身份齐全，挖掘类均命中 MINED" if not bad else "；".join(bad[:3]))


def r10_local_ship_never_online():
    """本地预筛包够量时，collect 绝对不能联网。

    锁的是 2026-12-04 在魔搭实机暴露的缺陷：want=80000、over=3 时收工门槛
    是 24 万，而本地包清洗后只有 12.8 万，够不到，于是 collect 继续去
    OPUS / hf-mirror 下载；zh-vi 那个 6.7 GB 包在 50 KB/s 链路上要 37 小时。

    为什么之前没测出来：本地冒烟用的是 --per-pair 2000，门槛只有 6000，
    12 万行的包轻松达标，log 里"零 HTTP"看起来完全正常。所以这条硬编码
    用 80000 跑，并且故意让 has_source 返回 True —— 只要代码还想联网就抛。
    """
    # 去重器换成恒真替身：这条测的是"会不会联网"，不是去重质量。
    # 真 Deduper 处理 8 万对要几分钟，而它和本缺陷无关。
    class _AlwaysKeep:
        def keep(self, s, t):
            return True

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "zh-en.tsv")
        with open(path, "w", encoding="utf-8") as f:
            for i in range(150000):
                f.write(f"这是第{i}条用于验证离线包不会联网的中文测试句子，"
                        f"长度适中便于通过闸门检查。\t"
                        f"This is English test sentence number {i}, "
                        f"long enough to pass the length ratio gate.\n")

        old_local = prep.LOCAL_DIR
        prep.LOCAL_DIR = td
        hits = []
        orig = (prep.fetch_pair, prep.hf_source.iter_pairs, prep.hf_source.has_source)

        def boom_fetch(*a, **k):
            hits.append("fetch_pair")
            raise AssertionError("本地包够量却仍在调 fetch_pair")

        def boom_iter(*a, **k):
            hits.append("hf.iter_pairs")
            raise AssertionError("本地包够量却仍在调 hf_source.iter_pairs")

        prep.fetch_pair = boom_fetch
        prep.hf_source.iter_pairs = boom_iter
        prep.hf_source.has_source = lambda a, b: True      # 故意谎报"有源"
        try:
            pairs, srcs = prep.collect("zh", "en", want=80000, raw_dir=td,
                                       deduper=_AlwaysKeep(), over=3)
        finally:
            prep.LOCAL_DIR = old_local
            prep.fetch_pair, prep.hf_source.iter_pairs, prep.hf_source.has_source = orig

        n = len(pairs)
        ok = (not hits) and n >= 80000 and "local-prescreened" in srcs
        return ok, (f"收 {n} 对 / 零联网 / 来源={sorted(srcs)}" if ok
                    else f"收了 {n} 对，联网调用={hits[:2]}，来源={sorted(srcs)}")


def main():
    print("\n[R] 语料注册表一致性")
    check("R1 CORPORA ⊆ 有实现", r1_corpora_subset)
    check("R2 MANUAL_ALIGNED ⊆ 有实现", r2_manual_subset)
    check("R3 每个 OPUS 语料有版本号", r3_each_has_version)
    check("R4 全语料全方向不抛异常", r4_no_raise_any_direction)
    check("R5 未注册语料静默跳过", r5_unregistered_is_skipped)
    check("R6 collect() 全不可用时不崩", r6_collect_end_to_end)
    check("R7 ALT 解析（剥 ID/对齐/cap）", r7_alt_parser)
    check("R8 ALT 不支持方向返回空", r8_alt_unsupported_dirs)
    check("R9 镜像源身份不丢失", r9_hf_source_identity)
    check("R10 本地包够量时零联网", r10_local_ship_never_online)

    total = len(RESULTS)
    ok = sum(1 for r in RESULTS if r[0])
    print("\n" + "=" * 70)
    if ok == total:
        print(f"[PASS] {ok}/{total}")
    else:
        print(f"[FAIL] {ok}/{total}")
        for good, name, detail in RESULTS:
            if not good:
                print(f"   - {name}: {detail}")
    print("=" * 70)
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
