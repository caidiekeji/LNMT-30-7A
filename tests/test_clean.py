"""src/clean.py 的防呆测试：清洗必须真的把 PDF 残留剥掉，且不能误伤正文。

每个用例都来自真实语料里抽到的脏样本（`data/ship/zh-ru.tsv` / `zh-de.tsv`），
不是编出来的。
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.clean import normalize, is_toc, clean_pair  # noqa: E402

CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


@case("繁简统一：繁体必须转简体（zh-de 实测 13.69% 的行混繁体）")
def _():
    r = clean_pair("這個問題我們發現了數據系統的標準。", "Das Problem haben wir gefunden.")
    assert r is not None
    assert r[0] == "这个问题我们发现了数据系统的标准。", r[0]


@case("繁简统一：含拉丁术语的中文句也要转（占比阈值会漏掉这一类）")
def _():
    r = clean_pair("所有使用者應該使用 ACS 2.0。", "Alle Benutzer sollten ACS 2.0 verwenden.")
    assert r is not None and "应该" in r[0] and "應該" not in r[0], r[0]


@case("繁简统一：幂等（清洗->切分->再清洗不得改变结果）")
def _():
    once = clean_pair("這個數據系統的標準。", "Der Standard des Datensystems.")
    twice = clean_pair(*once)
    assert once == twice, (once, twice)


@case("HTML 实体必须反转义（zh-ru 里 7.2% 的行有这个）")
def _():
    s = '50. 应使发展中国家更容易获得国际联网(Internet)服务。'
    t = '50. Следует улучшить доступ к услугам сети &quot; Интернет &quot; для'
    out = clean_pair(s, t)
    assert out is not None
    s2, t2 = out
    assert "&quot;" not in t2, t2
    assert '"' in t2, t2
    assert '  "' not in t2 and '"  ' not in t2, f"引号旁空格没清掉: {t2!r}"


@case("零宽空格必须删掉（否则 BPE 相邻对被切断）")
def _():
    s = "爆炸消息传出后，圣彼得堡所有地铁站立即关闭。"
    t = "Theo các báo cáo về vụ nổ, tất cả các trạm tàu \u200b\u200bđiện ngầm ở Sankt-Peterburg"
    out = clean_pair(s, t)
    assert out is not None
    assert "\u200b" not in out[1], repr(out[1])
    assert "tàu điện ngầm" in out[1], repr(out[1])


@case("全角连字符统一成 ASCII（MAGION－1 -> MAGION-1）")
def _():
    s = "尽管其设计运行寿命为三周，MAGION－1却持续运转了三年。"
    t = "Хотя конструкцией предусматривалась трехнедельная продолжительность эксплуатации МАГИОН-1"
    out = clean_pair(s, t)
    assert out is not None
    assert "－" not in out[0] and "MAGION-1" in out[0], out[0]


@case("目录页必须整行丢掉（zh-ru 里 1524 行是英文标题+页码）")
def _():
    for s, t in [
        ("一．讲习班的日程", "I. Programme of the Workshop 17"),
        ("二．数据供应工作文件（A组）", "II. Working paper on data supply (Group A) 20"),
    ]:
        assert clean_pair(s, t) is None, f"目录页没被拦住: {s} | {t}"


@case("点线引导的目录行必须拦住")
def _():
    assert is_toc("第一章 概述 ......", "Chapter 1 Introduction ......") is True


@case("正常正文不能被误伤（含数字、引号、括号的中俄句）")
def _():
    s = "他说：“这台机器重 1.5 吨。”"
    t = "Он сказал: \"Эта машина весит 1,5 тонны.\""
    out = clean_pair(s, t)
    assert out is not None
    assert out[0].startswith("他说"), out[0]
    assert "1.5" in out[0] and "1,5" in out[1]


@case("normalize 必须幂等（管线上会重复清洗）")
def _():
    raw = '  17. 其它中型或大型发射装置，如美国的Atlas Centaur和Delta－2 &quot; 好 &quot;  '
    once = normalize(raw)
    twice = normalize(once)
    assert once == twice, (once, twice)


@case("洗成空串的输入返回 None，不能把空句送进分词器")
def _():
    assert clean_pair("&nbsp;", "   ") is None
    assert clean_pair("<br>", "<br/>") is None


def main():
    ok = 0
    for name, fn in CASES:
        try:
            fn()
            print(f"  [OK]   {name}")
            ok += 1
        except AssertionError as e:
            print(f"  [FAIL] {name}: {e}")
    print(f"\n{'PASS' if ok == len(CASES) else 'FAIL'} {ok}/{len(CASES)}")
    return 0 if ok == len(CASES) else 1






if __name__ == "__main__":
    sys.exit(main())
