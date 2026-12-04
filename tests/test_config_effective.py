"""配置生效性测试：锁住"配置文件里写的，代码真的用上了"。

为什么单独建这一份
------------------
2026-12-04 的真实事故：`docs/FIXES_V3.3.md` 写着"已用 eos_weight=2.0 进训练目标"，
但 `configs/cpu_8core.yaml` 里从来没有这一行。`train.py` 取默认值 1.0，
于是 4467 步训练全程跑在未加权目标上，直到有人看对抗式评审才发现。

三层防线当时全空：
  * 配置层  —— 少一行，YAML 不报错，`tcfg.get(key, default)` 静默兜底
  * 日志层  —— `[plan]` 只打 batch/strata/warmup，没有 eos_weight
  * 测试层  —— `test_search_guard` 测的是"函数在 ew=1 时与原生 CE 相等"，
               测函数正确性，不测配置有没有传进来

本文件补的是第三层。它全部是静态检查，不加载 torch、不联网，秒级。

覆盖：
  C1 关键超参显式存在    两个 yaml 都必须写明，不许靠默认值
  C2 无无效配置          配置里写的键，代码必须真的读
  C3 eos_weight 不许为 1 正式训练配置必须是 1.0 以外的显式值
  C4 闸门与训练同参       overfit_small 的损失函数相关参数必须与 cpu_8core 一致
  C5 plan 打印自证        源码里必须存在打印 eos_weight 的那一行

用法：
    python tests/test_config_effective.py
"""
from __future__ import annotations

import os
import re
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TRAIN_SRC = open(os.path.join(ROOT, "src", "train.py"), encoding="utf-8").read()

# 影响训练结果、一旦漏配就会静默走默认值的参数。新增这类参数时必须同步加进来。
CRITICAL = ["lr", "batch_tokens", "epochs", "warmup_ratio", "eval_every",
            "save_every", "label_smoothing", "clip_grad", "strata", "eos_weight"]

# 闸门配置必须与正式训练一致的参数（损失函数相关）。
# 注意 label_smoothing **故意不在**这个列表里：闸门的判据是"8 条样本能背到
# loss < 1.0"，而 0.1 的平滑会把 loss 地板抬到 0.1 附近，闸门就永远测不准。
# 平滑不影响"管线对不对"（标签移位 / mask / 语言 token），所以允许不同；
# eos_weight 不同则会掩盖 EOS 是否真的加权，必须在两边一致。
GATE_SHARED = ["eos_weight", "clip_grad"]

RESULTS = []


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"抛异常 {type(e).__name__}: {e}"
    RESULTS.append((bool(ok), name, detail))
    print(f"  [{'OK' if ok else 'FAIL'}]   {name}  {detail}")


def _load(cfgname):
    with open(os.path.join(ROOT, "configs", cfgname), encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("train", {}) or {}


def _read_keys():
    """train.py 实际从 tcfg 读的所有键名，含 tcfg.get / tcfg[...] / _cfg_int 三种写法。"""
    keys = set(re.findall(r'tcfg\.get\(\s*"([a-zA-Z_]+)"', TRAIN_SRC))
    keys |= set(re.findall(r'tcfg\[\s*"([a-zA-Z_]+)"\s*\]', TRAIN_SRC))
    keys |= set(re.findall(r'_cfg_\w+\(\s*"([a-zA-Z_]+)"', TRAIN_SRC))
    return keys


def c1_critical_present():
    bad = []
    for cfg in ("cpu_8core.yaml", "overfit_small.yaml"):
        t = _load(cfg)
        miss = [k for k in CRITICAL if k not in t]
        if miss:
            bad.append(f"{cfg} 缺 {miss}")
    return (not bad), ("两个配置的关键超参全部显式写明" if not bad else "；".join(bad))


def c2_no_dead_config():
    read = _read_keys()
    bad = []
    for cfg in ("cpu_8core.yaml", "overfit_small.yaml"):
        dead = sorted(set(_load(cfg)) - read)
        if dead:
            bad.append(f"{cfg} 里 {dead} 代码不读")
    return (not bad), ("没有无效配置项" if not bad else "；".join(bad))


def c3_eos_weight_not_one():
    """正式训练必须显式开 EOS 加权。

    单独锁这一条，是因为它是唯一一个"配默认值也能跑完、但结果全错"的参数：
    ew=1.0 时训练完全正常、loss 正常下降、日志没有任何警告，只是模型学不会停。
    """
    t = _load("cpu_8core.yaml")
    v = t.get("eos_weight")
    if v is None:
        return False, "cpu_8core.yaml 没有 eos_weight，等于关闭"
    if float(v) == 1.0:
        return False, "cpu_8core.yaml 的 eos_weight=1.0，等于关闭"
    return True, f"eos_weight={v}（显式开启）"


def c4_gate_matches_train():
    """闸门必须复现正式训练的损失函数，否则闸门过了不代表训练对。"""
    a, b = _load("cpu_8core.yaml"), _load("overfit_small.yaml")
    bad = [k for k in GATE_SHARED if float(a.get(k, -1)) != float(b.get(k, -2))]
    return (not bad), ("闸门与训练损失参数一致" if not bad
                       else f"不一致: {[(k, a.get(k), b.get(k)) for k in bad]}")


def c5_plan_prints_eos_weight():
    """源码里必须存在打印 eos_weight 的那一行，防止有人把它删掉。"""
    hit = re.search(r'\[plan\].*?eos_weight=\{', TRAIN_SRC, re.S)
    if not hit:
        return False, "train.py 的 [plan] 没有打印 eos_weight"
    line = [ln for ln in TRAIN_SRC.splitlines() if "eos_weight={" in ln]
    return True, f"已打印（{len(line)} 处）"


def main():
    print("\n[C] 配置生效性")
    check("C1 关键超参显式存在", c1_critical_present)
    check("C2 无无效配置项", c2_no_dead_config)
    check("C3 eos_weight 显式开启", c3_eos_weight_not_one)
    check("C4 闸门与训练损失同参", c4_gate_matches_train)
    check("C5 [plan] 打印 eos_weight", c5_plan_prints_eos_weight)

    total = len(RESULTS)
    ok = sum(1 for r in RESULTS if r[0])
    print("\n" + "=" * 70)
    print(f"  C: {ok}/{total} 通过")
    if ok < total:
        for good, name, detail in RESULTS:
            if not good:
                print(f"    FAIL  {name}: {detail}")
    print("=" * 70)
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
