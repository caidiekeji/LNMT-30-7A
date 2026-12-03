"""训练实时进度：读日志算 步数/百分比/loss/速度/ETA。

  python scripts/progress.py --log runs/train.log --total 2214          # 看一次
  python scripts/progress.py --log runs/train.log --total 2214 --watch 30  # 每 30 秒刷新，Ctrl+C 退出
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime, timedelta

# 日志两种形态都兼容：训练 stdout 是 python dict，metrics.jsonl 是标准 JSON
RE_A = re.compile(r"\{'step': (\d+), 'loss': ([\d.]+), 'ppl': ([\d.]+), 'tok/s': (\d+)\}")
RE_B = re.compile(r'\{"step": (\d+), "loss": ([\d.]+).*?"tok/s": (\d+)\}')


def parse(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = RE_A.search(line)
            if m:
                rows.append((int(m.group(1)), float(m.group(2)), int(m.group(4))))
                continue
            m = RE_B.search(line)
            if m:
                rows.append((int(m.group(1)), float(m.group(2)), int(m.group(3))))
    return rows


def alive():
    try:
        out = subprocess.run(["pgrep", "-af", "src.train"], capture_output=True, text=True).stdout
        return "在跑" if "src.train" in out else "已停"
    except Exception:
        return "未知"


def bar(frac, width=34):
    n = int(frac * width)
    return "[" + "#" * n + "-" * (width - n) + f"] {frac * 100:5.1f}%"


def render(log, total, batch_tokens, eval_log):
    rows = parse(log)
    print("=" * 64)
    print(f"训练进度  {datetime.now():%Y-%m-%d %H:%M:%S}   进程: {alive()}")
    print("=" * 64)
    if not rows:
        print("还没出现 step 记录（前 50 步约需 6-7 分钟）")
        return
    step, loss, tps = rows[-1]
    frac = min(step / max(total, 1), 1.0)
    print(bar(frac))
    print(f"step {step} / {total}   loss {loss:.4f}   {tps} tok/s")
    remain_steps = max(total - step, 0)
    eta_s = remain_steps * batch_tokens / max(tps, 1)
    eta = datetime.now() + timedelta(seconds=eta_s)
    print(f"剩余 {remain_steps} 步 ≈ {eta_s / 3600:.1f} 小时   预计完成 {eta:%H:%M}")
    if len(rows) >= 6:
        prev = rows[-6]
        if prev[1] > 0:
            print(f"loss 近 250 步: {prev[1]:.4f} -> {loss:.4f}  "
                  f"({'下降' if loss < prev[1] else '上升(需关注)'})")
    # 分方向评测（如果触发过）
    if os.path.exists(eval_log):
        with open(eval_log, encoding="utf-8", errors="ignore") as f:
            ev = [l for l in f if "valid_chrf" in l]
        if ev:
            print("-" * 64)
            last = json.loads(ev[-1])
            print(f"[eval] step={last.get('step')} micro={last.get('valid_chrf')} "
                  f"macro={last.get('valid_macro')}")
            pd = last.get("per_dir") or {}
            if pd:
                items = sorted(pd.items(), key=lambda x: x[1])
                print("  最低3方向: " + " | ".join(f"{k}:{v}" for k, v in items[:3]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="runs/train.log")
    p.add_argument("--total", type=int, default=2214, help="总步数（2 epoch / 70 万对 = 2214）")
    p.add_argument("--batch-tokens", type=int, default=16384)
    p.add_argument("--eval-log", default="runs/y66_v2/metrics.jsonl")
    p.add_argument("--watch", type=int, default=0, help="刷新间隔秒数，0=只看一次")
    args = p.parse_args()
    while True:
        # 有 TERM 才用 clear，避免在无终端环境刷一堆报错
        if os.environ.get("TERM"):
            os.system("clear")
        else:
            print("\n" * 3)
        render(args.log, args.total, args.batch_tokens, args.eval_log)
        if not args.watch:
            break
        print(f"\n（每 {args.watch}s 刷新，Ctrl+C 退出）")
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
