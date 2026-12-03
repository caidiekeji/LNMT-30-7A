"""硬件自适应策略单测。

CPU 分支在本机真跑；GPU 分支用 monkeypatch 伪造显卡属性——不是"测了个假函数"，
而是把 autoenv.plan 里所有依赖真实硬件的读取点都替换掉，剩下的计算（显存→batch→
lr 缩放）是真的在跑。
"""

import os
import sys
import types
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch                      # noqa: E402
from src import autoenv           # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'OK' if cond else 'FAIL'}]   {name}{('  ' + detail) if detail else ''}")
    if not cond:
        FAIL.append(name)


def fake_gpu(mem_gb, bf16):
    props = types.SimpleNamespace(total_memory=int(mem_gb * (1024 ** 3)), name=f"FAKE-{mem_gb}G")
    return (patch.object(torch.cuda, "is_available", lambda: True),
            patch.object(torch.cuda, "get_device_properties", lambda i=0: props),
            patch.object(torch.cuda, "is_bf16_supported", lambda: bf16))


def run():
    cfg_bt, cfg_strata = 16384, 16

    # ---- CPU 分支（本机真环境）----
    print("CPU 分支（本机真实环境）")
    p = autoenv.plan(cfg_bt, cfg_strata)
    check("device=cpu", p.device == "cpu")
    check("batch 保持配置值，不被放大", p.batch_tokens == cfg_bt, f"={p.batch_tokens}")
    check("lr 不缩放", p.lr_scale == 1.0)
    check("threads == 核数", p.threads == (int(os.environ.get("NM_THREADS", "0") or 0)
                                          or os.cpu_count() or 4), f"={p.threads}")
    check("amp 关闭（CPU bf16 常反而更慢）", p.amp == "off")
    check("核少时关闭预取（避免抢核）", p.prefetch == 0 or p.threads > 4, f"prefetch={p.prefetch}")

    # ---- GPU 分支（伪造硬件）----
    print("\nGPU 分支（伪造显卡属性）")
    cases = [
        (80, True,   "A100-80G bf16"),
        (24, True,   "4090-24G bf16"),
        (16, True,   "16G bf16"),
        (8,  True,   "8G bf16"),
        (4,  False,  "4G 仅fp16"),
    ]
    for mem, bf16, tag in cases:
        pa, pb, pc = fake_gpu(mem, bf16)
        with pa, pb, pc:
            q = autoenv.plan(cfg_bt, cfg_strata)
        print(f"    {tag}: batch {cfg_bt}→{q.batch_tokens} ({q.batch_tokens/cfg_bt:.2f}×), "
              f"lr×{q.lr_scale:.2f}, amp={q.amp}, strata={q.strata}, prefetch={q.prefetch}")
        check(f"{tag} device=cuda", q.device == "cuda")
        check(f"{tag} amp 与硬件匹配", q.amp == ("bf16" if bf16 else "fp16"))
        check(f"{tag} batch 不被缩小", q.batch_tokens >= cfg_bt)
        check(f"{tag} batch 不超硬上限", q.batch_tokens <= autoenv._BATCH_HARD_MAX)
        check(f"{tag} lr 缩放 == sqrt(batch倍率), 上限 2.5",
              abs(q.lr_scale - min((q.batch_tokens / cfg_bt) ** 0.5, 2.5)) < 1e-9,
              f"={q.lr_scale:.3f}")
        check(f"{tag} strata 收紧到 ≤8", q.strata <= 8, f"={q.strata}")
        check(f"{tag} 显存预算 55% 内", q.batch_tokens * (autoenv._BF16_KB_PER_TOKEN if bf16
                                                         else autoenv._FP32_KB_PER_TOKEN)
              <= mem * 1024 * 1024 * 0.56 + 1)
        check(f"{tag} 给数据侧留核", q.threads <= (os.cpu_count() or 8))

    # 8G 必须真的被显存卡住（说明预算公式在起作用，不是永远顶到 6.25×）
    pa, pb, pc = fake_gpu(8, True)
    with pa, pb, pc:
        q8 = autoenv.plan(cfg_bt, cfg_strata)
    check("8G 卡被显存预算限制在 6.25× 以下", q8.batch_tokens < cfg_bt * 6.25,
          f"={q8.batch_tokens}")

    # ---- 强制设备 ----
    print("\n强制指定")
    try:
        autoenv.plan(cfg_bt, cfg_strata, force_device="cuda")
        check("无卡却强制 cuda 应报错", False)
    except SystemExit:
        check("无卡却强制 cuda 会明确报错", True)
    check("force cpu 生效", autoenv.plan(cfg_bt, cfg_strata, force_device="cpu").device == "cpu")

    # ---- amp 上下文 ----
    print("\namp 上下文")
    import contextlib
    cpu_pol = autoenv.plan(cfg_bt, cfg_strata, force_device="cpu")
    with autoenv.amp_ctx(cpu_pol) as ctx:
        check("CPU 上 amp_ctx 是 no-op", ctx is None)
    gpu_pol = autoenv.Policy("cuda", "bf16", 16384, 1.0, 4, 8, 4, "")
    # 本机没卡，autocast 会因为 is_available()==False 自行禁用；伪造一下再验它真的开了。
    pa, pb, pc = fake_gpu(24, True)
    with pa, pb, pc:
        with autoenv.amp_ctx(gpu_pol):
            check("GPU bf16 下 autocast 生效", torch.is_autocast_enabled("cuda"))

    print("\n" + "=" * 60)
    if FAIL:
        print(f"FAIL {len(FAIL)} 项: {FAIL}")
        sys.exit(1)
    print("PASS 全部通过")


if __name__ == "__main__":
    run()
