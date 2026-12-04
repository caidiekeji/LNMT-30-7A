"""硬件自适应：有显卡吃满显卡，没显卡吃满 CPU 核。

这一层解决的是"同一份代码换台机器就要手工改参数"的问题。所有决策在启动时
一次算完、打印一行、写进 runs/*/policy.json，事后可追溯。

设计原则
--------
1. **不改语义**：CPU 上 batch_tokens 永远等于配置文件里的值（实测已是最优）。
   只有 GPU 上才按显存放大，并且按 sqrt 规则**同步**缩放学习率——batch 和学习率
   是绑定的一个整体，绝不会出现"batch 放大 6 倍、lr 没动"这种悄悄改变训练动态的事。
2. **续训安全**：batch_tokens / lr_scale 写进 checkpoint；--resume 时一律沿用
   checkpoint 里的值。换了机器但换不了优化轨迹——否则 step 计数、lr schedule、
   数据游标全部错位，等于把前一轮训练白扔。
3. **有上界**：batch 最多放大 6.25 倍、lr 最多放大 2.5 倍。再高的收益递减，
   且小模型大 lr 容易发散，不值得为了跑满显卡去赌收敛。

实测依据（d_model=384 / 4+4 层 / 16384 token）
--------------------------------------------
    batch_tokens     峰值 RSS    2 核吞吐
         8192        1.51 GB      663 tok/s
        16384        1.97 GB      763 tok/s
        32768        3.04 GB      769 tok/s

扣掉模型+优化器+解释器约 0.35 GB，激活部分约 100 KB/token（fp32），
bf16 下砍半约 55 KB/token。显存预算只按 55% 算，其余留给 cuda context、
碎片和峰值抖动。
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import asdict, dataclass

import torch

_FP32_KB_PER_TOKEN = 100.0
_BF16_KB_PER_TOKEN = 55.0
_GPU_BUDGET = 0.55
_BATCH_GROWTH_MAX = 6.25     # 6.25× 对应 lr ×2.5，二者一一绑定
_BATCH_HARD_MAX = 131072     # 再大每步太慢，8 小时窗口里的存盘节奏会被拉长
_LR_SCALE_MAX = 2.5


@dataclass
class Policy:
    device: str
    amp: str                 # "bf16" | "fp16" | "off"
    batch_tokens: int
    lr_scale: float
    strata: int
    threads: int
    prefetch: int
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)

    def line(self) -> str:
        return (f"[auto] {self.reason} | device={self.device} amp={self.amp} "
                f"batch_tokens={self.batch_tokens} lr×{self.lr_scale:.2f} "
                f"strata={self.strata} threads={self.threads} prefetch={self.prefetch}")


def _cpus() -> int:
    """真正能用的核数，不是宿主机标称核数。

    容器里 ``os.cpu_count()`` 返回的是宿主机的 CPU 数，而 cgroup 可能只给 4 核。
    照着它设 OMP 线程，就是几十个线程抢 4 个核，上下文切换把训练拖慢一倍以上。
    以调度亲和性为准；取不到（非 Linux）再退回 cpu_count。
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return os.cpu_count() or 4


def _cpu_policy(batch_tokens: int, strata: int) -> Policy:
    n = int(os.environ.get("NM_THREADS", "0") or 0) or _cpus()
    torch.set_num_threads(n)
    # op 间并行会和 op 内并行抢核，单机训练固定 1 更稳；只能设一次，重复调用会抛错。
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return Policy(
        device="cpu", amp="off", batch_tokens=int(batch_tokens), lr_scale=1.0,
        strata=int(strata), threads=n,
        # collate 是纯 numpy 搬运，多线程能和其他线程的前向重叠；但核少时
        # 预取线程会和训练线程抢同一批核（2 核上开 2 个预取线程实测反而更慢），
        # 所以 4 核以下直接关掉。
        prefetch=0 if n <= 4 else min(4, n // 4),
        reason=f"无 CUDA → 吃满 {n} 个 CPU 核，batch 保持配置值（实测最优）",
    )


def _gpu_policy(batch_tokens: int, strata: int, batch_auto: bool) -> Policy:
    props = torch.cuda.get_device_properties(0)
    mem_gb = props.total_memory / (1024 ** 3)
    name = getattr(props, "name", "cuda")
    bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    amp = "bf16" if bf16 else "fp16"
    kb = _BF16_KB_PER_TOKEN if bf16 else _FP32_KB_PER_TOKEN

    budget = int(mem_gb * 1024 * 1024 * _GPU_BUDGET / kb)
    ceiling = min(int(batch_tokens * _BATCH_GROWTH_MAX), _BATCH_HARD_MAX)
    new_bt = min(max(int(batch_tokens), budget), ceiling) if batch_auto else int(batch_tokens)
    grow = new_bt / float(max(batch_tokens, 1))
    lr_scale = min(grow ** 0.5, _LR_SCALE_MAX)

    # 数据侧要留核：DataLoader 式的搬运是 GPU 训练的真实瓶颈，卡再快也会被喂饿。
    # 这里同样用亲和性核数，容器里 os.cpu_count() 会把宿主机核数算进来。
    total_cpu = _cpus()
    threads = max(1, total_cpu - 2)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    reason = (f"检测到 {name} {mem_gb:.1f} GB（{'bf16' if bf16 else '仅 fp16'}）"
              f"→ batch {batch_tokens}→{new_bt}（{grow:.2f}×），lr ×{lr_scale:.2f}")
    return Policy(
        device="cuda", amp=amp, batch_tokens=new_bt, lr_scale=lr_scale,
        # GPU 上分层微批的意义只剩省 padding，层数减少可降低每步的 kernel 启动开销。
        strata=max(2, min(int(strata), 8)),
        threads=threads,
        prefetch=min(8, max(3, total_cpu // 2)),
        reason=reason,
    )


def plan(batch_tokens: int, strata: int, batch_auto: bool = True,
         force_device: str | None = None) -> Policy:
    """算出自适应策略。force_device 仅供评测/推理指定，训练不要传。

    NM_FORCE_CPU=1 时强制走 CPU 分支：Preflight 用它在 GPU 机器上重复 CPU 结果，
    以及显存不足时给训练留一条确定能跑通的退路（不再只能改代码）。
    """
    if os.environ.get("NM_FORCE_CPU") == "1":
        force_device = "cpu"
    if force_device == "cpu":
        return _cpu_policy(batch_tokens, strata)
    if force_device and force_device.startswith("cuda"):
        if torch.cuda.is_available():
            return _gpu_policy(batch_tokens, strata, batch_auto)
        raise SystemExit("[auto] 指定了 --device cuda，但本机没有可用 CUDA")
    if torch.cuda.is_available():
        return _gpu_policy(batch_tokens, strata, batch_auto)
    return _cpu_policy(batch_tokens, strata)


def amp_ctx(pol: Policy):
    """autocast 上下文。CPU 上永远 no-op：torch 的 CPU bf16 在多数机器上不但不快，
    还可能因为模拟指令反而更慢。"""
    if pol.device == "cpu" or pol.amp == "off":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if pol.amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)
