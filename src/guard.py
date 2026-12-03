"""训练期安全护栏：把「注意事项」变成「启动即检查」。

这四条原本写在 docs/BACKUP.md 里靠人记，现在全部变成代码：

  1. **项目必须在持久化路径下**。魔搭只有 /mnt/workspace 在实例停止后保留；
     放 /root 或 /tmp，跑满 7.5 小时、实例一停就全没。判定方式很实在：
     只有 /mnt/workspace 存在（=在魔搭上）时才强制，云主机上不误拦。
  2. **训练持有数据锁，prep 打包被拒绝**。训练正在读 data/v3/*.npy，
     此时重跑 prep 会重写这些文件，进程读到撕裂的数组（长度对不上），整轮白跑。
  3. **last.pt 丢失自动从 snap 恢复**（在 session.sh 里，见该脚本）。
  4. **磁盘余量不足拒绝开训**，而不是跑两小时后 "No space left"。
"""
from __future__ import annotations

import fcntl
import os
import shutil

PERSISTENT_ROOTS = ("/mnt/workspace",)
# 这几个前缀在任何平台都不该放训练产物
FORBIDDEN_PREFIXES = ("/root/", "/tmp/", "/var/tmp/")


def _is_modelScope() -> bool:
    """魔搭实例的判据：/mnt/workspace 存在。云主机上没有这个目录，不会误拦。"""
    return os.path.isdir("/mnt/workspace")


def check_persistent(path: str, what: str = "项目") -> None:
    """在工作目录/输出目录不持久时直接拒绝，避免跑完一轮才发现全丢。"""
    if os.environ.get("NM_ALLOW_NONPERSISTENT"):
        return
    ap = os.path.abspath(path)
    if any(ap.startswith(p) for p in FORBIDDEN_PREFIXES):
        raise SystemExit(
            f"[guard] {what}在 {ap}：这个位置（/root、/tmp）实例一停就清空。\n"
            f"        请移到 /mnt/workspace 下再跑。\n"
            f"        确实要冒险，加环境变量 NM_ALLOW_NONPERSISTENT=1")
    if _is_modelScope() and not ap.startswith(PERSISTENT_ROOTS):
        raise SystemExit(
            f"[guard] {what}在 {ap}，不在 /mnt/workspace 下。\n"
            f"        魔搭只有 /mnt/workspace 持久化，其他位置重启即丢。\n"
            f"        修：mv {ap} /mnt/workspace/ && cd /mnt/workspace/{os.path.basename(ap)}\n"
            f"        确实要冒险，加环境变量 NM_ALLOW_NONPERSISTENT=1")


def check_disk(path: str, need_gb: float = 8.0) -> None:
    """磁盘余量不足时提前失败。8 GB ≈ checkpoint 三份 + 日志 + 临时文件。"""
    if os.environ.get("NM_ALLOW_LOW_DISK"):
        return
    probe = path
    while not os.path.isdir(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            return
        probe = parent
    try:
        free = shutil.disk_usage(probe).free / 2**30
    except OSError:
        return
    if free < need_gb:
        raise SystemExit(
            f"[guard] {probe} 只剩 {free:.1f} GB，至少要 {need_gb:.0f} GB。\n"
            f"        先清旧快照：ls runs/*/snap_*.pt 后保留最近 1 个。\n"
            f"        确实要继续，加 NM_ALLOW_LOW_DISK=1")


class DataLock:
    """训练期持有 data 目录的排他锁。

    用 fcntl.flock 而不是「写个 pid 文件」：进程被 SIGKILL 时内核会释放锁，
    不会留下一个"看起来还在训练"的僵尸锁导致下一轮永远起不来。
    """

    def __init__(self, data_dir: str):
        self.path = os.path.join(os.path.abspath(data_dir), ".train.lock")
        self.fh = None

    def acquire(self, blocking: bool = False) -> "DataLock":
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fh = open(self.path, "a+")
        flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            fcntl.flock(fh, flags)
        except OSError:
            fh.close()
            raise SystemExit(
                f"[guard] 另一个训练进程正在使用 {os.path.dirname(self.path)}。\n"
                f"        同一份数据集不能并行训练（两个进程会互相踩 checkpoint）。\n"
                f"        确认没有在跑：ps aux | grep src.train")
        self.fh = fh
        return self

    def release(self) -> None:
        if self.fh is not None:
            try:
                fcntl.flock(self.fh, fcntl.LOCK_UN)
            finally:
                self.fh.close()
                self.fh = None


def assert_no_training(data_dir: str) -> None:
    """给 prep.py 用：有人正在训练这份数据就拒绝打包。

    判定是"能不能拿到排他锁"——能拿到说明没人在用，拿完立刻释放。
    """
    path = os.path.join(os.path.abspath(data_dir), ".train.lock")
    if not os.path.exists(path):
        return
    try:
        fh = open(path, "a+")
    except OSError:
        return
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh, fcntl.LOCK_UN)
    except OSError:
        fh.close()
        raise SystemExit(
            f"[guard] 有训练进程正在使用 {data_dir}，拒绝重新打包。\n"
            f"        重新写 .npy 会让正在训练的程序读到撕裂的数组（长度对不上），整轮白跑。\n"
            f"        先停训练（Ctrl-C，会先存盘再退），或者换一个 --out 目录。")
    else:
        fh.close()
