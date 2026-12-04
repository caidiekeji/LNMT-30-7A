#!/bin/bash
# 训练日志与现场快照打包：把"事后能判断训练出了什么问题"的全部材料收进一个 tar.gz。
#
# 为什么需要它：单看 loss 曲线只能知道"有没有在降"，判断不了"为什么"。
# 出问题时需要的是一组能互相印证的东西——生效参数、收敛曲线、分方向分数、
# 停止能力、环境信息、checkpoint 指纹。少一样就得来回复问一轮。
#
# 用法：
#   bash scripts/log_bundle.sh              # 打到项目目录
#   OUTDIR=/home/aistudio/work bash scripts/log_bundle.sh
#
# 只读，不碰训练进程。训练中可以随时跑。

set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
OUTDIR="${OUTDIR:-$ROOT}"
STAMP="$(date +%m%d-%H%M)"
TMP="$(mktemp -d)"
BUNDLE="$OUTDIR/logs_bundle_${STAMP}.tar.gz"

mkdir -p "$TMP/bundle"

# ---------- 1. 环境快照 ----------
{
  echo "=== 时间 ==="; date
  echo; echo "=== 运行时长 / 负载 ==="; uptime
  echo; echo "=== CPU ==="; nproc; lscpu 2>/dev/null | grep -iE "model name|^cpu\(s\)|thread|core" | head -6
  echo; echo "=== 内存 ==="; free -h 2>/dev/null || free -m
  echo; echo "=== 磁盘 ==="; df -h "$ROOT"
  echo; echo "=== Python / 框架 ==="
  python3 -V 2>&1
  python3 -c "import torch; print('torch', torch.__version__, '| cuda_available', torch.cuda.is_available())" 2>&1
  python3 -c "import torch; print('cuda', torch.version.cuda, '| device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" 2>&1
} > "$TMP/bundle/00_env.txt" 2>&1

# ---------- 2. 生效配置（最关键）----------
{
  echo "=== 配置文件 ==="
  for f in configs/*.yaml; do echo "--- $f ---"; cat "$f"; echo; done
  echo "=== 硬件自适应策略（threads / device / batch）==="
  cat runs/v3/policy.json 2>/dev/null || echo "（无 policy.json）"
  echo; echo "=== 训练目标（eos_weight / label_smoothing）==="
  cat runs/v3/train_objective.json 2>/dev/null || echo "（无 train_objective.json）"
} > "$TMP/bundle/01_config.txt" 2>&1

# ---------- 3. 日志 ----------
mkdir -p "$TMP/bundle/logs"
cp -f logs/*.log "$TMP/bundle/logs/" 2>/dev/null
cp -f run_*.log "$TMP/bundle/logs/" 2>/dev/null

# ---------- 4. 关键事实抽提（不用翻全文就能判断）----------
{
  echo "=== [plan] 生效参数（eos_weight 必须是 2，不能是 1）==="
  grep -h "\[plan\]" run_*.log logs/train_*.log 2>/dev/null | head -6
  echo
  echo "=== 是否进过 eval（训练期验证）==="
  grep -h "\[eval\]" run_*.log logs/train_*.log 2>/dev/null | tail -8
  echo
  echo "=== loss 首末对照 ==="
  grep -h "'step'" run_*.log logs/train_*.log 2>/dev/null | head -2
  grep -h "'step'" run_*.log logs/train_*.log 2>/dev/null | tail -2
  echo
  echo "=== 收尾方式（正常退出 / sigterm / max-hours / 异常）==="
  grep -hiE "sigterm|max-hours|异常退出|正常收工|Traceback|out of memory|rc=" run_*.log 2>/dev/null | tail -6
  echo
  echo "=== 异常扫描 ==="
  grep -hiE "error|traceback|killed|out of memory|no space" run_*.log logs/*.log 2>/dev/null | tail -10 || echo "无"
} > "$TMP/bundle/02_highlights.txt" 2>&1

# ---------- 5. checkpoint 指纹（不打包权重，太大）----------
{
  echo "=== checkpoint 清单 ==="
  ls -lht runs/*/*.pt 2>/dev/null | head -12
  echo
  echo "=== 指纹（sha256 前 16 位 + 大小）==="
  for f in runs/*/*.pt; do
    [ -f "$f" ] || continue
    printf "%-34s %10s  %s\n" "$(basename "$f")" "$(stat -c %s "$f")" "$(sha256sum "$f" | cut -c1-16)"
  done
} > "$TMP/bundle/03_checkpoints.txt" 2>&1

# ---------- 6. 数据指纹 ----------
{
  echo "=== data/ship 预筛包 ==="
  ls -lh data/ship/*.tsv 2>/dev/null | awk '{print $5, $9}'
  wc -l data/ship/*.tsv 2>/dev/null
  echo
  echo "=== data/v3 打包结果 ==="
  cat data/v3/meta.json 2>/dev/null | head -20
  echo
  sha256sum data/v3/train.src.npy data/v3/tokenizer/merges.txt 2>/dev/null
} > "$TMP/bundle/04_data.txt" 2>&1

# ---------- 打包 ----------
tar czf "$BUNDLE" -C "$TMP" bundle 2>/dev/null
rm -rf "$TMP"

if [ -f "$BUNDLE" ]; then
  echo "已打包: $BUNDLE"
  echo "大小  : $(du -h "$BUNDLE" | cut -f1)"
  echo
  echo "里面 6 份（判断问题够用，不用翻原始日志）："
  echo "  00_env.txt         CPU/内存/磁盘/torch/cuda 版本"
  echo "  01_config.txt      配置全文 + policy.json + train_objective.json"
  echo "  02_highlights.txt  [plan] 生效参数、eval 分数、loss 首末、收尾方式"
  echo "  03_checkpoints.txt pt 清单与指纹"
  echo "  04_data.txt        语料与打包产物指纹"
  echo "  logs/              原始日志"
else
  echo "打包失败"; exit 1
fi
