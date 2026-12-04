#!/usr/bin/env bash
# 跑**一轮**训练。平台单次实例有硬时限，所以训练就是"跑一轮 → 停 → 再跑一轮"。
#
#   bash scripts/session.sh           # 默认 7.5 小时一轮（留 30 分钟余量存盘）
#   bash scripts/session.sh 7         # 7 小时一轮
#
# 你不需要记 --resume、不需要判断从头还是续训、也不需要怕误删 last.pt：
# 这个脚本自己处理。四条"绝对不要做"的规则已经写进代码（src/guard.py），
# 违反了会直接报错退出，而不是等你踩坑。
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

HOURS="${1:-7.5}"
DATA="${DATA:-data/v3}"
OUT="${OUT:-runs/v3}"
CONF="${CONF:-configs/cpu_8core.yaml}"
LOGDIR="logs"
mkdir -p "$LOGDIR" "$OUT"

echo "────────────────────────────────────────────────────"
echo " LNMT-30-7A · 一轮训练"
echo " 项目 $ROOT"
echo " 上限 ${HOURS}h（到点主动存 last.pt 后退出）"
echo "────────────────────────────────────────────────────"

# ---- 1. 路径检查：不在平台持久目录就拒绝 ----
PERSIST=""
for d in /mnt/workspace /home/aistudio; do
  if [ -d "$d" ]; then PERSIST="$d"; break; fi
done
if [ -n "$PERSIST" ] && [ -z "${NM_ALLOW_NONPERSISTENT:-}" ]; then
  case "$ROOT" in
    "$PERSIST"/*) ;;
    *)
      echo "[guard] 项目在 $ROOT，不在平台持久目录 $PERSIST 下。"
      echo "        这个位置实例一停就清空，跑满一轮才发现就晚了。"
      echo "        修：mv \"$ROOT\" $PERSIST/ && cd $PERSIST/$(basename "$ROOT") && bash scripts/session.sh"
      exit 1
      ;;
  esac
fi

# ---- 2. 上次被误删的 last.pt 自动从快照恢复 ----
if [ ! -f "$OUT/last.pt" ]; then
  LATEST="$(ls -1t "$OUT"/snap_*.pt 2>/dev/null | head -1 || true)"
  if [ -n "${LATEST:-}" ]; then
    cp "$LATEST" "$OUT/last.pt"
    echo "[recover] last.pt 不存在，已从 $(basename "$LATEST") 自动恢复（不用你手动救）"
  fi
fi

# ---- 3. 打包产物没就绪就别开训 ----
for f in "$DATA/meta.json" "$DATA/train.src.npy" "$DATA/tokenizer/merges.txt"; do
  if [ ! -f "$f" ]; then
    echo "[session] 缺少 $f"
    echo "          数据还没生产。直接跑：bash start.sh   （会自动做完语料、体检、闸门再训练）"
    exit 1
  fi
done

# ---- 4. 磁盘 ----
FREE_GB=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
echo "[session] 磁盘可用 ${FREE_GB} GB"
if [ "${FREE_GB:-0}" -lt 6 ] && [ -z "${NM_ALLOW_LOW_DISK:-}" ]; then
  echo "[session] 余量不足 6 GB。旧的快照可以先清：ls -1t $OUT/snap_*.pt"
  exit 1
fi

COMMON=(--config "$CONF" --data "$DATA" --out "$OUT"
        --eval-samples 2400 --min-per-dir 200 --max-hours "$HOURS")
# EPOCHS 覆盖配置里的 epochs。GPU 上单步比 8 核 CPU 快一个量级，配置里的 8 epoch
# 两小时就跑完，4 小时窗口会空转一半；而 lr 是按总步数算 cosine 的，epoch 越大
# 衰减越慢、末段 lr 越低。所以 GPU 上要按"窗口能跑完多少"给 epoch，不是照抄 CPU 的 8。
if [ -n "${EPOCHS:-}" ]; then
  COMMON+=(--epochs "$EPOCHS")
  echo "[session] epochs 由环境变量覆盖为 $EPOCHS"
fi
LOG="$LOGDIR/session_$(date +%m%d-%H%M).log"
echo "[session] 日志 -> $LOG"

# ---- 5. 跑。不用 exec：跑完还要做备份提示 ----
if [ -f "$OUT/last.pt" ]; then
  echo "[session] 发现 checkpoint，续训"
  python -m src.train "${COMMON[@]}" --resume "$OUT/last.pt" 2>&1 | tee -a "$LOG"
else
  echo "[session] 无 checkpoint，从头训"
  python -m src.train "${COMMON[@]}" 2>&1 | tee -a "$LOG"
fi
RC=${PIPESTATUS[0]}

echo
echo "────────────────────────────────────────────────────"
if [ "$RC" -ne 0 ]; then
  echo " 本轮异常退出 rc=$RC，看 $LOG 末尾"
else
  echo " 本轮正常收工"
fi
ls -1t "$OUT"/*.pt 2>/dev/null | head -3 | while read -r f; do
  echo "   $(basename "$f")  $(du -h "$f" | cut -f1)"
done
echo
echo " 下一轮：bash scripts/session.sh $HOURS"
echo " 异地备份（防实例被删，建议每 2-3 轮做一次）：bash scripts/backup.sh"
echo "────────────────────────────────────────────────────"
exit "$RC"
