#!/usr/bin/env bash
# 跑**一轮**训练。魔搭免费实例单次最长 8 小时，所以训练就是"跑一轮 → 停 → 再跑一轮"。
#
#   bash scripts/session.sh           # 默认 7.5 小时一轮（留 30 分钟余量存盘）
#   bash scripts/session.sh 7         # 7 小时一轮
#
# 脚本自己判断是"从头训"还是"续训"，你不需要记两条命令。
set -euo pipefail
cd "$(dirname "$0")/.."

HOURS="${1:-7.5}"
DATA="${DATA:-data/v3}"
OUT="${OUT:-runs/v3}"
CONF="${CONF:-configs/cpu_8core.yaml}"
LOGDIR="logs"
mkdir -p "$LOGDIR" "$OUT"

need_gb=$(python -c "print(8)")
free_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
echo "[session] 磁盘可用 ${free_gb} GB，本轮上限 ${HOURS}h"

# 打包产物没就绪就别开训——空跑 7.5 小时比什么都亏
for f in "$DATA/meta.json" "$DATA/train.src.npy" "$DATA/tokenizer/merges.txt"; do
  if [ ! -f "$f" ]; then
    echo "[session] 缺少 $f"
    echo "          先跑：python scripts/prep.py --out $DATA --raw data/raw --per-pair 150000"
    exit 1
  fi
done

COMMON=(--config "$CONF" --data "$DATA" --out "$OUT"
        --eval-samples 2400 --min-per-dir 200 --max-hours "$HOURS")

if [ -f "$OUT/last.pt" ]; then
  STEP=$(python -c "
import torch,sys
try:
    d=torch.load('$OUT/last.pt',map_location='cpu',weights_only=False)
    print(f\"step={d.get('step')} epoch={d.get('epoch')} best={d.get('best_chrf',-1):.2f}\")
except Exception as e:
    print('读取失败:',e)
" 2>/dev/null || echo "读取失败")
  echo "[session] 发现 $OUT/last.pt（$STEP），续训"
  LOG="$LOGDIR/session_$(date +%m%d-%H%M).log"
  echo "[session] 日志 -> $LOG"
  exec python -m src.train "${COMMON[@]}" --resume "$OUT/last.pt" 2>&1 | tee -a "$LOG"
else
  echo "[session] 无 checkpoint，从头开始"
  LOG="$LOGDIR/session_$(date +%m%d-%H%M).log"
  echo "[session] 日志 -> $LOG"
  exec python -m src.train "${COMMON[@]}" 2>&1 | tee -a "$LOG"
fi
