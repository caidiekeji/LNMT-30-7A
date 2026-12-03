#!/bin/bash
# v3 一键：语料 -> 过拟合闸门 -> 训练 -> 评测。全程 CPU，支持断点续训与训练后自动停机。
#
#   bash run_v3.sh prep                仅准备语料（data/v3）
#   bash run_v3.sh train               仅训练（自动 resume）
#   bash run_v3.sh all                 全流程
#   bash run_v3.sh eval                用束搜索评测 runs/v3/last.pt
#   bash run_v3.sh preflight           只做数据体检（几秒），不训练
#   bash run_v3.sh smoke               300 步真数据冒烟 + 续训接续验证 + 小样本评测（约 35 分钟）
#   AUTO_STOP=1 bash run_v3.sh all     跑完尝试停实例
#
# 环境变量：
#   PER_PAIR   每个语种对上限（默认 80000，扩到 200000 需要约 5 次会话）
#   CFG        配置文件名（默认 cpu_8core）
#   EPOCHS     覆盖配置里的 epochs
#   NOSIM=1    跳过语义过滤（快，但脏数据多）
#   OVF=0      跳过错拟合闸门（不建议）
#   AUTO_STOP  1 = 跑完尝试 kill -TERM 1
set -uo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd); cd "$ROOT"
STAGE=${1:-all}
SHIP_URL=${SHIP_URL:-https://aka.doubaocdn.com/s/71Yd2MwGM6}
mkdir -p runs data
LOG=runs/v3_$(date +%Y%m%d_%H%M).log

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
NPROC=$(nproc)
PER_PAIR=${PER_PAIR:-80000}
CFG=${CFG:-configs/cpu_8core.yaml}
OVER=${OVER:-2}
SIM_MODEL=${SIM_MODEL:-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2}
export OMP_NUM_THREADS=$NPROC MKL_NUM_THREADS=$NPROC NM_THREADS=$NPROC
AUTO_STOP=${AUTO_STOP:-0}

echo "== stage=$STAGE per_pair=$PER_PAIR cfg=$CFG core=$NPROC $(date) ==" | tee -a "$LOG"

if ! python -c "import pyarrow" 2>/dev/null; then
  echo "[dep] 安装 pyarrow" | tee -a "$LOG"
  pip install -q "pyarrow>=14,<17" 2>&1 | tail -2 | tee -a "$LOG"
fi

if [ ! -f data/ship/zh-de.tsv ]; then
  echo "[ship] 下载预筛语料包" | tee -a "$LOG"
  curl -sL --max-time 900 -o data/ship.tar.gz "$SHIP_URL" \
    && tar xzf data/ship.tar.gz -C data && rm -f data/ship.tar.gz
  [ -f data/ship/zh-de.tsv ] || { echo "[fail] 预筛包解压失败" | tee -a "$LOG"; exit 1; }
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "prep" ]; then
  python -c "import sentence_transformers" 2>/dev/null || \
    pip install -q sentence-transformers 2>&1 | tail -2 | tee -a "$LOG"
  echo "[1/3] 语料生产（字符配平 BPE + 八道闸门 + 打包）" | tee -a "$LOG"
  SIM_ARGS=""
  [ "${NOSIM:-0}" = "1" ] && SIM_ARGS="--no-sim"
  python scripts/prep.py --out data/v3 --raw data/raw \
    --pairs zh-en,zh-ru,zh-ko,zh-vi,zh-ja,zh-de \
    --per-pair "$PER_PAIR" --vocab-size 32768 --local-dir data/ship \
    --bpe-chars-per-lang 3000000 \
    --over "$OVER" --sim-model "$SIM_MODEL" $SIM_ARGS 2>&1 | tee -a "$LOG"
  [ ${PIPESTATUS[0]} -ne 0 ] && { echo "[fail] 语料阶段失败" | tee -a "$LOG"; exit 1; }
  # 数据自检统一走 src/preflight.py（八道闸门 + 分词器自洽 + 脏残留）：
  # 它是唯一权威，旧的 scripts/inspect_v2.py 已经删掉，避免两套判据给出不同结论。
  echo "[check] 数据体检（preflight）" | tee -a "$LOG"
  python -m src.train --config "$CFG" --data data/v3 --out runs/v3 --dry-run 2>&1 | tee -a "$LOG"
  [ ${PIPESTATUS[0]} -ne 0 ] && { echo "[fail] 数据体检失败，拒绝开训" | tee -a "$LOG"; exit 1; }
  [ "$STAGE" = "prep" ] && { echo "[done] 只做语料，退出"; exit 0; }
fi

if [ "$STAGE" = "preflight" ]; then
  python -m src.train --config "$CFG" --data data/v3 --out runs/v3 --dry-run 2>&1 | tee -a "$LOG"
  exit ${PIPESTATUS[0]}
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "train" ]; then
  # 体检必须在 Gate2 之前：数据是旧分词器生成的，过拟合测试也会"顺利通过"（它只背 8 句），
  # 然后几十小时全白跑。这里几秒钟就能拦掉。
  echo "[preflight] 数据体检" | tee -a "$LOG"
  python -m src.train --config "$CFG" --data data/v3 --out runs/v3 --dry-run 2>&1 | tee -a "$LOG"
  [ ${PIPESTATUS[0]} -ne 0 ] && { echo "[fail] 数据体检未通过，拒绝开训" | tee -a "$LOG"; exit 1; }
  # Gate 2：过拟合测试。8 条样本背不下来说明管线有 bug，10 分钟换几小时。
  if [ "${OVF:-1}" = "1" ]; then
    echo "[gate2] 过拟合测试" | tee -a "$LOG"
    python scripts/overfit_test.py --config "$CFG" --data data/v3 --steps "${OVF_STEPS:-250}" 2>&1 | tee -a "$LOG"
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
      echo "[fail] 过拟合未通过，禁止开训" | tee -a "$LOG"; exit 1
    fi
  fi
  echo "[2/3] 训练（12 方向 / 语言 token 条件化 / GELU）" | tee -a "$LOG"
  RES=""
  [ -f runs/v3/last.pt ] && RES="--resume runs/v3/last.pt" && echo "[resume] 从 last.pt 续训" | tee -a "$LOG"
  EPOCH_ARG=""
  [ -n "${EPOCHS:-}" ] && EPOCH_ARG="--epochs $EPOCHS"
  python -m src.train --config "$CFG" --data data/v3 --out runs/v3 $RES $EPOCH_ARG 2>&1 | tee -a "$LOG"
  RC=${PIPESTATUS[0]}
  [ $RC -ne 0 ] && { echo "[fail] 训练失败 rc=$RC" | tee -a "$LOG"; exit 1; }
  echo "[3/3] 束搜索评测（beam=4，n=200/方向）" | tee -a "$LOG"
  python -m src.evaluate --ckpt runs/v3/last.pt --data data/v3 --n 200 --beam 4 \
    --out runs/v3/eval_beam4.json 2>&1 | tee -a "$LOG"
  [ ${PIPESTATUS[0]} -ne 0 ] && { echo "[fail] 评测失败" | tee -a "$LOG"; exit 1; }
fi

if [ "$STAGE" = "smoke" ]; then
  # 真数据冒烟：只回答四个问题 —— 步时多少、eval 会不会崩、checkpoint 写不写得下、
  # 中断后能不能精确接上（这是 train.py 这轮改动最多的地方，玩具数据测不出真问题）。
  echo "[smoke] 300 步（真数据、真 batch_tokens）" | tee -a "$LOG"
  rm -rf runs/v3_smoke
  python -m src.train --config "$CFG" --data data/v3 --out runs/v3_smoke \
    --max-steps 300 --eval-samples 48 2>&1 | tee -a "$LOG"
  [ ${PIPESTATUS[0]} -ne 0 ] && { echo "[fail] 冒烟训练失败" | tee -a "$LOG"; exit 1; }
  echo "[smoke] 续训 10 步，验证 (epoch,batch_idx) 接续" | tee -a "$LOG"
  python -m src.train --config "$CFG" --data data/v3 --out runs/v3_smoke \
    --resume runs/v3_smoke/last.pt --max-steps 310 --eval-samples 48 2>&1 | tee -a "$LOG"
  grep -q "\[resume\] step=300" "$LOG" \
    && echo "[smoke] 续训接续 OK" | tee -a "$LOG" \
    || { echo "[fail] 续训没有从 step=300 接上" | tee -a "$LOG"; exit 1; }
  echo "[smoke] 小样本评测（每方向 20 句，只看会不会崩，不看分数）" | tee -a "$LOG"
  python -m src.evaluate --ckpt runs/v3_smoke/last.pt --data data/v3 --n 20 --beam 4 \
    --out runs/v3_smoke/eval.json 2>&1 | tee -a "$LOG"
  [ ${PIPESTATUS[0]} -ne 0 ] && { echo "[fail] 评测失败" | tee -a "$LOG"; exit 1; }
  echo "[smoke] 通过：可以开全量" | tee -a "$LOG"
  grep -E "step.*tok/s" "$LOG" | tail -3
  exit 0
fi

if [ "$STAGE" = "eval" ]; then
  python -m src.evaluate --ckpt runs/v3/last.pt --data data/v3 --n 200 --beam 4 \
    --out runs/v3/eval_beam4.json 2>&1 | tee -a "$LOG"
  [ ${PIPESTATUS[0]} -ne 0 ] && { echo "[fail] 评测失败" | tee -a "$LOG"; exit 1; }
fi

# DONE 只在全流程无错返回时才写，避免"看到 DONE 以为跑完"（LESSONS P22）
date +%s > runs/DONE
if [ "$AUTO_STOP" = "1" ]; then
  echo "[auto-stop] 30 秒后尝试关闭实例" | tee -a "$LOG"
  sync; sleep 30; kill -TERM 1 2>/dev/null || true
fi
