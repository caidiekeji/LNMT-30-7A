#!/usr/bin/env bash
# 一条命令，从「刚 clone 下来」跑到「开始训练」。
#
#   bash start.sh              全自动：环境 → 依赖 → 语料 → 数据 → 闸门 → 冒烟 → 训练
#   bash start.sh --check      只体检环境，不下载不训练（几秒出结果）
#   HOURS=3 bash start.sh      本轮训练上限小时数（不传默认 7.5）
#
# 幂等：任何阶段中断，重跑同一条命令会从断点接着来 ——
#   不重下语料、不重跑 prep、不重跑过拟合闸门、自动从 last.pt 续训。
# 所以不需要记「上次跑到哪了」，也不需要任何额外参数。
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
HOURS="${HOURS:-7.5}"
CHECK=0
case "${1:-}" in --check|-c) CHECK=1 ;; esac

b()    { printf "\n\033[1m── %s ──\033[0m\n" "$*"; }
warn() { printf "   [warn] %s\n" "$*"; }
die()  { printf "\n[fail] %s\n\n" "$*"; exit 1; }

# ---------- 0 环境 ----------
b "0/5 环境"
command -v python >/dev/null || die "找不到 python"
PYV=$(python -c 'import sys;print("%d.%d"%sys.version_info[:2])')
CORES=$(nproc)
MEMG=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}')
FREEG=$(df -BG --output=avail . 2>/dev/null | tail -1 | tr -dc '0-9')
echo "   python $PYV / $CORES 核 / 内存 ${MEMG:-?}G / 磁盘可用 ${FREEG:-?}G"

# 平台持久目录各不相同：魔搭是 /mnt/workspace，飞桨是 /home/aistudio/work。
# 落在 /root、/tmp 里实例一停就全没，而且是跑到最后才发现 —— 直接拒绝。
# 两个都不存在（=本机）时不做限制。
PERSIST=""
for d in /mnt/workspace /home/aistudio; do
  if [ -d "$d" ]; then PERSIST="$d"; break; fi
done
if [ -n "$PERSIST" ] && [ -z "${NM_ALLOW_NONPERSISTENT:-}" ]; then
  case "$ROOT" in
    "$PERSIST"/*) ;;
    *) die "项目在 $ROOT，不在平台持久目录 $PERSIST 下。
       这个位置实例一停就清空，跑满一轮才发现就晚了。
       修：mv \"$ROOT\" $PERSIST/ && cd $PERSIST/$(basename "$ROOT") && bash start.sh" ;;
  esac
fi

if [ "${FREEG:-0}" -lt 25 ]; then warn "磁盘剩余不足 25G，prep 写 data/v3 时可能不够"; fi
if [ -n "${MEMG:-}" ] && [ "$MEMG" -lt 8 ]; then warn "内存不足 8G，建议把 configs/cpu_8core.yaml 的 batch_tokens 调小"; fi

if [ "$CHECK" = "1" ]; then
  echo
  echo "[check] 环境没问题。去掉 --check 就会开始跑。"
  exit 0
fi

# ---------- 1 依赖 ----------
b "1/5 依赖"
if python -c 'import torch, numpy, yaml' >/dev/null 2>&1; then
  echo "   torch / numpy / pyyaml 已就绪（$(python -c 'import torch;print(torch.__version__)' 2>/dev/null)）"
else
  echo "   缺核心依赖，安装 requirements.txt"
  pip install -q -r requirements.txt || die "依赖安装失败，看上面 pip 的输出"
fi

# ---------- 2 语料 ----------
b "2/5 预筛语料（zh-de / zh-ru）"
if [ -f data/v3/meta.json ]; then
  # 数据已经打包在本地，这一步完全用不上。跳过 = 整条链路零联网，
  # 在访问不了 OPUS / GitHub 的机器上也能直接开训。
  echo "   data/v3 已就绪，预筛包用不上，跳过（本步不联网）"
elif ! bash scripts/fetch_ship.sh; then
  warn "预筛语料没拿到。prep 会回退直连 OPUS 现拉 zh-de/zh-ru —— 明显更慢，但能跑"
  warn "想先修好再跑：bash scripts/fetch_ship.sh"
fi

# ---------- 2.5 镜像连通性 ----------
# 只在真要跑 prep 时检查。prep 的取数顺序是「人工语料(OPUS) → 预筛包 → HF 镜像
# → OPUS 兜底」；zh-ko / zh-vi / zh-ja 的大包（CCMatrix 319 / 588 / 787 MB，
# kaihe 5 GB）在 OPUS 直连的 20 KB/s 下要 4–11 小时。hf-mirror 通就是秒级，
# 不通就等于这个方向卡死。提前 6 秒告诉用户，比 40 分钟后才发现好。
if [ ! -f data/v3/meta.json ]; then
  b "2.5/5 检测 hf-mirror 连通性"
  if curl -sI -m 6 https://hf-mirror.com/ >/dev/null 2>&1; then
    echo "   hf-mirror 可达：zh-ko / zh-vi / zh-ja 的大包走这里"
  else
    warn "hf-mirror 不可达。zh-ko / zh-vi / zh-ja 会回退到 OPUS 直连，"
    warn "CCMatrix 的 319 / 588 / 787 MB 在 20 KB/s 下要 4–11 小时，等于卡死。"
    warn "10 秒后继续；要停下就先 Ctrl+C，把网络打通再跑。"
    sleep 10
  fi
fi

# ---------- 3 数据 ----------
b "3/5 语料生产（12 方向）"
if [ -f data/v3/meta.json ] && [ -f data/v3/train.src.npy ]; then
  echo "   data/v3 已存在，跳过（要重做：rm -rf data/v3 再跑本脚本）"
else
  bash run_v3.sh prep || die "语料阶段失败，看 runs/v3_*.log 末尾"
fi

# ---------- 4 闸门 ----------
b "4/5 过拟合闸门"
if [ -f runs/v3/last.pt ]; then
  echo "   已有 checkpoint，这道闸已经过了，跳过"
else
  python scripts/overfit_test.py --config configs/cpu_8core.yaml \
      --data data/v3 --steps 250 \
    || die "过拟合测试没过：8 条样本都背不下来，说明管线有 bug。不要开训，先查"
fi

# ---------- 5 训练 ----------
b "5/5 训练（本轮上限 ${HOURS}h，到点自动存盘）"
bash scripts/session.sh "$HOURS"
RC=$?

echo
if [ "$RC" -eq 0 ]; then
  echo "本轮正常收工。继续下一轮还是这一条命令：bash start.sh"
else
  echo "本轮异常退出 rc=$RC，看 logs/session_*.log 末尾"
fi
exit "$RC"
