#!/usr/bin/env bash
# LNMT-30-7A · AI Studio GPU 一键启动
#
#   bash aistudio_boot.sh
#
# 自动做五件事：查 torch → 取代码包 → 产数据 → 过拟合闸门 → 按剩余窗口训到点存盘。
# 幂等：中途断了重跑同一条命令，已完成的步骤自动跳过，last.pt 在就续训。
set -uo pipefail

WINDOW_MIN="${WINDOW_MIN:-240}"      # 这个实例从开出来到被回收的总分钟数
PKG_URL="https://aka.doubaocdn.com/s/AK6l6x60AK"
PKG_SHA="d73bd57c9a28b28af45c0e27f8ba917de29caea74da0e217ce9140dcc717dbb1"
WORK="${WORK:-/home/aistudio/work}"
DIR="$WORK/LNMT-30-7A-v3"
T0=$(date +%s)

say() { printf "\n\033[1m== %s ==\033[0m\n" "$*"; }
info() { printf "   %s\n" "$*"; }
die() { printf "\n\033[1m[fail]\033[0m %s\n\n" "$*"; exit 1; }
elapsed() { echo $(( ($(date +%s) - T0) / 60 )); }

mkdir -p "$WORK" || die "建不了 $WORK"
cd "$WORK" || die "进不了 $WORK"

# ---------- 1 torch ----------
say "1/5 检查 torch 与 GPU"
if ! python -c "import torch" >/dev/null 2>&1; then
  info "镜像里没有 torch，开始安装（约 2GB，5–20 分钟）"
  pip install -q torch --index-url https://download.pytorch.org/whl/cu121 \
    || pip install -q torch \
    || pip install -q torch -i https://pypi.tuna.tsinghua.edu.cn/simple \
    || die "torch 装不上。换一个自带 torch 的环境再跑本脚本"
fi
python - <<'PY' || die "CUDA 不可用：当前不是 GPU 实例，回列表页重开 GPU 环境"
import torch, sys
print(f"   torch {torch.__version__}  cuda={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit(1)
p = torch.cuda.get_device_properties(0)
print(f"   GPU {p.name}  {p.total_memory/1024**3:.1f} GB  bf16={torch.cuda.is_bf16_supported()}")
PY

# ---------- 2 代码包 ----------
say "2/5 取代码包"
if [ ! -f "$WORK/v3.tar.gz" ]; then
  info "下载约 194MB"
  curl -fL --retry 3 --retry-delay 2 -o "$WORK/v3.tar.gz" "$PKG_URL" || die "下载失败，重跑本脚本会续上"
fi
echo "$PKG_SHA  $WORK/v3.tar.gz" | sha256sum -c --quiet || die "包校验不符，删掉 $WORK/v3.tar.gz 重跑"
info "sha256 校验通过"
if [ ! -d "$DIR" ]; then tar xzf "$WORK/v3.tar.gz" -C "$WORK" || die "解压失败"; fi
cd "$DIR" || die "进不了 $DIR"
info "项目 $DIR"

# ---------- 3 数据 ----------
say "3/5 产数据（清洗 + BPE，约 25–40 分钟）"
if [ -f data/v3/meta.json ] && [ -f data/v3/train.src.npy ]; then
  info "data/v3 已就绪，跳过"
else
  bash run_v3.sh prep || die "数据阶段失败，看 runs/v3_*.log 末尾"
fi

# ---------- 4 闸门 ----------
say "4/5 过拟合闸门（8 条样本必须背下来，否则说明管线有 bug）"
if [ -f runs/v3/last.pt ]; then
  info "已有 checkpoint，这关早过了，跳过"
else
  python scripts/overfit_test.py --config configs/cpu_8core.yaml \
      --data data/v3 --steps 250 || die "闸门没过，别开训，把日志发我"
fi

# ---------- 5 训练 ----------
say "5/5 训练"
USED=$(elapsed)
LEFT=$(( WINDOW_MIN - USED - 12 ))
if [ "$LEFT" -lt 30 ]; then
  die "只剩 ${LEFT} 分钟，不够训。数据已经产好了：下次重开实例直接再跑本脚本，会跳过前三步直接训"
fi
HOURS=$(awk "BEGIN{printf \"%.2f\", $LEFT/60}")
EP="${EPOCHS:-12}"
info "已用 ${USED} 分钟，训练窗口 ${HOURS}h（到点自动存 last.pt 并退出）"
info "epochs=$EP"
echo
HOURS="$HOURS" EPOCHS="$EP" bash start.sh
RC=$?

# ---------- 收尾：把现场打成包 ----------
say "收尾：日志快照"
bash scripts/log_bundle.sh 2>/dev/null || info "log_bundle 没跑起来，不影响 checkpoint"
cp -f logs_bundle_*.tar.gz "$WORK"/ 2>/dev/null && info "日志包已放到 $WORK/（文件树里右键下载）"
echo
info "checkpoint: $(ls -1t "$DIR"/runs/v3/*.pt 2>/dev/null | head -1)"
info "下一轮直接重跑本脚本，会自动续训"
exit "$RC"
