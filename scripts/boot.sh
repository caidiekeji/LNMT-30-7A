#!/usr/bin/env bash
# LNMT-30-7A · AI Studio GPU 一键启动
#
#   bash aistudio_boot.sh
#
# 自动做五件事：查 torch → 取代码包 → 产数据 → 过拟合闸门 → 按剩余窗口训到点存盘。
# 幂等：中途断了重跑同一条命令，已完成的步骤自动跳过，last.pt 在就续训。
set -uo pipefail

PKG_URL="https://aka.doubaocdn.com/s/C6N5V0YxL6"
PKG_SHA="f140361a38bd569accbf21ffcab1645b241acd414d4982611b33c25f611d06d5"
# 平台自适应：魔搭持久盘 /mnt/workspace（单次 8h），飞桨 /home/aistudio/work（单次 4h）
if [ -n "${WORK:-}" ]; then
  :
elif [ -d /mnt/workspace ]; then
  WORK="/mnt/workspace"; PLATFORM="modelscope"
elif [ -d /home/aistudio ]; then
  WORK="/home/aistudio/work"; PLATFORM="aistudio"
else
  WORK="$HOME/nmt"; PLATFORM="local"
fi
if [ -z "${WINDOW_MIN:-}" ]; then
  if [ "$PLATFORM" = "aistudio" ]; then WINDOW_MIN=240; else WINDOW_MIN=480; fi
fi
DIR="$WORK/LNMT-30-7A-v3"
T0=$(date +%s)

say() { printf "\n\033[1m== %s ==\033[0m\n" "$*"; }
info() { printf "   %s\n" "$*"; }
die() { printf "\n\033[1m[fail]\033[0m %s\n\n" "$*"; exit 1; }
elapsed() { echo $(( ($(date +%s) - T0) / 60 )); }

# 分片并发下载。单连接实测只有 50KB/s，194MB 要 68 分钟，4 小时窗口扛不住；
# CDN 支持 Range（返回 206），8 路并行能到 400KB/s 上下。8 路而不是 16 路，
# 是为了避开有的 CDN 对单 IP 并发限流，且 0–7 是单字符，cat 排序不会乱。
dl() {
  local url=$1 out=$2 n=8
  # -L 不能省：CDN 前面挂了 302，不跟随就永远看不到真正的 206，
  # 分片判断会静默退化成单线程，白等一小时。
  local code
  code=$(curl -sL -o /dev/null -w '%{http_code}' -r 0-1023 -m 20 "$url" 2>/dev/null)
  if [ "$code" != "206" ]; then
    info "CDN 不支持分片（探测返回 $code），单线程下载"
    curl -fL --retry 3 --retry-delay 2 -o "$out" "$url"
    return $?
  fi
  local size
  # 不能用 HEAD 取 Content-Length：这个 CDN 走 chunked 编码，HEAD 里根本没有
  # content-length，取到空值就会静默退回单线程，194MB 又变成 68 分钟。
  # 用 Range 0-0 的 Content-Range（bytes 0-0/202597769）反推总大小，最可靠。
  size=$(curl -sL -o /dev/null -D - -r 0-0 -m 20 "$url" 2>/dev/null \
         | tr -d '\r' | awk 'tolower($1)=="content-range:"{print $3; exit}')
  size="${size##*/}"
  if [ -z "${size:-}" ] || [ "$size" = "0" ]; then
    size=$(curl -sIL -m 20 "$url" | tr -d '\r' \
           | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  fi
  if [ -z "${size:-}" ]; then
    curl -fL --retry 3 --retry-delay 2 -o "$out" "$url"
    return $?
  fi
  local chunk=$(( (size + n - 1) / n ))
  local pids=() i s e
  for i in $(seq 0 $((n-1))); do
    s=$(( i * chunk )); e=$(( s + chunk - 1 ))
    [ "$e" -ge "$size" ] && e=$(( size - 1 ))
    curl -fsL -r "$s-$e" -m 2400 -o "$out.part.$i" "$url" &
    pids+=($!)
  done
  local fail=0
  for i in "${pids[@]}"; do wait "$i" || fail=1; done
  if [ "$fail" -ne 0 ]; then
    info "有分片失败，回退单线程"
    rm -f "$out".part.*
    curl -fL --retry 3 --retry-delay 2 -o "$out" "$url"
    return $?
  fi
  cat "$out".part.0 "$out".part.1 "$out".part.2 "$out".part.3 \
      "$out".part.4 "$out".part.5 "$out".part.6 "$out".part.7 > "$out"
  rm -f "$out".part.*
  return 0
}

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
python - <<'PY'
import torch
print(f"   torch {torch.__version__}  cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"   GPU {p.name}  {p.total_memory/1024**3:.1f} GB  bf16={torch.cuda.is_bf16_supported()}")
else:
    print(f"   CPU {torch.get_num_threads()} 线程（魔搭免费实例本来就是 CPU，正常）")
PY
HAS_GPU=$(python -c "import torch;print(1 if torch.cuda.is_available() else 0)")

# ---------- 2 代码包 ----------
say "2/5 取代码包"
if [ ! -f "$WORK/v3.tar.gz" ]; then
  info "下载约 194MB（8 路并发）"
  _t=$(date +%s)
  dl "$PKG_URL" "$WORK/v3.tar.gz" || die "下载失败，重跑本脚本会续上"
  _s=$(( $(date +%s) - _t ))
  info "下载完成，用了 ${_s}s（平均 $(( 202597769 / (_s + 1) / 1024 )) KB/s）"
fi
echo "$PKG_SHA  $WORK/v3.tar.gz" | sha256sum -c --quiet || die "包校验不符，删掉 $WORK/v3.tar.gz 重跑"
info "sha256 校验通过"
# 无条件解压：目录已存在时也要用新包覆盖代码。包里不含 runs/ 和 data/v3，
# 所以旧 checkpoint 和已产好的数据不会被冲掉 —— 但代码必须是这一版。
tar xzf "$WORK/v3.tar.gz" -C "$WORK" || die "解压失败"
cd "$DIR" || die "进不了 $DIR"
info "项目 $DIR"

# ---------- 3 数据 ----------
say "3/5 产数据（清洗 + BPE，约 25–40 分钟）"
if [ -f data/v3/meta.json ] && [ -f data/v3/train.src.npy ]; then
  info "data/v3 已就绪，跳过"
else
  bash run_v3.sh prep || die "数据阶段失败，看 runs/v3_*.log 末尾"
fi

# ---------- 3.5 旧 checkpoint 的 eos_weight 必须对得上 ----------
# 上一轮那个 last.pt 记着 eos_weight=1.0。续训时 train.py 会沿用 checkpoint 里的值，
# 等于这次的修复完全没生效 —— 再跑八小时还是同一条曲线。所以先验，不对就改名让路。
if [ -f runs/v3/last.json ]; then
  OLD_EW=$(python -c "
import json
print(json.load(open('runs/v3/last.json')).get('eos_weight','?'))
" 2>/dev/null || echo "?")
  WANT_EW=$(grep -E '^[[:space:]]*eos_weight:' configs/cpu_8core.yaml | head -1 | awk '{print $2}')
  WANT_EW="${WANT_EW:-2.0}"
  if [ "$OLD_EW" != "$WANT_EW" ]; then
    BAK="runs/v3_old_ew${OLD_EW}_$(date +%m%d-%H%M)"
    info "旧 checkpoint 的 eos_weight=$OLD_EW，配置要求 $WANT_EW，接上去等于白跑"
    info "已改名到 $BAK，本轮从头训"
    mv runs/v3 "$BAK"
  else
    info "旧 checkpoint 的 eos_weight=$OLD_EW，与配置一致，可以续训"
  fi
fi

# ---------- 4 闸门 ----------
say "4/5 过拟合闸门（8 条样本必须背下来，否则说明管线有 bug）"
if [ -f runs/v3/last.pt ]; then
  info "已有 checkpoint，这关早过了，跳过"
else
  python scripts/overfit_test.py --config configs/cpu_8core.yaml \
      --data data/v3 --steps 250 || die "闸门没过，别开训，把日志发我"
fi

# ---------- 4.5 真实 batch 冒烟 ----------
# 上面那道闸门只用 8 条样本，autoenv 算出来的 92K token batch 根本喂不满，
# 显存压力和真实训练不是一个量级 —— 闸门过了不等于真跑不 OOM。
# 这一步按正式配置真跑 60 步：显存、NaN、速度、loss 在不在降，一分钟内全暴露，
# 而不是四小时后回来发现崩在第一个 step。
say "4.5/5 真实 batch 冒烟（60 步，约 1 分钟）"
rm -rf runs/smoke
python -m src.train --config configs/cpu_8core.yaml --data data/v3 \
    --out runs/smoke --max-steps 60 > /tmp/smoke.log 2>&1
RC_S=$?
grep -E "^\[auto\]|^\[plan\]|^\{" /tmp/smoke.log | tail -6
if [ "$RC_S" -ne 0 ]; then
  if grep -qi "out of memory" /tmp/smoke.log; then
    info "显存不够，把 batch 上限压到 8192 再试一次（放大后约 51K token）"
    sed -i 's/^\([[:space:]]*\)batch_tokens: 16384/\1batch_tokens: 8192/' configs/cpu_8core.yaml
    rm -rf runs/smoke
    python -m src.train --config configs/cpu_8core.yaml --data data/v3 \
        --out runs/smoke --max-steps 60 > /tmp/smoke.log 2>&1
    RC_S=$?
    grep -E "^\[auto\]|^\{" /tmp/smoke.log | tail -4
  fi
  if [ "$RC_S" -ne 0 ]; then
    tail -20 /tmp/smoke.log
    die "冒烟没过。把上面这段发我，别开正式训练 —— 现在停下只损失几分钟"
  fi
fi
TOKS=$(grep -o "'tok/s': [0-9]*" /tmp/smoke.log | tail -1 | grep -o "[0-9]*$")
BATCH=$(grep -o "batch_tokens=[0-9]*" /tmp/smoke.log | head -1 | grep -o "[0-9]*$")
rm -rf runs/smoke
info "冒烟通过：batch ${BATCH:-?} token，实测 ${TOKS:-?} tok/s"

# ---------- 5 训练 ----------
say "5/5 训练"
USED=$(elapsed)
LEFT=$(( WINDOW_MIN - USED - 12 ))
if [ "$LEFT" -lt 30 ]; then
  die "只剩 ${LEFT} 分钟，不够训。数据已经产好了：下次重开实例直接再跑本脚本，会跳过前三步直接训"
fi
HOURS=$(awk "BEGIN{printf \"%.2f\", $LEFT/60}")
# GPU 单步快一个量级，配置里的 8 epoch 两小时就空转完了；CPU 上 8 epoch 正好吃满。
# lr 按总步数走 cosine，epoch 给少了末段降不到低位，给多了跑不完。
if [ "$HAS_GPU" = "1" ]; then EP="${EPOCHS:-12}"; else EP="${EPOCHS:-8}"; fi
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
