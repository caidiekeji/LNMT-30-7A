#!/usr/bin/env bash
# 把 checkpoint 备份到**实例之外**——唯一能扛住"实例被删除"的手段。
#
#   bash scripts/backup.sh              # 自动选一个可用通道
#   bash scripts/backup.sh local        # 只打包成本地 tar（再自己下载）
#
# 通道优先级：
#   1. 魔搭数据集仓库（需要 MS_REPO=用户名/仓库名 且已 modelscope login）
#   2. 本地打包成 runs/backup-<时间>.tar.gz，提示你下载
#
# 只备份 best.pt 与最新 2 个 snap，不备份优化器状态（那部分可以重新训练出来，
# 但权重本身不能）。
set -uo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-runs/v3}"
MODE="${1:-auto}"
STAMP="$(date +%m%d-%H%M)"

if [ ! -d "$OUT" ]; then
  echo "[backup] 没有 $OUT，跳过"
  exit 0
fi

FILES=()
[ -f "$OUT/best.pt" ] && FILES+=("$OUT/best.pt")
while read -r f; do FILES+=("$f"); done < <(ls -1t "$OUT"/snap_*.pt 2>/dev/null | head -2)
[ -f "$OUT/metrics.jsonl" ] && FILES+=("$OUT/metrics.jsonl")

if [ ${#FILES[@]} -eq 0 ]; then
  echo "[backup] $OUT 里没有可备份的文件"
  exit 0
fi

echo "[backup] 待备份："
for f in "${FILES[@]}"; do echo "   $(basename "$f")  $(du -h "$f" | cut -f1)"; done

# ---- 通道 1：魔搭数据集 ----
if [ "$MODE" = "auto" ] && [ -n "${MS_REPO:-}" ]; then
  echo "[backup] 上传到魔搭数据集 $MS_REPO ..."
  python - "$MS_REPO" "$STAMP" "${FILES[@]}" <<'PY'
import sys
repo, stamp = sys.argv[1], sys.argv[2]
files = sys.argv[3:]
try:
    from modelscope.hub.api import HubApi
except ImportError:
    print("  未安装 modelscope，回退到本地打包")
    sys.exit(2)
api = HubApi()
try:
    for f in files:
        api.upload_file(
            repo_id=repo,
            path_or_fileobj=f,
            path_in_repo=f"{stamp}/{f.split('/')[-1]}",
            commit_message=f"checkpoint {stamp}",
        )
        print("  已上传", f.split('/')[-1])
except Exception as e:
    print("  上传失败：", str(e)[:200])
    sys.exit(2)
PY
  if [ $? -eq 0 ]; then
    echo "[backup] 完成，实例删了也能从 $MS_REPO 取回"
    exit 0
  fi
fi

# ---- 通道 2：本地打包 ----
DEST="$OUT/backup-$STAMP.tar.gz"
tar czf "$DEST" "${FILES[@]}" 2>/dev/null
echo
echo "[backup] 已打包 $DEST  ($(du -h "$DEST" | cut -f1))"
echo "         这是**实例内**的副本，只能防误删，扛不住实例被删。"
echo "         要真正异地：把它下载到自己电脑，或配置 MS_REPO 后重跑本脚本。"
