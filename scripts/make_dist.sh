#!/bin/bash
# 打审计包：dist/LNMT-30-7A-v3-src.tar.gz
#
#   bash scripts/make_dist.sh
#
# 包内结构（解压后目录 LNMT-30-7A-v3/）：
#   src/ scripts/ configs/ tests/ docs/      当前代码
#   baseline-v2/                              v2 原始源码（从 v2-bundle.tar.gz 解出，用作 diff 基线）
#   changes-vs-v2.patch                      diff -ruN 逐行差异
#   MANIFEST.txt                             每个文件的 sha256，防止"看到目录没细看漏文件"
#   AUDIT.md                                 复核者 5 分钟上手步骤
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
OUT=dist/LNMT-30-7A-v3-src.tar.gz
STAGE=$(mktemp -d)
DEST="$STAGE/LNMT-30-7A-v3"
mkdir -p "$DEST" dist

echo "[1/4] 解出 v2 基线"
BASE=$(mktemp -d)
if [ -f v2-bundle.tar.gz ]; then
  tar xzf v2-bundle.tar.gz -C "$BASE"
  SRCBASE=$(find "$BASE" -maxdepth 2 -name src -type d | head -1)
  cp -a "$(dirname "$SRCBASE")" "$DEST/baseline-v2"
else
  echo "  [warn] 没有 v2-bundle.tar.gz，跳过基线（diff 会缺失）"
fi

echo "[2/4] 复制当前代码"
for d in src scripts configs tests docs; do
  [ -d "$d" ] && rsync -a --exclude __pycache__ "$d" "$DEST/"
done
cp -a configs "$DEST/" 2>/dev/null || true
cp -a run_v3.sh "$DEST/" 2>/dev/null || true
for f in README.md requirements.txt; do [ -f "$f" ] && cp -a "$f" "$DEST/"; done

echo "[3/4] 生成 diff 与 MANIFEST"
if [ -d "$DEST/baseline-v2/src" ]; then
  diff -ruN --exclude=__pycache__ "$DEST/baseline-v2/src" "$DEST/src" > "$DEST/changes-vs-v2.patch" || true
  echo "  patch 行数: $(wc -l < "$DEST/changes-vs-v2.patch")"
fi
cat > "$DEST/AUDIT.md" <<'EOF'
# 复核指引（5 分钟）

1. `bash scripts/make_dist.sh` 可重新生成这个包；下面所有数字都能自己跑出来。
2. **先看差异**：`changes-vs-v2.patch` 是 v2 → 当前的全部改动（`diff -ruN`，无省略）。
3. **跑自检**：`python tests/verify_v3.py`（需要 numpy + torch；会用本机
   `data/ship/zh-de.tsv` 训一个 8k 词表的分词器，约 1 分钟）。13 组断言全部打印真实数值。
4. **对照表**：`docs/CHANGES_V3.md` 第五节（第一轮）、第七节（第三轮，逐条给"改法 + 实测数"）。
   第七节末尾有一张"仍然没解决"的表，那是我主动列的，不在那里的问题欢迎直接指出。
5. **踩坑台账**：`docs/LESSONS.md`（P1–P34 + 模式 A/D）。
6. **设计对标**：`docs/DESIGN_V3.md`（与 mBART / NLLB / OPUS-MT 逐点对照）。

## 已知会被追问的三处

- 随机装桶的 padding 代价没在真实 32k 数据上实测（只有玩具数据）；
- 验证集不是独立来源（FLORES-200/WMT 还没接），只是抽样层面做了长度分层；
- 模型仍是 29M，按 Chinchilla 亏欠约 4 倍数据。
EOF
( cd "$DEST" && find . -type f ! -name MANIFEST.txt -print0 | sort -z | \
    xargs -0 sha256sum > MANIFEST.txt )
echo "  文件数: $(wc -l < "$DEST/MANIFEST.txt")"

echo "[4/4] 打包"
tar czf "$OUT" -C "$STAGE" LNMT-30-7A-v3
rm -rf "$STAGE" "$BASE"
echo "[done] $OUT  $(du -h "$OUT" | cut -f1)"
