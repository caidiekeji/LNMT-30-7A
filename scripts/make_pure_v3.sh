#!/bin/bash
# 打「纯净 V3」源码包：只含 v3 在用的代码、脚本、测试、文档。
#
#   bash scripts/make_pure_v3.sh
#   -> dist/LNMT-30-7A-v3-pure.tar.gz
#
# 只含当前版本在用的代码、脚本、测试、文档。
# 不含历史版本源码、端侧导出资产、GPU 平台脚本、预筛语料。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="$ROOT/dist/pure/LNMT-30-7A-v3"
OUT="$ROOT/dist/LNMT-30-7A-v3-pure.tar.gz"

rm -rf "$ROOT/dist/pure"
mkdir -p "$STAGE"
cd "$ROOT"

# ---- 代码 ----
mkdir -p "$STAGE/src" "$STAGE/scripts" "$STAGE/tests" "$STAGE/configs" "$STAGE/docs" "$STAGE/data/ship"
cp src/__init__.py src/clean.py src/data.py src/dedup.py src/evaluate.py src/infer.py \
   src/metrics.py src/model.py src/preflight.py src/search.py src/tokenizer.py src/train.py \
   src/guard.py src/autoenv.py src/decode.py \
   "$STAGE/src/"
cp scripts/prep.py scripts/prepare_data.py scripts/hf_source.py scripts/fetch_heldout.py scripts/calibrate_sim.py \
   scripts/harvest_opus.py scripts/overfit_test.py scripts/progress.py scripts/make_pure_v3.sh \
   scripts/fetch_corpus.py scripts/session.sh scripts/backup.sh scripts/fetch_ship.sh \
   "$STAGE/scripts/"
cp tests/verify_v3.py tests/test_preflight.py tests/test_clean.py tests/audit_v3.py tests/test_autoenv.py tests/test_search_guard.py tests/test_label_pipeline.py tests/test_corpus_registry.py "$STAGE/tests/"
cp configs/cpu_8core.yaml configs/overfit_small.yaml "$STAGE/configs/"

# ---- 文档（设计 + 质量闸门 + 工作约定 + 修复台账）----
cp docs/DESIGN_V3.md docs/QUALITY_GATES.md docs/FIXES_V3.3.md \
   docs/WORKING_AGREEMENT.md docs/START_HERE.md docs/BACKUP.md docs/CORPUS_SHORTLIST.md \
   docs/启动训练.md "$STAGE/docs/"

# ---- 根文件 ----
cp README.md .gitignore run_v3.sh start.sh requirements.txt "$STAGE/"
chmod +x "$STAGE/run_v3.sh" "$STAGE/start.sh" "$STAGE/scripts/make_pure_v3.sh" \
         "$STAGE/scripts/session.sh" "$STAGE/scripts/fetch_ship.sh" "$STAGE/scripts/backup.sh"

cat > "$STAGE/data/ship/README.md" <<'EOF'
# 预筛语料放置处

`zh-de.tsv` / `zh-ru.tsv`（每行 `中文<TAB>目标语`，约 500 MB 合计）体积太大，
不随源码包分发。获取方式二选一：

1. 在国际带宽机器上跑 `python scripts/harvest_opus.py --out data/ship`；
2. 直接 `python scripts/prep.py --out data/v3`，它会走 hf-mirror 拉 zh-en/ko/ja/vi，
   zh-de / zh-ru 若本机没有预筛包则回退 OPUS 直连（慢）。

`tests/test_preflight.py` 需要 `zh-de.tsv` 作夹具；缺文件时它会明确 SKIP。
EOF

# ---- 清掉缓存与 macOS 垃圾 ----
find "$STAGE" -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -name "*.pyc" -delete 2>/dev/null || true
find "$STAGE" -name ".DS_Store" -delete 2>/dev/null || true

# ---- 自检：**代码、脚本、测试、配置**里不允许出现端侧导出依赖。
# docs/ 不在扫描范围；本脚本自身也要排除（它必须提到这些词）。
if grep -rIl --exclude-dir=docs --exclude=make_pure_v3.sh --exclude=.gitignore \
        "firmware/\|tflite\|export_tfl\|export_pd" "$STAGE" >/dev/null 2>&1; then
  echo "[fail] 代码里仍有端侧导出依赖："
  grep -rIl --exclude-dir=docs --exclude=make_pure_v3.sh --exclude=.gitignore \
       "firmware/\|tflite\|export_tfl\|export_pd" "$STAGE"
  exit 1
fi

# ---- 自检 2：导入可达性。
# 只 grep 字符串查不出"import 了被排除的模块"——纯净包第一版就是这样把
# prepare_data.py 漏掉了，用户解包后 prep.py 直接 ModuleNotFoundError。
# 任何模块导不进来即打包失败。
IMPORT_FAIL=0
for m in clean data dedup evaluate infer metrics model preflight search tokenizer train guard autoenv decode; do
  ( cd "$STAGE" && PYTHONDONTWRITEBYTECODE=1 python -c "import src.$m" ) >/dev/null 2>&1 || {
    echo "[fail] import src.$m 失败"; ( cd "$STAGE" && python -c "import src.$m" 2>&1 | tail -2 ); IMPORT_FAIL=1; }
done
for m in prep prepare_data hf_source fetch_heldout calibrate_sim harvest_opus overfit_test progress; do
  ( cd "$STAGE/scripts" && PYTHONDONTWRITEBYTECODE=1 python -c "import $m" ) >/dev/null 2>&1 || {
    echo "[fail] import scripts/$m 失败"; ( cd "$STAGE/scripts" && python -c "import $m" 2>&1 | tail -2 ); IMPORT_FAIL=1; }
done
[ "$IMPORT_FAIL" -eq 0 ] || { echo "[fail] 存在无法导入的模块，拒绝打包"; exit 1; }
echo "[ok] 全部模块可导入（含 guard / autoenv）"
find "$STAGE" -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -name "*.pyc" -delete 2>/dev/null || true

tar czf "$OUT" -C "$ROOT/dist/pure" LNMT-30-7A-v3
echo "[done] $OUT  $(du -h "$OUT" | cut -f1)  文件 $(find "$STAGE" -type f | wc -l) 个"
