#!/usr/bin/env bash
# 确保 data/ship 里的预筛语料（zh-de / zh-ru）存在且完整。
#
#   bash scripts/fetch_ship.sh
#
# 幂等：文件已在位且 sha256 对得上就直接返回，不重复下载。
# 两个来源依次尝试，任一通过校验即成功；都失败就明确报错，不留下半截文件。
#
# 校验值不是装饰：语料被换过一版、下载被截断，都会让分词器和最终指标悄悄变样，
# 而训练不会报错。这里挡住比跑 8 小时后追查便宜得多。
set -uo pipefail
cd "$(dirname "$0")/.."
DIR=data/ship
mkdir -p "$DIR"

SZ_DE=88339907
SZ_RU=155364419
SHA_DE=d055c79cb2cd2e503251221a0201001963a4269ade082dfcebd325c78d64171a
SHA_RU=c3a6c74ffae5117d3fbe9f31383be8780e04b22c0854aa3c49f0262d5ea48ea8

# 源 1：整包（gzip 后约 89MB，一次请求）
PKG_URL="${SHIP_URL:-https://aka.doubaocdn.com/s/71Yd2MwGM6}"
# 源 2：单文件（约 234MB，整包失效时兜底）
DE_URL="${SHIP_DE_URL:-https://aka.doubaocdn.com/s/qTH2E7nI2t}"
RU_URL="${SHIP_RU_URL:-https://aka.doubaocdn.com/s/acem3i5Mgt}"

ok_one() { # $1=文件名 $2=字节数 $3=sha256
  [ -f "$DIR/$1" ] || return 1
  [ "$(stat -c%s "$DIR/$1" 2>/dev/null)" = "$2" ] || return 1
  [ "$(sha256sum "$DIR/$1" | cut -d' ' -f1)" = "$3" ] || return 1
}
ok_all() { ok_one zh-de.tsv "$SZ_DE" "$SHA_DE" && ok_one zh-ru.tsv "$SZ_RU" "$SHA_RU"; }

if ok_all; then
  echo "[ship] 已在位并校验通过：zh-de $(du -h "$DIR/zh-de.tsv" | cut -f1) / zh-ru $(du -h "$DIR/zh-ru.tsv" | cut -f1)"
  exit 0
fi

cleanup() { rm -rf "$DIR/zh-de.tsv.part" "$DIR/zh-ru.tsv.part" /tmp/shipx /tmp/ship.tar.gz; }
trap cleanup EXIT

try_pkg() {
  echo "[ship] 来源1：整包（~89MB）"
  curl -fL --retry 2 --retry-delay 3 --connect-timeout 20 --max-time 1800 \
       -o /tmp/ship.tar.gz "$PKG_URL" || return 1
  mkdir -p /tmp/shipx
  tar xzf /tmp/ship.tar.gz -C /tmp/shipx || return 1
  find /tmp/shipx -type f -name 'zh-de.tsv' -exec cp -f {} "$DIR/" \; 2>/dev/null
  find /tmp/shipx -type f -name 'zh-ru.tsv' -exec cp -f {} "$DIR/" \; 2>/dev/null
  ok_all
}

try_files() {
  echo "[ship] 来源2：单文件（~234MB）"
  curl -fL --retry 2 --retry-delay 3 --connect-timeout 20 --max-time 2400 \
       -o "$DIR/zh-de.tsv.part" "$DE_URL" && mv -f "$DIR/zh-de.tsv.part" "$DIR/zh-de.tsv" || return 1
  curl -fL --retry 2 --retry-delay 3 --connect-timeout 20 --max-time 2400 \
       -o "$DIR/zh-ru.tsv.part" "$RU_URL" && mv -f "$DIR/zh-ru.tsv.part" "$DIR/zh-ru.tsv" || return 1
  ok_all
}

for fn in try_pkg try_files; do
  if $fn; then
    echo "[ship] OK：zh-de $(stat -c%s "$DIR/zh-de.tsv") 字节 / zh-ru $(stat -c%s "$DIR/zh-ru.tsv") 字节，sha256 校验通过"
    exit 0
  fi
  echo "[ship] $fn 未成功（下载失败或校验不符），换下一个来源"
  rm -f "$DIR/zh-de.tsv" "$DIR/zh-ru.tsv"
done

cat <<'EOF'

[fail] 两个来源都没拿到校验通过的语料。

三种出路，按代价从低到高：
  1) 网络抖动，直接重跑：bash scripts/fetch_ship.sh
  2) 换自建地址（把包放到任意可直链的地方）：
     SHIP_URL=https://你的地址/ship.tar.gz bash scripts/fetch_ship.sh
  3) 不用预筛包，让 prep 回退直连 OPUS 现拉（zh-de/zh-ru 会比较慢，但能跑）：
     保持 data/ship 为空，直接 bash run_v3.sh prep

注意：不要手工塞一个来源不明的 zh-de.tsv 进来。分词器会用它的内容训练 BPE，
换成另一版语料，词表 id 全变，之前的 checkpoint 直接作废。
EOF
exit 1
