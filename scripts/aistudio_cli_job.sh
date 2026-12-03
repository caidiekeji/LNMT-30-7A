#!/usr/bin/env bash
# 用「访问令牌 + CLI」提交训练任务（不开网页、不需要点鼠标）
#
# 1) 取令牌：https://aistudio.baidu.com/account/accessToken
# 2) 令牌只放在你自己的终端环境变量里，不要写进代码、不要提交到仓库
#      export AISTUDIO_TOKEN=xxxxx
# 3) bash scripts/aistudio_cli_job.sh
#
# 说明：CLI 的参数随版本变化，提交子命令的具体 flag 以 `aistudio submit job -h` 为准。
set -e

if [ -z "$AISTUDIO_TOKEN" ]; then
  echo "请先 export AISTUDIO_TOKEN=<你的访问令牌>" >&2
  exit 1
fi

pip install -q --upgrade aistudio-sdk
aistudio config --token "$AISTUDIO_TOKEN"

# 把整个工程目录作为任务代码提交；data/ 和 runs/ 会在云端由脚本自己生成，不上传
aistudio submit job \
  --name "LNMT-30-7A-train-$(date +%m%d%H%M)" \
  --path "$(cd "$(dirname "$0")/.." && pwd)" \
  --command "bash scripts/aistudio_bootstrap.sh"

echo
echo "提交后在 CLI 或网页「模型产线 / 任务」里看日志："
echo "  aistudio list job"
echo "  aistudio logs --name <任务名>      # 具体子命令以 aistudio -h 为准"
