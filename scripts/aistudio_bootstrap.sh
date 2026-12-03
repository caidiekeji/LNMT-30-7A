#!/usr/bin/env bash
# AI Studio 终端一键跑：bash scripts/aistudio_bootstrap.sh
# 前提：代码在 /home/aistudio/work/LNMT-30-7A，且已切到 GPU 环境
set -e
cd "$(dirname "$0")/.."

python - <<'PY'
import paddle, sys
print(f"[env] paddle {paddle.__version__}  cuda={paddle.is_compiled_with_cuda()}")
if not paddle.is_compiled_with_cuda():
    sys.exit("[env] 当前不是 GPU 版飞桨，先切 GPU 环境再跑")
PY

pip install -q pyyaml onnx onnxruntime paddle2onnx

if [ ! -f data/real/meta.json ]; then
  echo "[data] 开始下载并打包语料（约 20 分钟）"
  python scripts/prepare_data.py --out data/real --raw data/raw \
    --vocab-size 8192 --pairs en-zh,en-ru,en-ko,en-vi,en-ja,en-de \
    --corpora TED2020,QED,WikiMatrix --max-pairs 120000 --bpe-sample-lines 600000
fi

RESUME=""
if [ -f runs/pd_v1/last.pdparams ]; then
  RESUME="--resume runs/pd_v1/last.pdparams"
  echo "[train] 检测到检查点，续训"
fi

python -m paddle_nmt.train --config configs/aistudio_v100.yaml --data data/real \
  --out runs/pd_v1 --amp --eval-samples 128 $RESUME

python -m paddle_nmt.export_onnx --ckpt runs/pd_v1/best.pdparams --out export_pd \
  --src-len 32 --tgt-len 32
echo "[done] 产物：runs/pd_v1/best.pdparams  export_pd/mt_static.onnx"
