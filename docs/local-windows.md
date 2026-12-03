# 在本地 Windows 机器上训练

## 先看你机器的实际情况

| 部件 | 型号 | 能不能用来训练 |
| --- | --- | --- |
| CPU | i5-10400F（6 核 12 线程） | **能，这是你的主力** |
| 内存 | 16 GB | 够（数据打包后约 250 MB + 模型极小） |
| 硬盘 | 913 GB | 非常够，语料可以下满 |
| 显卡 | GeForce GT 710 2 GB | **不能**，见下 |

GT 710 是 2014 年的入门卡（GK208，算力 3.5），没有 Tensor Core，显存 2 GB。
现在的 PyTorch 官方轮子最低编译到 sm_50，这张卡连 kernel 都加载不了：
`CUDA error: no kernel image is available for execution on the device`。
它只适合点亮显示器，别在它身上浪费时间。

**结论：用 CPU 训。** i5-10400F 6 核跑这个 1.86M 参数的模型，大约是我这边
（2 核云主机）的 4–6 倍速度。

## 1. 装环境（PowerShell）

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pyyaml onnx onnxruntime
```

Python 用 3.10/3.11 最稳。不要装 CUDA 版 torch，装了也用不上 GT 710。

## 2. 准备数据（约 15–25 分钟，含下载）

```powershell
cd LNMT-30-7A
python scripts/prepare_data.py --out data\processed --vocab-size 8192 `
    --pairs en-zh,en-ru,en-ko,en-vi,en-ja,en-de `
    --corpora TED2020,QED,WikiMatrix --max-pairs 120000 `
    --bpe-sample-lines 600000
```

产出 `data\processed\{train,valid}.*.npy` 和 `tokenizer\`。
这一步我在云主机上跑过，同样的参数得到 143 万句对、8192 词表、约 250 MB。

## 3. 开始训练

```powershell
$env:OMP_NUM_THREADS=6          # 用物理核数，别用 12，超线程对这类矩阵运算没帮助
python -m src.train --config configs\real_cpu.yaml --data data\processed `
    --out runs\v1 --device cpu --eval-samples 64
```

先跑 1 小时看曲线，再决定要不要挂通宵：

- 每 50 步会打印 `loss / ppl / tok/s`，每 300 步跑一次验证集 chrF
- 中断了直接续：`--resume runs\v1\last.pt`
- 想限时：加 `--max-steps 3000`

**时间预估**（1.86M 参数，你的 CPU 约 3–5 万 token/s）：

| 范围 | 1 epoch | 建议 |
| --- | --- | --- |
| 全部 12 个方向（1.15 亿 token） | 40–65 分钟 | 先跑 2–3 epoch（2–3 小时） |
| 只要中英双向（1800 万 token） | 6–10 分钟 | 用来快速验证链路 |

先跑中英双向确认能收敛，再上 7 语，别一上来就挂 7 语。

## 4. 看结果

```powershell
python -m src.evaluate --ckpt runs\v1\best.pt --data data\processed --n 200
python -m src.infer --ckpt runs\v1\best.pt --tokenizer data\processed\tokenizer `
    --src-lang en --tgt-lang de --text "where is the train station"
```

`evaluate` 会按方向输出 chrF 表格，`infer` 直接看译文。

## 5. 判断"训到什么程度算能用"

| chrF | 体感 |
| --- | --- |
| < 15 | 基本是乱码，别上板 |
| 20–30 | 短句能看懂，长句崩 |
| 30–40 | 短句可用，日常场景勉强 |
| > 40 | 这个参数量的合理上限 |

我这边 2 核 CPU 跑 850 步（约 1000 万 token）时 chrF 只有 1.9，输出是
"在在在在"式的重复——这**不是代码 bug**，是训练量差了一个数量级。你在本地按上面的
规模跑 2–3 epoch，曲线应该会正常爬升。

## 6. 训好之后（可选）

```powershell
python -m src.export_onnx --ckpt runs\v1\best.pt --out export --src-len 32 --tgt-len 32
python scripts\export_tflite.py --onnx export\mt_static.onnx --out export
python scripts\pack_assets.py --merges data\processed\tokenizer\merges.txt `
    --model export\tflite\mt_static_full_integer_quant.tflite --out firmware\assets.bin
```

`export_tflite.py` 需要 TensorFlow，可以在同一台机器 `pip install tensorflow==2.19.*`
（CPU 版就行，转换不需要显卡）。

## 7. 常见问题

**`torch.load` 报 weights_only 相关错误**
代码里已经显式写了 `weights_only=False`，如果你改过文件记得保留。

**内存不够 / 训练被系统杀掉**
把 `configs\real_cpu.yaml` 里的 `batch_tokens` 从 12288 降到 8192。

**想更快**
把 `max_len` 从 96 降到 64，能省 20–30% 时间，代价是长句被截断。

**以后有显卡了**
换成 3060 12G / 4060Ti 16G，把 `--device cuda`，速度提升 10–20 倍，7 语跑 10 epoch
一两个小时就完事，那时才谈得上"产品级质量"。
