# 在百度 AI Studio（飞桨）上训练

## 一、免费吗？

**框架免费，算力也有免费额度，但要实名认证。**

| 项目 | 情况 |
| --- | --- |
| PaddlePaddle 框架 | 完全免费开源（Apache 2.0） |
| AI Studio 平台 | 免费注册，需要**内地手机号 + 实名认证**才能用 GPU |
| 免费 GPU | 每日运行项目得 **8 算力点**，1 点约换 2 小时 **V100 16G**，即每天约 16 小时 |
| 等级加成 | 青铜/白银/黄金等按战力值给每周时长，V100 最高每周 48–168 小时；A100 需更高等级 |
| 限制 | 单次 Notebook 有运行时长上限，到点强制停止；高峰期要排队；免费额度**主要面向飞桨生态** |

结论：**对这个 1.86M 参数的模型，免费额度完全够用**。V100 上 7 语全量 1 epoch 约 10 分钟，
一天 16 小时等于能跑几十轮，早就收敛了。瓶颈不在额度，在"会话会被中断"，所以必须靠续训。

如果嫌排队烦，替代方案是 AutoDL：3090 24G 约 1.2–1.5 元/小时，一天 10 块钱随便跑。

## 二、准备工作

> **注意**：新注册账号的框架下拉框里可能只有 **PaddlePaddle 2.0.2 – 2.4.0**，没有 3.x。
> 选 **2.4.0** 即可——`paddle_nmt/` 已经做过 2.4 兼容（`set_device` 返回值、
> `named_sublayers`、Embedding 初始化三处都改了）。GPU 不在这里选，创建完项目后在
> 「启动环境」里选 V100。


1. 注册 https://aistudio.baidu.com ，完成实名认证
2. 右上角「创建项目」→ 类型选 **Notebook**
3. 框架选 **PaddlePaddle 3.x**，硬件先选 **CPU**（放代码、装依赖不烧算力点），跑训练前再切 GPU
4. 需要 `LNMT-30-7A.zip`（我给你的源码包）

## 三、不用网页：用访问令牌 + CLI 提交任务

AI Studio 提供访问令牌和命令行工具（`aistudio-sdk`），可以提交训练任务、看日志，
完全不点网页。适合"代码在本机、只想把训练丢上去跑"的用法。

```bash
export AISTUDIO_TOKEN=<你的访问令牌>     # 只在本地终端，别写进代码
bash scripts/aistudio_cli_job.sh
```

令牌在 https://aistudio.baidu.com/account/accessToken 获取。CLI 的提交参数随版本变化，
以 `aistudio submit job -h` 为准，脚本里已经写好模板。

> **安全提醒**：访问令牌等价于你账号的控制权，不要粘贴到聊天窗口、issue 或代码仓库里。
> 需要长期用就放系统环境变量或密码管理器。

## 四、最省事的方式：直接用仓库里的 Notebook

`notebooks/aistudio_train.ipynb` 已经把下面这些格子全部写好：解压 → 环境检查 → 下载语料 →
训练（自动续训）→ 评测 → 导出 ONNX。上传到 AI Studio 后打开它，「运行 → 运行所有单元格」即可。

也可以在终端里一条命令跑完：

```bash
bash scripts/aistudio_bootstrap.sh
```

下面是拆开的手动步骤，Notebook 出问题时按这个排查。

## 五、Notebook 里逐格执行

### 第 1 格：上传并解压代码

用左侧「文件」面板把 `LNMT-30-7A.zip` 传到 `work/`，然后：

```bash
%cd /home/aistudio/work
!unzip -q -o LNMT-30-7A.zip
%cd LNMT-30-7A
!ls
```

### 第 2 格：确认飞桨可用

```bash
import paddle
print(paddle.__version__, paddle.is_compiled_with_cuda())
!pip install -q pyyaml onnx onnxruntime
```

输出应该是 `3.x.x True`。AI Studio 的镜像自带 GPU 版飞桨，**不要**再 `pip install paddlepaddle`，
否则会把 GPU 版覆盖成 CPU 版。

### 第 3 格：准备语料（约 20 分钟，含下载）

```bash
!python scripts/prepare_data.py --out data/real --raw data/raw \
    --vocab-size 8192 --pairs en-zh,en-ru,en-ko,en-vi,en-ja,en-de \
    --corpora TED2020,QED,WikiMatrix --max-pairs 120000 --bpe-sample-lines 600000
```

AI Studio 能直接访问 opus，不用先上传 250 MB 的 npy。跑完 `data/real` 约 250 MB，
放在 `work/` 下会持久化，下次重启不用重跑。

### 第 4 格：切到 GPU

右上角「环境」→ 版本选 **V100 16G**（或 A100），确认重启。重新进入后重新执行第 1、2 格。

### 第 5 格：GPU 版训练参数

CPU 配置的 `batch_tokens: 12288` 在 V100 上会把显卡喂不饱，先改大：

```bash
!sed -i 's/batch_tokens: 12288/batch_tokens: 65536/; s/lr: 1.2e-3/lr: 2.0e-3/; s/max_len: 96/max_len: 128/' configs/real_cpu.yaml
!grep -A9 "^train:" configs/real_cpu.yaml
```

### 第 6 格：开训

```bash
!python -m paddle_nmt.train --config configs/real_cpu.yaml --data data/real \
    --out runs/pd_v1 --epochs 10 --amp --eval-samples 128
```

- `--amp` 开混合精度，V100 上能快 30–50%
- 每 300 步打印验证集 chrF，控制台就能看到曲线
- 中断了重新执行同一格，换成：

```bash
!python -m paddle_nmt.train --config configs/real_cpu.yaml --data data/real \
    --out runs/pd_v1 --epochs 10 --amp --resume runs/pd_v1/last.pdparams
```

### 第 7 格：看结果

```bash
!ls -lh runs/pd_v1/
!tail -5 runs/pd_v1/metrics.jsonl
```

### 第 8 格：导出 ONNX 并下载

```bash
!pip install -q paddle2onnx
!python -m paddle_nmt.export_onnx --ckpt runs/pd_v1/best.pdparams --out export_pd --src-len 32 --tgt-len 32
!ls -lh export_pd/
```

然后在文件面板里下载 `export_pd/mt_static.onnx` 和 `runs/pd_v1/best.pdparams`，
回到本地自己的电脑继续做 TFLite 转换和烧录。

## 四、免费额度下的时间预算

| 阶段 | CPU 环境 | V100 16G |
| --- | --- | --- |
| 装依赖 | 2 分钟 | — |
| 下载 + 分词 143 万句对 | 20 分钟 | 20 分钟 |
| 7 语 1 epoch（1.15 亿 token） | 约 4 小时 | **10–15 分钟** |
| 跑到 chrF 35 左右 | 几十小时，不现实 | **1.5–2 小时（8–10 epoch）** |
| 导出 ONNX | 1 分钟 | 1 分钟 |

按每天 16 小时算，一天之内能把 7 语、甚至 5.7M 的 `tiny` 版都训到收敛。

## 五、几个坑

**1. 会话被强制停止**
免费 Notebook 到时长上限会直接断电，进程全没。所以 `--out` 一定要指到 `work/` 下（持久化），
并且用 `--resume` 续训。代码每 500 步存一次 `last.pdparams`，最多丢 500 步。

**2. 装错飞桨版本**
`pip install paddlepaddle` 会把 GPU 版换成 CPU 版，训练慢 50 倍且不报错。装完必须
`paddle.is_compiled_with_cuda()` 返回 `True`。

**3. 显存不够**
本文的模型只有 1.86M 参数，V100 16G 绰绰有余。如果你把 `d_model` 调到 256 以上，
把 `batch_tokens` 降到 32768。

**4. 数据集太大传不上去**
Notebook 上传单文件一般限制 1–2 GB。我们的源码包只有 4 MB，语料在云端直接下载，
不需要上传大文件。

**5. 免费额度被限流**
有开发者反馈免费额度对非飞桨框架有限制，我们用的是 `paddle_nmt`，正好合规。
