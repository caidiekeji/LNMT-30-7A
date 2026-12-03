# 数据绝不丢失：三道防线

平台规则：**魔搭免费实例单次最长运行 8 小时**，到点直接 SIGKILL——不会给程序任何
保存机会。所以"不丢数据"不是靠运气，靠下面这套设计。

---

## 一句话结论

| 东西 | 丢了会不会心慌 | 现在存在哪 | 挂了怎么恢复 |
|---|---|---|---|
| 代码 | 不会 | GitHub `caidiekeji/LNMT-30-7A` | `git clone` |
| 语料 4.6 GB | 不太会 | `/mnt/workspace/nmt_v3/data/raw/` | `python scripts/fetch_corpus.py` 重下 |
| 训练集 `data/v3` | 不太会 | `/mnt/workspace/nmt_v3/data/v3/` | `prep.py` 重跑（确定性） |
| **checkpoint** | **会，且不可重建** | `runs/v3/last.pt` + `snap_*.pt` | 见下面第 2 条 |

真正不可再生的只有 checkpoint。其余都能用脚本重建——这就是为什么脚本和文档也在仓库里。

---

## 防线一：原子写，杜绝"写到一半就废"

`torch.save(path)` 会先截断目标文件再写。8 小时到点被 SIGKILL 时如果正在写
200 MB 的 `last.pt`，结果是：文件变成半个、读不出来、**上一份好的已经被覆盖没了**。

已改成 `torch.save(tmp)` + `os.replace(tmp, path)`。`os.replace` 在同一文件系统内是
原子操作：要么是完整的旧文件，要么是完整的新文件，**不存在中间态**。

实测：模拟写入中断后，旧 ckpt 仍能正常 `torch.load`（见 `docs/LESSONS.md` P44）。

---

## 防线二：双份落盘 + 时间戳快照

每一轮 session 会产出：

```
runs/v3/
├── last.pt              # 每 150 步覆盖一次（约 12 分钟），续训入口
├── best.pt              # 宏平均 chrF 最好的那一版（严格口径）
├── snap_1203-1430.pt    # 退出时的快照，带时间戳，只增不改
├── snap_1203-2230.pt
└── metrics.jsonl        # 全程指标（追加写，不会被覆盖）
```

- `save_every: 150` → 最坏情况丢 **12 分钟**的训练量
- 同一判断还有一道**时间门**：两次落盘至少隔 5 分钟。CPU 上 150 步约 20 分钟，
  这道门不起作用；GPU 上 150 步可能只要 30 秒，只按步数会把 200 MB 往磁盘上狂刷
- `--max-hours 7.5` → 主动在 7.5 小时存盘退出，比平台硬停早 30 分钟
- `snap_*` 保留最近 3 个（`--snap-keep`），每个约 200 MB

**为什么 snapshot 不能只留 last.pt**：万一某一轮误用了旧 ckpt、或者参数传错导致
覆盖，`last.pt` 就没救了；带时间戳的快照给了一个真实可回退的点。

---

## 防线三：异地备份（强烈建议，每 2–3 轮做一次）

磁盘坏了 / 实例被删除，前两道防线都救不了。`/mnt/workspace` 只在实例存在期间有效。

**最省事的做法**：把 `best.pt` 传到魔搭自己的数据集仓库（免费，不占实例盘）。
`best.pt` 只有约 71 MB（不含优化器状态），单文件不超限。

```bash
# 在魔搭 Notebook 的终端里，需要先 pip install modelscope 并 login
python - <<'PY'
from modelscope.hub.api import HubApi
api = HubApi()
api.login()                      # 交互式输入魔搭 token
api.upload_folder(
    repo_id="你的用户名/lnmt-checkpoints",
    folder_path="runs/v3",
    commit_message="session 备份",
    allow_patterns=["best.pt", "snap_*.pt", "metrics.jsonl"],
)
PY
```

如果嫌麻烦，最低成本的兜底是**每轮结束把 `best.pt` 下载到自己电脑**：

```bash
# 在你自己的电脑上执行（不是在魔搭里）
scp -r <魔搭实例地址>:/mnt/workspace/nmt_v3/runs/v3/best.pt ./
```

---

## 8 小时一轮的节奏表

实测（2 核 8.21 s/step，按 8 核折算约 4.5 s/step，`batch_tokens=16384`）：

| 每方向句对 | 总句对 | 每 epoch 步数 | 每 epoch 耗时 | 4 epoch 总时长 | **需要几轮** |
|---|---|---|---|---|---|
| 5 万 | 60 万 | ~2200 | 2.7 h | 11 h | **2 轮**（先验通，推荐第一步） |
| 15 万 | 180 万 | ~6600 | 8.2 h | 33 h | **5 轮** |
| 25 万 | 300 万 | ~11000 | 13.6 h | 54 h | **8 轮** |

建议路径：**先 5 万句对跑 2 轮**，确认整条链路（打包→体检→训练→评测→续训）都通、
指标在涨，再决定要不要上 15 万。

---

## 每轮的标准动作

开跑前（30 秒）：

```bash
cd /mnt/workspace/nmt_v3 && \
df -BG --output=avail . | tail -1 && \
ls -lh runs/v3/*.pt 2>/dev/null | tail -3
```

跑一轮：

```bash
cd /mnt/workspace/nmt_v3 && bash scripts/session.sh 7.5
```

脚本会自动判断续训还是从头训，日志写到 `logs/session_MMDD-HHMM.log`。

看到这一行就是正常收工：

```
[max-hours] 已跑 7.50h，主动保存 snap_1203-2230.pt 并退出 (step=xxxxx)
```

下一轮原样再跑 `bash scripts/session.sh 7.5` 就行，它自己会 `--resume`。

---

## 绝对不能做的四件事

1. **别把工作目录放到 `/root`、`/tmp`、`~`** —— 只有 `/mnt/workspace` 在实例停止后保留
2. **别手动 `rm runs/v3/last.pt`** —— 那是续训的唯一入口；要重来就换 `--out runs/v3b`
3. **别删实例** —— 停止 ≠ 删除。停止后数据还在，删除就全没了（GitHub 上只有代码）
4. **别在训练进行中跑 `prep.py` 重新打包** —— 它写 `data/v3`，训练正在读同一批 `.npy`，
   重写会让进程读到撕裂的数据（`train/valid` 长度对不上，直接报错退出，但白跑一轮）

---

## 万一真的出事了

| 症状 | 处理 |
|---|---|
| `last.pt` 读不出来 | 用最近的 `snap_*.pt`：`--resume runs/v3/snap_1203-1430.pt` |
| `[resume] 拒绝续训，数据或词表已变化` | 数据被重新打包过。换 `--out runs/v3b` 从头训，或恢复旧的 `data/v3` |
| `No space left on device` | 删旧 snapshot：`ls runs/v3/snap_*.pt` 后保留最近 1 个 |
| 训练进程莫名消失 | 看 `logs/session_*.log` 末尾；被 SIGKILL 通常是内存，降 `batch_tokens` 到 8192 |
| 实例被回收了 | 重新 clone 代码 → 重下语料 → 重打包（约 40 分钟）→ `--resume` 若 ckpt 还在则接续 |
