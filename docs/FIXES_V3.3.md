# v3.3 系统性缺陷排查与修复（完整台账）

这一轮不是“测试跑挂了补一下”，而是把五项补充测试暴露出来的现象，
回溯成代码层面的真缺陷，然后一遍改完。本条与 `docs/LESSONS.md` 的 P50–P58、
`docs/CHANGES_V3.md` 第十七节同源；仓库里只同步了本条（代码与测试均已全量同步）。

---

## 0. 一句话结论

缺陷不是“某行算错”，而是**同一件事被实现了四遍，四遍各不相同**。
四项测试里的“矛盾现象”，全部能归到下面 9 条上。

---

## 1. 缺陷清单

### P50 同一份权重四套解码 cap

| 入口 | 旧实现 | 后果 |
|---|---|---|
| `train.evaluate` | `min(256, 96, 2*src+8)`，封顶 96 | best.pt 按 96 选 |
| `src/evaluate.py` | `max(96, 3*src+8)`，可到 256 | 对外报 256 |
| `scripts/eval_final.py` | `min(max_new, max_len)` | 第三套 |
| `src/infer.py` | 256 | 第四套 |

实测同一 ckpt：96 口径 chrF **84.57**，放开 256 掉到 **64.03**。
“训练日志 70 / 最终评测 64”不是退化，是两把尺子。短句被 96 下界放行，
参考 12 token 的句子拿到 8 倍拖尾空间，**截断红利进了指标**。

修：新建 `src/decode.py`，`DecodePolicy` 作为唯一来源，五个入口全部改为 `policy.cap()`。

### P51 `lp_mode` 默认 `final`，长度惩罚默认不生效

`src/search.py` 早已实现 `step` 模式，注释也写了 final 对同长 beam 排序不变；
但三个入口的默认值分别是 `1.0/0.6/0.6` 且都是 `final`。
实测 lp 0.4/0.6/0.8/1.0/1.3 五档输出**逐字相同**——默认带着一个不生效的参数。

修：策略默认 `lp_mode="step"`，且审计用断言锁住这一点。

### P52 审计给出假信心

`tests/audit_v3.py` 的断言是 `"no_repeat_ngram=3" not in 源码`。
而 `evaluate.py` 写的是 `no_repeat_ngram=args.ngram`，字符串不匹配 → 审计通过；
argparse 的 `--ngram default=3` 让评测**一直开着 tri-gram 禁令**。
审计报“未开启护栏”、实际一直在开，比没有审计更危险。

修：改为结构断言（策略默认 ngram=0、`scoring=True` 强制关、源码不得出现第二套 cap），
并新增第 24 条 `e_decode_single_source`。

### P53 `ce_loss` 分母随 `eos_weight` 漂移

旧实现加权时除以 `w.sum() = n_valid + (ew-1)·n_eos`。同一个模型、同一批数据，
改 `eos_weight` 就让 loss 整体移位；`train.evaluate` 里 `ce_loss(...)*n_valid` 想还原 sum，
但分母已不是 n_valid，得到的 `valid_loss` 既不是 token 平均也不是总和。

修：分母恒为 `n_valid`；raw 与 weighted 分开报。
`eos_weight=1` 时与 `F.cross_entropy` 逐位相等（**3.899633**），已有断言。

### P54 label smoothing 把 EOS 也平滑了

0.1 的平滑把 EOS 的 0.1 概率摊到 32768 类上，系统性削弱“该停了”的监督，
与治拖尾正好反向。

修：EOS 位用纯 nll，其余位置保留平滑。

### P55 step 模式探索、final 模式裁决

每步按归一化分数选 topk，循环结束却用 `nll / final_denom` 重排，最后一步把 step 效果抹掉。

修：`search.py` 维护 `score` 张量，step 模式用它做最终 argmax。

### P56 评测内存预算写死

旧代码 `budget = 32 * 96`，不含 beam。cap 从 96 放到 256 后，同理预算放进 8 句 × 256，
2 核 3GB 上被 OOM killer 杀掉（**rc=137**）。估算还漏了 `decode_step` 每层 `torch.cat`
的第二份 KV、`_reorder_beams` 的第三份（同一时刻驻留 3–4 份）。

修：`_mem_limit_bytes()`（cgroup v2/v1/物理内存逐级兜底）+ `_kv_bytes_per_token()`
+ `_fit_bs()`；系数 40 是实测标定：3GB→2 句、32GB→22 句。

### P57 preflight 抓取残留只抽 240 条

1440 条 valid 里插 1 条 `&quot;`，抽 240 条的命中率只有 17%，
`tests/test_preflight.py` 第 5 项因此长期 FAIL 却难复现。

修：≤5000 条全量扫，大数据集仍走固定种子抽样（定位是抓系统性脏）。

### P58 数据指纹只有条数与 vocab

换一份**条数相同**的数据（改过滤阈值、换语料子集）能一路续训，loss 正常下降，
token 分布已经变了。

修：`file_sha256(train.src.npy)` 写入 ckpt，resume 时不一致直接 `SystemExit`。

---

## 2. 口径变更警告

新口径 `d1`：`beam=4, lp=1.0/step, ngram=0, max_new=256, cap=3.0×src+8（floor 32, max 256）`。
cap 实测：src 5→**32**、20→**68**、60→**188**、200/240→**256**。

**新旧分数不可直接比较**。历史数字大多是“96 封顶 + tri-gram 禁令”口径。
ckpt 里现在会存 `decode_policy`；老权重没有，加载时会打印明确提示。

---

## 3. 回归矩阵（全部真跑）

| 测试 | 结果 |
|---|---|
| `tests/test_search_guard.py` | **23/23**（含 eos_weight=1 与原生 CE 逐位相等、固定分母手算、label smoothing 生效、EOS 纯 nll） |
| `tests/test_label_pipeline.py` | **PASS**（zh→en id=0、en→zh id=120、ru→zh 最长 id=1367，各 5 项；beam 首输入 == `<tgt_lang>`(5)；pad 位梯度 0.00e+00；英文往返 50/50、unk 0/1166） |
| `tests/audit_v3.py` | **24/24** |
| `tests/verify_v3.py` | 全过（含 Gate2 逐字 8/8） |
| `tests/test_preflight.py` | **5/5**（改全量扫后第 5 项由 FAIL 转 PASS） |
| `tests/test_clean.py` | **11/11** |
| `tests/test_autoenv.py` | 全过 |

端到端：`python -m src.evaluate --ckpt experiments/eval_suite/ckpt_zh_en.pt --data data/smoke12 --split valid --n 1`
跑完并写出 JSON，`decode_policy.version=d1`；zh→en 在 valid 上
`eos_rate=0.0 / avg_out_len=161.0 / trunc_rate=1.0`，`cap_last_batch=161`。

OOM 排查：`--n 6` 无 batch 参数 **rc=137**；`--n 2 --batch 2` rc=124（超时，非 OOM）；
加内存自适应后 `--n 1` **rc=0**。结论：3GB 容器上 cap 256 时 batch 8 必死、batch 2 稳定。

---

## 4. 上线前必跑

```bash
python -m src.train --config configs/cpu_8core.yaml --data data/v3 --out runs/v3 --dry-run
```

看到两行就对了：

```
[decode] decode[d1] beam=4 lp=1.0/step ngram=0 cap=3.0x+8(floor 32, max 256)
[preflight] 数据体检 ... 方向 12/12
```

然后：

```bash
python tests/audit_v3.py && python tests/test_search_guard.py && python tests/test_label_pipeline.py
```

---

## 5. 仍未解决（需产品决策，不是代码缺陷）

1. **验证集纯死记**：100 条过拟合后 valid 上仍大量乱生成。这是数据量与模型容量问题，
   不是 bug；判据是“全量训练后验证集 chrF 是否达标”，不能靠调代码解决。
2. **拖尾**：已用 `eos_weight=2.0` 进训练目标，但必须在**从零训练的第一步**就带上；
   对已收敛到错误局部解的 ckpt 事后加权，实测指标一位不动（85.4→85.4）。
3. **超长输入**：`src/infer.py` 已在调用侧截断并保留 `<eos>`、打告警；
   模型层保留抛 `ValueError`（静默截断会让“翻译错了”伪装成“模型不行”）。
