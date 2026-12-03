"""训练主循环：12 方向中文枢轴多语 NMT（v3）。

三种模式（roadmap 用到的全部就是从零、续训、热启动）：



  # 1. from scratch / continued pre-training
  python -m src.train --config configs/cpu_8core.yaml --data data/v3 --out runs/v3

  # 2. resume after an interruption (fully resumable: model + optim + step + data cursor)
  python -m src.train --config configs/cpu_8core.yaml --data data/v3 --out runs/v3 \
      --resume runs/tiny_v1/last.pt

  # 3. continuous training round: new data, keep weights, lower LR
  python -m src.train --config configs/cpu_8core.yaml --data data/v4 --out runs/v4 \
      --init-from runs/tiny_v1/best.pt --lr 3e-4 --epochs 2
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import os
import time

import os
import torch

_n = int(os.environ.get('NM_THREADS', '0') or 0)
if _n:
    torch.set_num_threads(_n)
import numpy as np
import torch.nn.functional as F
import yaml

from . import autoenv
from .data import PackedParallel, collate, token_steps
from .metrics import corpus_chrf
from .model import ModelConfig, build_model
from .search import beam_search
from .tokenizer import BPETokenizer, LANG_OFFSET


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True, help="processed data dir")
    p.add_argument("--out", required=True, help="run dir")
    p.add_argument("--resume", default=None)
    p.add_argument("--init-from", default=None, help="weights-only init (fine-tune)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", default="auto",
                   help="auto（默认）：有卡用卡、无卡吃满 CPU 核，参数自动配平；"
                        "也可强制 cpu / cuda")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dry-run", action="store_true",
                   help="只做数据体检，不训练（几秒出结论，开训前必跑）")
    p.add_argument("--skip-preflight", action="store_true",
                   help="跳过体检（不建议；只在你明确知道数据是刚生成的时候用）")
    p.add_argument("--min-per-dir", type=int, default=200, help="每个方向最少样本数")
    p.add_argument("--max-hours", type=float, default=None,
                   help="墙钟上限（小时）。到点主动存盘退出，不等平台 SIGKILL。"
                        "魔搭免费实例单次最长 8 小时，**必须**传 7.5 留出存盘时间")
    p.add_argument("--snap-keep", type=int, default=3,
                   help="保留几个带时间戳的 snapshot（每个约 200MB，默认 3 个）")
    p.add_argument("--eval-samples", type=int, default=600,
                   help="训练中途评测总句数；12 方向时会平分，600 → 每方向 50 句。"
                        "v3 初版默认 128（每方向 10 句），macro 的 95%% CI 半宽约 4.5 分，"
                        "best.pt 的选择基本等于随机")
    return p.parse_args()


def load_cfg(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def lr_at(step: int, warmup: int, base_lr: float) -> float:
    """Linear warmup then inverse-sqrt decay; LR == base_lr exactly at step == warmup."""
    step = max(step, 1)
    return base_lr * min(step / warmup, (warmup / step) ** 0.5)


@torch.no_grad()
def evaluate(model, ds, tok, n_samples: int, device, max_new: int = 256, lang2id=None,
             beam: int = 4, label_smoothing: float = 0.0):
    """分方向评估：每个方向单独算 chrF，再取宏平均。

    只看总平均会被大方向掩盖——ja 掉 10 分、en 涨 3 分，总分会显示"还行"。
    best.pt 按宏平均挑，宁可整体稳，不要某一方向崩。

    beam 必须与验收口径一致（run_v3.sh 用 --beam 4）：v3 初版训练期用 greedy、
    验收用 beam=4，两个配置下的最优 checkpoint 不一定是同一个。
    """
    model.eval()
    inv = {v: k for k, v in (lang2id or {}).items()}
    by_dir = {}
    for i in range(len(ds)):
        key = (int(ds.langs[i][0]), int(ds.langs[i][1]))
        by_dir.setdefault(key, []).append(i)
    per = max(3, n_samples // max(1, len(by_dir)))
    # 固定种子的随机抽样：旧写法取 by_dir[key][:per]，拿到的是文件顺序最前面的几条，
    # 会长期用同一小批句子挑 best.pt，等于在 n 条固定样本上过拟合选择。
    rng = np.random.default_rng(1234)

    all_h, all_r, total_loss, total_tok = [], [], 0.0, 0
    table, strict_scores = [], []
    for key in sorted(by_dir):
        pool = by_dir[key]
        take = pool if len(pool) <= per else rng.choice(pool, per, replace=False).tolist()
        items = [ds[int(i)] for i in take]
        if not items:
            continue
        h, r = [], []
        # 有卡时评测批也可以放大：16 句 × beam=4 在 GPU 上只用了零头的显存。
        _bs = 32 if str(device).startswith("cuda") else 16
        for i in range(0, len(items), _bs):
            b = collate(items[i:i + _bs])
            b = {k: v.to(device) for k, v in vars(b).items()}
            logits = model(b["src"], b["src_mask"], b["tgt_in"], b["tgt_mask"])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), b["tgt_out"].reshape(-1),
                                   ignore_index=model.cfg.pad_id, reduction="sum",
                                   label_smoothing=label_smoothing)
            total_loss += float(loss)
            total_tok += int((b["tgt_out"] != model.cfg.pad_id).sum())
            # 生成长度按**源句长度**封顶，与 src/evaluate.py 用同一套规则。
            # 不封顶的后果：未收敛模型不会吐 <eos>，一律跑满 max_len=256 步 ——
            # 12 方向 × 50 句 × beam=4 × 256 步，单次 eval 慢 5-10 倍，
            # 而且输出是"256 个逗号"这种垃圾（实测冒烟），chrF 恒为 0 看不出任何信息。
            # 96 个子词足够覆盖最长句的译文；2*src_max+8 给短句额外收紧。
            src_max = int(b["src_mask"].sum(1).max())
            cap = min(max_new, 96, 2 * src_max + 8)
            # 评分不看护栏：no_repeat_ngram / repetition_guard 都保持默认关闭，
            # 否则"分数"衡量的是护栏改写后的输出，不是模型本身。
            out = beam_search(model, b["src"], b["src_mask"], b["tgt_lang"] + LANG_OFFSET,
                              beam=beam, max_new_tokens=cap)
            for row, tgt in zip(out.tolist(), b["tgt_out"].tolist()):
                h.append(tok.decode(row))
                r.append(tok.decode(tgt))
        name = f"{inv.get(key[0], key[0])}->{inv.get(key[1], key[1])}"
        sc = corpus_chrf(h, r)                                  # 对外口径（对齐 sacrebleu）
        # 严格口径保留空白，词边界全错会直接掉分；宽松口径对此完全不敏感。
        # best.pt 必须按严格口径挑，否则"词都粘在一起但字对"的 checkpoint 会赢。
        sc_strict = corpus_chrf(h, r, strip_ws=False)
        table.append((name, len(h), sc))
        strict_scores.append(sc_strict)
        all_h.extend(h)
        all_r.extend(r)
    model.train()
    micro = corpus_chrf(all_h, all_r)
    macro = sum(x[2] for x in table) / max(1, len(table))
    strict_macro = sum(strict_scores) / max(1, len(strict_scores))
    return (total_loss / max(total_tok, 1), micro, macro, table,
            list(zip(all_h[:3], all_r[:3])), strict_macro)


def main():
    args = parse_args()
    cfg_raw = load_cfg(args.config)
    mcfg = ModelConfig.from_dict(cfg_raw.get("model", {}))
    tcfg = cfg_raw.get("train", {})

    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # ---- 硬件自适应：一次算完，打印一行，落盘 policy.json ----
    # 有卡：按显存放大 batch 并同步缩放 lr、开 bf16/fp16、给数据侧留核；
    # 无卡：吃满所有核，batch 保持配置值（实测最优）。详见 src/autoenv.py。
    pol = autoenv.plan(int(tcfg.get("batch_tokens", 16384)),
                       int(tcfg.get("strata", 8)),
                       batch_auto=bool(tcfg.get("auto_batch", True)),
                       force_device=None if args.device == "auto" else args.device)
    print(pol.line(), flush=True)
    with open(os.path.join(args.out, "policy.json"), "w", encoding="utf-8") as f:
        json.dump(pol.to_dict(), f, ensure_ascii=False, indent=2)
    device = torch.device(pol.device)

    # ---- 启动即检查（这几条以前写在文档里靠人记）----
    from .guard import DataLock, check_disk, check_persistent
    check_persistent(os.getcwd(), "项目目录")
    check_persistent(args.out, "输出目录")
    check_disk(args.out, need_gb=8.0)
    # 持锁到进程结束：prep.py 会检查这把锁，避免训练中重写 .npy
    data_lock = DataLock(args.data).acquire()
    import atexit
    atexit.register(data_lock.release)

    import json as _json
    _meta = _json.load(open(f"{args.data}/meta.json", encoding="utf-8"))
    lang2id = _meta.get("lang2id", {})
    tok_dir = cfg_raw.get("tokenizer_dir", f"{args.data}/tokenizer")
    tok = BPETokenizer.load(tok_dir)
    mcfg.vocab_size = tok.vocab_size
    model = build_model(mcfg, device)

    train_ds = PackedParallel(args.data, "train", mcfg.max_len, mcfg.max_len)
    valid_ds = PackedParallel(args.data, "valid", mcfg.max_len, mcfg.max_len)
    print(f"[data] train={len(train_ds)} valid={len(valid_ds)} vocab={tok.vocab_size}")
    # 开训前体检：切分版本、词表 sha256、方向齐全、**实测压缩率**、长度分布、验证集泄漏。
    # 少这一道，"用旧分词器生成的数据"会一路跑完几十小时，loss 还很好看。
    if not args.skip_preflight:
        from .preflight import check_data
        check_data(args.data, min_per_dir=args.min_per_dir, ds=train_ds, dv=valid_ds)
    else:
        print("[preflight] 已跳过（--skip-preflight）")
    if args.dry_run:
        print("[dry-run] 体检通过，未开始训练")
        return

    # 续训必须沿用 checkpoint 的训练参数：换了机器而改变 batch/lr，step 计数、
    # lr schedule、数据游标全部错位，等于把前一轮白扔。sidecar json 是毫秒级读取，
    # 不必为了拿两个标量先 load 200MB 的权重。
    if args.resume:
        side = (args.resume[:-3] if args.resume.endswith(".pt") else args.resume) + ".json"
        if os.path.exists(side):
            try:
                _m = json.load(open(side, encoding="utf-8"))
            except Exception:
                _m = {}
            if _m.get("batch_tokens") and int(_m["batch_tokens"]) != pol.batch_tokens:
                print(f"[auto] 续训沿用 checkpoint 的 batch_tokens={_m['batch_tokens']}"
                      f"（本次自动值 {pol.batch_tokens} 不生效，避免改变优化轨迹）", flush=True)
                pol.batch_tokens = int(_m["batch_tokens"])
                pol.lr_scale = float(_m.get("lr_scale", 1.0))

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98),
                            eps=1e-9, weight_decay=0.01)
    # 显式 --lr 视为人工覆盖，不再乘自适应系数；否则配置 lr × 硬件自适应系数。
    base_lr = args.lr if args.lr else tcfg.get("lr", 1e-3) * pol.lr_scale
    # warmup 按**总步数**算，不写死。v3 初版写死 4000，而 batch 提到 32768 后
    # 总步数只有约 4690，等于 85% 的训练都在升温、结束时 LR 仍是峰值的 92%，
    # 整个训练从未进入 decay 段。
    _cost = (np.diff(train_ds.src_off) + np.diff(train_ds.tgt_off) + 2)
    _bpe = max(1, int(round(float(_cost.sum()) / max(pol.batch_tokens, 1))))
    total_steps = _bpe * (args.epochs or tcfg.get("epochs", 10))
    # --max-steps 会提前停：此时 warmup 若按名义总步数算，整段训练都在升温。
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = int(tcfg.get("warmup_steps") or max(1, tcfg.get("warmup_ratio", 0.05) * total_steps))
    _ep = args.epochs or tcfg.get("epochs", 10)
    _cut = f"（被 --max-steps 截到 {total_steps}）" if args.max_steps and args.max_steps < _bpe * _ep else ""
    print(f"[plan] 约 {_bpe} 步/epoch × {_ep} epoch = {_bpe * _ep} 步{_cut}；"
          f"warmup={warmup}（{warmup/max(total_steps,1)*100:.1f}%）", flush=True)
    # 梯度累加已由「分层微批」取代：一个 step = strata 个微批，每批来自不同长度分位段。
    # 这样 padding 从约 54% 降到约 5%，而每步仍覆盖全部长度（详见 data.token_steps 的说明）。
    accum = tcfg.get("grad_accum", 1)
    strata = pol.strata
    if accum and accum > 1:
        print(f"[warn] grad_accum={accum} 已被 strata={strata} 取代，忽略 grad_accum", flush=True)
    max_tokens = pol.batch_tokens
    epochs = args.epochs or tcfg.get("epochs", 10)
    eval_every = tcfg.get("eval_every", 1000)
    save_every = tcfg.get("save_every", 1000)
    max_steps = args.max_steps or tcfg.get("max_steps", 10 ** 9)
    clip = tcfg.get("clip_grad", 1.0)
    ls = tcfg.get("label_smoothing", 0.1)

    start_step, best_chrf = 0, -1.0
    start_epoch, start_batch = 0, 0
    if args.init_from:
        sd = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(sd["model"] if "model" in sd else sd)
        print(f"[init] weights from {args.init_from}")
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        start_step = ck["step"]
        best_chrf = ck.get("best_chrf", -1.0)
        # 只按 start_step 计数跳批会在「每 epoch 批次数变化」时错位，
        # 所以 checkpoint 里直接存 (epoch, batch_idx)，恢复时按位置接续。
        start_epoch = int(ck.get("epoch", 0))
        start_batch = int(ck.get("batch_idx", 0))
        print(f"[resume] step={start_step} epoch={start_epoch} batch_idx={start_batch}")
        # 数据/词表换了就必须拒绝续训：旧 checkpoint 的 token id 指向另一套词表，
        # 续下去等于在错误的空间里继续优化，loss 会"正常"下降但译文全是乱的。
        fp = ck.get("data_fingerprint") or {}
        bad = []
        if fp.get("train") not in (None, len(train_ds)):
            bad.append(f"train {fp.get('train')} -> {len(train_ds)}")
        if fp.get("vocab") not in (None, tok.vocab_size):
            bad.append(f"vocab {fp.get('vocab')} -> {tok.vocab_size}")
        if bad:
            raise SystemExit("[resume] 拒绝续训，数据或词表已变化：" + "，".join(bad) +
                             "\n         请换 --out 目录从头训，或删掉旧 last.pt")
        if start_epoch >= epochs:
            raise SystemExit(
                f"[resume] checkpoint 已到 epoch {start_epoch}，而本次 epochs={epochs}："
                f"一个 batch 都不会训。请用 --epochs 提高总轮数，或从头训。")

    metrics_path = os.path.join(args.out, "metrics.jsonl")
    log_f = open(metrics_path, "a", encoding="utf-8")
    step = start_step
    cursor = {"epoch": start_epoch, "batch": start_batch}
    t0 = time.time()
    run_t0 = time.time()          # 本 session 的起点（用于 --max-hours 墙钟保护）

    def _snapshot():
        """存一份带时间戳的 checkpoint，并只保留最近 snap_keep 个。

        为什么要额外存：last.pt 是被反复覆盖的同一个文件。一旦某次保存写坏、
        或者续训时误用了旧 ckpt 覆盖回去，就没有任何回退点。带时间戳的 snapshot
        是"绝不丢数据"的最后一道——最坏情况回到十几分钟前，而不是从头再来。
        """
        import glob as _glob
        tag = f"snap_{time.strftime('%m%d-%H%M')}"
        save(tag, best_chrf)
        snaps = sorted(_glob.glob(os.path.join(args.out, "snap_*.pt")))
        for old_p in snaps[:-max(1, args.snap_keep)]:
            try:
                os.remove(old_p)
            except OSError:
                pass
        return tag
    # fp16 需要 GradScaler 防下溢；bf16 的动态范围和 fp32 相同，不需要。
    scaler = None
    if pol.amp == "fp16":
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):     # torch < 2.3
            scaler = torch.cuda.amp.GradScaler()

    # 数据侧预取：GPU 训练的真实瓶颈是"卡在等 CPU 拼 batch"，不是算力。
    # 主线程做第 j 个前向时，第 j+1..n 个 micro 的 collate 已经在别的线程里跑完了。
    from concurrent.futures import ThreadPoolExecutor
    _pool = ThreadPoolExecutor(max_workers=pol.prefetch) if pol.prefetch > 1 else None
    if _pool:
        atexit.register(_pool.shutdown, wait=False)

    def _load_micro(ids):
        return collate([train_ds[i] for i in ids])

    _last_save = [0.0]      # 最近一次落盘的墙钟时间，用于"至少隔 5 分钟再存"的限流
    toks_since_log = 0
    model.train()

    def save(tag: str, chrf: float):
        """**原子写**。这条不是洁癖，是"绝不丢数据"的核心。

        直接 ``torch.save(path)`` 会先截断目标文件再写：如果平台在写 200MB ckpt 的
        中途 SIGKILL（8 小时到点就是这样，不给任何信号），``last.pt`` 会变成半个文件、
        既读不出来、又已经把上一份好的覆盖没了 —— 一次断电丢掉整轮训练。
        改成写 ``.tmp`` 再 ``os.replace``：replace 在同一文件系统内是原子的，
        要么是完整的旧文件，要么是完整的新文件，不存在中间态。
        """
        path = os.path.join(args.out, f"{tag}.pt")
        tmp = path + ".tmp"
        torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "step": step,
                    "epoch": cursor["epoch"], "batch_idx": cursor["batch"],
                    "total_steps": total_steps,
                    "best_chrf": chrf, "config": mcfg.to_dict(), "tokenizer_dir": tok_dir,
                    "data_fingerprint": {"train": len(train_ds), "valid": len(valid_ds),
                                         "vocab": tok.vocab_size, "seed": args.seed}},
                   tmp)
        os.replace(tmp, path)
        # sidecar：只存几个标量。续训用它确认"batch/lr 不能因为换机器而变"，
        # 毫秒级读取，不必为了两个数先 load 200MB 权重。
        with open(path[:-3] + ".json", "w", encoding="utf-8") as f:
            json.dump({"step": step, "batch_tokens": pol.batch_tokens,
                       "lr_scale": pol.lr_scale, "amp": pol.amp,
                       "device": str(device), "best_chrf": chrf,
                       "total_steps": total_steps}, f)
        _last_save[0] = time.time()

    # 实例到点停止会发 SIGTERM。收到就先落盘再退，把「丢最后 12 分钟」压到接近 0。
    _stop = {"flag": False}

    def _on_term(signum, frame):
        _stop["flag"] = True
        print("[sigterm] 收到停止信号，保存 checkpoint 后退出", flush=True)

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    for epoch in range(start_epoch, epochs):
        for batch_idx, micros in enumerate(
                token_steps(train_ds, max_tokens, shuffle=True, seed=args.seed + epoch,
                            strata=strata)):
            if step >= max_steps:
                break
            if epoch == start_epoch and batch_idx < start_batch:
                continue
            cursor["epoch"], cursor["batch"] = epoch, batch_idx
            lr = lr_at(step + 1, warmup, base_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            n_micro = max(1, len(micros))
            loss_val = 0.0
            futs = [_pool.submit(_load_micro, ids) for ids in micros] if _pool else None
            for j in range(len(micros)):
                cpu_b = futs[j].result() if _pool else _load_micro(micros[j])
                b = {k: v.to(device, non_blocking=True) for k, v in vars(cpu_b).items()}
                with autoenv.amp_ctx(pol):
                    logits = model(b["src"], b["src_mask"], b["tgt_in"], b["tgt_mask"])
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                           b["tgt_out"].reshape(-1),
                                           ignore_index=mcfg.pad_id, label_smoothing=ls)
                if scaler is not None:
                    scaler.scale(loss / n_micro).backward()
                else:
                    (loss / n_micro).backward()
                loss_val += float(loss.detach()) / n_micro
                toks_since_log += int((b["tgt_out"] != mcfg.pad_id).sum() + b["src_mask"].sum())
            if scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
            loss = torch.tensor(loss_val)
            step += 1

            if step % 50 == 0:
                rec = {"step": step, "loss": round(float(loss.detach()), 4),
                       "ppl": round(math.exp(min(float(loss.detach()), 20)), 2),
                       "tok/s": round(toks_since_log / max(time.time() - t0, 1e-9))}
                print(rec, flush=True)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                t0 = time.time()
                toks_since_log = 0

            if _stop["flag"]:
                save("last", best_chrf)
                _snapshot()
                log_f.flush()
                print(f"[sigterm] 已保存 last.pt + snapshot (step={step})，安全退出", flush=True)
                return

            # 墙钟保护：平台到点直接 SIGKILL，不会给我们存盘的机会。
            # 必须在它之前主动退出，且留足余量（保存 200MB ckpt 约 2-5 秒，
            # 但磁盘繁忙时可能更久）。
            if args.max_hours and (time.time() - run_t0) > args.max_hours * 3600:
                save("last", best_chrf)
                tag = _snapshot()
                log_f.flush()
                el = (time.time() - run_t0) / 3600
                print(f"[max-hours] 已跑 {el:.2f}h，主动保存 {tag}.pt 并退出 "
                      f"(step={step})。下一轮用 --resume runs/*/last.pt 接续", flush=True)
                return

            if step % eval_every == 0:
                vl, chrf, macro, dtab, samples, strict_macro = evaluate(
                    model, valid_ds, tok, args.eval_samples, device, lang2id=lang2id,
                    label_smoothing=ls)
                rec = {"step": step, "valid_loss": round(vl, 4),
                       "valid_chrf": round(chrf, 2), "valid_macro": round(macro, 2),
                       "valid_macro_strict": round(strict_macro, 2)}
                print("[eval]", rec, flush=True)
                print("[eval]", " | ".join(f"{n}({c}):{s:.1f}" for n, c, s in dtab), flush=True)
                log_f.write(json.dumps({**rec, "per_dir": {n: round(s, 2) for n, _, s in dtab}},
                                       ensure_ascii=False) + "\n")
                log_f.flush()
                # best 按**严格口径**的宏平均挑：宽松口径看不见词边界错误，
                # 用它选 checkpoint 会偏爱"字对但词全粘一起"的模型。
                if strict_macro > best_chrf:
                    best_chrf = strict_macro
                    save("best", strict_macro)
                # 存 best_chrf（历史宏平均最佳），不是当前 micro：last.pt 是续训的入口，
                # 它的 best_chrf 被写成当前值后，续训会以为"历史最佳=现在"，best.pt 从此不再更新。
                save("last", best_chrf)
                for h, r in samples:
                    print(f"   hyp: {h}\n   ref: {r}")

            # 步数 + 时间双闸：CPU 上 150 步约 20 分钟，时间门不起作用（行为不变）；
            # GPU 上 150 步可能只要 30 秒，只按步数存会把 200MB 往磁盘上狂刷。
            if step % save_every == 0 and (time.time() - _last_save[0]) >= 300:
                save("last", best_chrf)

        if step >= max_steps:
            break

    save("last", best_chrf)
    _snapshot()
    log_f.close()
    print(f"[done] step={step} best_chrf={best_chrf:.2f} -> {args.out}")


if __name__ == "__main__":
    main()
