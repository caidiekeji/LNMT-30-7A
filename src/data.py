"""Packed parallel-corpus reader.

On-disk layout produced by `scripts/prepare_data.py` (all little-endian .npy):

  {split}.src.npy    uint16, flattened source token ids
  {split}.src_off.npy int64,  N+1 offsets
  {split}.tgt.npy    uint16, flattened target ids  [bos, ... , eos]
  {split}.tgt_off.npy int64,  N+1 offsets
  {split}.langs.npy  uint8,   (N, 2)  [src_lang_id, tgt_lang_id]
  meta.json          {lang2id, vocab_size, counts, tokenizer_dir}

Storing uint16 halves the RAM/disk vs int32 and keeps vocab_size <= 65535.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterator, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Batch:
    src: torch.Tensor
    src_mask: torch.Tensor
    tgt_in: torch.Tensor
    tgt_out: torch.Tensor
    src_lang: torch.Tensor
    tgt_lang: torch.Tensor
    tgt_mask: torch.Tensor = None


class PackedParallel(Dataset):
    def __init__(self, data_dir: str, split: str = "train",
                 max_src_len: int = 160, max_tgt_len: int = 160, eos_id: int = 2):
        def _load(name):
            path = f"{data_dir}/{split}.{name}.npy"
            # Small packs (<400MB) are read into RAM: memmap random access per sample
            # is 10x slower and dominates CPU-side step time.
            mode = None if os.path.getsize(path) < 400e6 else "r"
            return np.load(path, mmap_mode=mode)

        self.src = _load("src")
        self.src_off = _load("src_off")
        self.tgt = _load("tgt")
        self.tgt_off = _load("tgt_off")
        self.langs = _load("langs")
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.eos_id = eos_id
        self.truncated = 0

    def __len__(self) -> int:
        return int(self.langs.shape[0])

    @staticmethod
    def _cut(ids: np.ndarray, limit: int, eos_id: int):
        """截断时**保留末尾 EOS**。直接切掉尾部会让长句的目标端没有结束监督，
        模型学到「长句不必结束」，推理时表现为不收敛、循环生成（LESSONS P9 的训练侧病根）。
        """
        if len(ids) <= limit:
            return ids, False
        out = ids[:limit].copy()
        out[-1] = eos_id
        return out, True

    def __getitem__(self, i: int):
        s = self.src[self.src_off[i]:self.src_off[i + 1]].astype(np.int64)
        t = self.tgt[self.tgt_off[i]:self.tgt_off[i + 1]].astype(np.int64)
        s, cut_s = self._cut(s, self.max_src_len, self.eos_id)
        t, cut_t = self._cut(t, self.max_tgt_len + 1, self.eos_id)
        if cut_s or cut_t:
            self.truncated += 1
        return (torch.from_numpy(s), torch.from_numpy(t),
                int(self.langs[i, 0]), int(self.langs[i, 1]))

    def lengths(self) -> np.ndarray:
        return np.diff(self.src_off).astype(np.int64)


def collate(items: Sequence, pad_id: int = 0, lang_offset: int = None) -> Batch:
    """Build a batch with mBART/NLLB-style language conditioning.

    Source:      [<src_lang>] + src_tokens
    Decoder in:  [<tgt_lang>] + tgt_tokens[:-1]   (the lang token replaces BOS)
    Decoder out: tgt_tokens[1:]

    The language token is a real token id, not an embedding added to the residual
    stream, so the decoder knows the target language directly at step 0.
    """
    if lang_offset is None:
        from .tokenizer import LANG_OFFSET as lang_offset
    bs = len(items)
    for s_, t_, _, _ in items:
        if len(s_) < 1 or len(t_) < 2:                 # t 至少 [bos, eos]
            raise ValueError(f"样本过短：src={len(s_)} tgt={len(t_)}（正常语料不可能出现，"
                             f"说明上游生成的 .npy 与当前分词器不一致）")
    max_s = max(len(x[0]) for x in items) + 1          # +1 for the language token
    max_t = max(len(x[1]) for x in items) - 1          # lang token + (len(t)-1)
    src = torch.full((bs, max_s), pad_id, dtype=torch.long)
    src_mask = torch.zeros((bs, max_s), dtype=torch.bool)
    tgt_in = torch.full((bs, max_t), pad_id, dtype=torch.long)
    tgt_out = torch.full((bs, max_t), pad_id, dtype=torch.long)
    sl = torch.zeros(bs, dtype=torch.long)
    tl = torch.zeros(bs, dtype=torch.long)
    for k, (s, t, sl_id, tl_id) in enumerate(items):
        src[k, 0] = lang_offset + sl_id
        src[k, 1:1 + len(s)] = s
        src_mask[k, :1 + len(s)] = True
        tgt_in[k, 0] = lang_offset + tl_id
        tgt_in[k, 1:len(t) - 1] = t[1:-1]
        tgt_out[k, :len(t) - 1] = t[1:]
        sl[k], tl[k] = sl_id, tl_id
    tgt_mask = tgt_in != pad_id
    return Batch(src, src_mask, tgt_in, tgt_out, sl, tl, tgt_mask)


def _cost(ds) -> np.ndarray:
    """一条样本的 token 成本（源 + 目标 + 两个语言 token）。"""
    return (np.diff(ds.src_off) + np.diff(ds.tgt_off) + 2).astype(np.int64)


def token_steps(ds: PackedParallel, max_tokens: int, shuffle: bool, seed: int = 0,
                scheme: str = "strata", bucket_window: int = 0,
                strata: int = 16) -> Iterator[List[List[int]]]:
    """按 token 预算产出**一个优化步**所需的微批列表：``[[ids], [ids], ...]``。

    为什么要分层微批（这是实测逼出来的设计）：

    | 装桶方式 | 填充率(有效/实际) | 批内长度 std |
    |---|---|---|
    | 纯随机 | 0.464 | 16.2 |
    | 按长度排序（v2 的做法） | 0.983 | 0.4 |
    | 排序后窗口内打乱 w=200 | 0.969 | 0.5 |
    | 排序后窗口内打乱 w=1000 | 0.915 | 1.2 |

    两列是**互斥**的：要么长度混合好但一半算力喂给 pad，要么省算力但每步只在一个
    长度点上采梯度（P0-6）。只要「一个 step 只做一次 collate」，这个矛盾就无解 ——
    因为一个 334 条样本的 batch 里必然含长句，pad 到它就浪费。

    解法是把「步」和「批」解耦：一个 step 由 ``strata`` 个微批组成，**每个微批来自一个
    不同的长度分位段**。微批内部长度几乎相同（padding ≈ 5%），而一个 step 覆盖全部
    分位段（统计上等价于随机）。代价只是每步多做几次 forward/backward（梯度累加）。

    scheme="strata"（默认）用上面的分层微批；"random"/"bucket" 退化成「一个 step 一个整批」，
    ``bucket_window>0`` 时按长度排序后窗口内打乱。
    """
    n = len(ds)
    if n == 0:
        return
    cost = _cost(ds)
    rng = np.random.default_rng(seed)

    if scheme != "strata":
        if scheme == "bucket":
            order = np.argsort(cost + rng.random(n) * 6)
        elif bucket_window and bucket_window > 0:
            order = np.argsort(cost)
            for i in range(0, n, bucket_window):
                chunk = order[i:i + bucket_window]
                rng.shuffle(chunk)
                order[i:i + bucket_window] = chunk
        else:
            order = rng.permutation(n)
        batches, cur, tot = [], [], 0
        for idx in order:
            c = int(cost[idx])
            if cur and tot + c > max_tokens:
                batches.append(cur)
                cur, tot = [], 0
            cur.append(int(idx))
            tot += c
        if cur:
            batches.append(cur)
        if shuffle:
            rng.shuffle(batches)
        for b in batches:
            yield [b]
        return

    # ---- 分层微批 ----
    strata = max(1, min(int(strata), n))
    micro_tokens = max(1, int(max_tokens) // strata)         # 一个微批的 token 预算
    order = np.argsort(cost)
    segs = []
    for k in range(strata):
        seg = order[k * n // strata:(k + 1) * n // strata].copy()
        rng.shuffle(seg)
        segs.append(seg)
    ptr = [0] * strata
    # 流式产出，**不把全部 round 物化成 list**。
    # 旧写法先切完所有 round 再整体 shuffle：100 万样本峰值 74.8 MB（实测），线性外推
    # 到 1,600 万样本约 1.2 GB —— 在 3 GB 机器上会和模型、数据集本身一起把内存打满，
    # 表现为训练跑到一半被 OOM killer 杀掉（rc=137），而且发生在第 1 个 epoch，看不出原因。
    # 改成固定 64 步的缓冲：内存 O(1)，统计性质与整体 shuffle 无实质差别
    # （strata 内部已经 shuffle 过一次，这里只需要打乱相邻 round 的顺序）。
    BUF = 64
    buf = []
    while True:
        step_micros = []
        progressed = False
        for k in range(strata):
            seg = segs[k]
            micro, tot = [], 0
            while ptr[k] < len(seg):
                c = int(cost[seg[ptr[k]]])
                # 至少放一条：否则「单条成本 > 微批预算」的长句会让这一档永远不动，
                # 高长度分位段被饿死，step 内的长度混合立刻塌回去（实测 std 从 30+ 掉到 2.7）。
                if micro and tot + c > micro_tokens:
                    break
                micro.append(int(seg[ptr[k]]))
                tot += c
                ptr[k] += 1
                if tot >= micro_tokens:
                    break
            if micro:
                step_micros.append(micro)
                progressed = True
        if not progressed:
            break
        if shuffle:
            buf.append(step_micros)
            if len(buf) >= BUF:
                rng.shuffle(buf)
                for b in buf:
                    yield b
                buf.clear()
        else:
            yield step_micros
    if buf:
        rng.shuffle(buf)
        for b in buf:
            yield b


def load_meta(data_dir: str) -> dict:
    with open(f"{data_dir}/meta.json", encoding="utf-8") as f:
        return json.load(f)
