"""解码：beam search（评分用）与贪心（训练中途体检用）。

两者共用同一套「结束即冻结」语义：一旦某条假设输出 `<eos>`，它的累计分数与长度
**停止变化**，并且**不再参与下一轮 top-k 竞争**。v3 的第一版把分数冻结了但没把它
从候选池里踢掉，于是已结束的假设靠「不再变差」在后续每一轮里复制自己、把所有活跃
假设挤出去 —— 表现为模型"想早停"就输出空串/极短译文。

三处与 v2 / 初版 v3 的差异：
* ``beam == 1`` 不再走单独的 ``greedy_decode``，而是走同一段 beam 代码。
  这样 ``--beam 1`` 与 ``--beam 4`` 的差值只反映束宽，不会混入"结束后补位规则"的差异。
* ``no_repeat_ngram`` 从第 1 个 token 之后开始统计，**不把 ``<tgt_lang>`` 算进文本 n-gram**。
* 若某条假设的候选被 n-gram 禁令全部覆盖，则不加禁令，避免整行变成 -1e9。
* ``no_repeat_ngram`` 与 ``repetition_guard`` **默认都关闭**。它们是给「未收敛模型」
  防跑飞的护栏，不是翻译质量的一部分：tri-gram 禁令会删掉正常译文里的重复虚词，
  重复守卫会把合法的「非常感谢非常感谢」截断。评分与验收必须走默认（关闭），
  只有 debug 未收敛 checkpoint 时才显式打开。

长度惩罚的两种口径（重要）：
* ``lp_mode="final"``：只在循环结束后除一次长度。同一句的 beam 通常在同一位置
  一起吐 ``<eos>``，长度相同 → 归一化因子是常数 → 排序不变。实测
  lp 0.4/0.6/0.8/1.0/1.3 五档输出逐字相同，等于参数没生效。
* ``lp_mode="step"``：每步 topk 前就用当步长度归一化，短假设才可能胜出。
  这是默认口径（``src/decode.py`` 的 ``DecodePolicy``），final 只为复现历史数字保留。
"""

from __future__ import annotations

from typing import List

import torch

NEG = -1e9
UNK_ID = 3          # 与 tokenizer.PAD/BOS/EOS/UNK = 0/1/2/3 对应


def _reserved_out_ids(model) -> list:
    """解码时禁止生成的 token：``<pad> <unk> <bos>`` 与**全部语言 token**。

    语言 token（``<en> <zh> ...``）之前漏在候选里。它们解码成空字节串，所以模型一旦
    在句中吐出 ``<zh>``，输出里就凭空少一段、且**不报错**——属于"能跑但结果少字"的
    静默错误，光看译文查不出来。目标端语言在训练时从未出现在 label 里（只在位置 0
    作为起始 token），推理时出现在中间必然是错的，直接禁掉。
    """
    ids = {UNK_ID}
    cfg = getattr(model, "cfg", None)
    for name in ("pad_id", "bos_id"):
        v = getattr(cfg, name, None) if cfg is not None else None
        if isinstance(v, int) and v >= 0:
            ids.add(v)
    try:
        from .tokenizer import LANG_OFFSET, LANGS
        ids.update(range(LANG_OFFSET, LANG_OFFSET + len(LANGS)))
    except Exception:                                    # 独立 import 的测试桩
        pass
    return sorted(ids)


def _eos_of(model, default: int = 2) -> int:
    cfg = getattr(model, "cfg", None)
    v = getattr(cfg, "eos_id", None) if cfg is not None else None
    return int(v) if isinstance(v, int) and v >= 0 else default


def _clamp_max_new(model, max_new_tokens: int) -> int:
    """把生成长度夹到位置编码容量内。

    第 0 步喂的是 ``<tgt_lang>``，占位置 0；走满 ``max_new_tokens`` 步后最大位置索引是
    ``max_new_tokens - 1``，而 ``pos_emb`` 只有 ``max_len + 2`` 个槽。默认配置
    （max_len=256 → 258 槽，cap≤256）刚好不越界，但调用方一旦传更大的值就会
    ``IndexError``：不是静默错误，却会在评测跑到第 N 个方向时崩掉整场，白跑几小时。
    这里夹死，传多大都不崩。
    """
    cap = int(max_new_tokens)
    pe = getattr(model, "pos_emb", None)
    if pe is not None and hasattr(pe, "num_embeddings"):
        cap = min(cap, int(pe.num_embeddings) - 1)
    return max(1, cap)


def _banned_ngram(seq: List[int], n: int) -> set:
    """禁止会补完 ``seq`` 尾部已出现过的 n-gram 的 token。"""
    if n <= 1 or len(seq) < n:
        return set()
    banned = set()
    prefix = tuple(seq[len(seq) - (n - 1):])
    for i in range(len(seq) - n + 1):
        if tuple(seq[i:i + n - 1]) == prefix:
            banned.add(seq[i + n - 1])
    return banned


@torch.no_grad()
def _reorder_beams(tensors, parent, bsz: int, beam: int):
    """按 beam 的 parent 重排缓存。tensors: [(k, v), ...]，每个 k 形状 (B*beam, h, T, dk)。

    用一次 ``index_select`` 而不是 ``view + [rows, parent] + reshape``：后者会额外产生
    两份 (B*beam, h, T, dk) 的中间张量，每步每层都留一份垃圾，74 步就足以在本机 3GB
    上被 OOM killer 杀掉（实测 rc=137）。分配器碎片也会让它更早发生。
    """
    rows = torch.arange(bsz, device=parent.device)[:, None]
    idx = (rows * beam + parent).reshape(-1)          # (B*beam,)
    out = []
    for k, v in tensors:
        out.append((k.index_select(0, idx).contiguous(),
                    v.index_select(0, idx).contiguous()))
    return out


def beam_search(model, src, src_mask, tgt_lang, beam: int = 4,
                length_penalty: float = 0.6, max_new_tokens: int = 256,
                no_repeat_ngram: int = 0, eos_id: int = None,
                use_cache: bool = True, repetition_guard: bool = False,
                lp_mode: str = "final") -> torch.Tensor:
    """带 KV cache 的批量 beam search（默认）。

    旧的无缓存实现保留为 ``_beam_search_naive``，仅用于回归对比：解码是 O(T^2)，
    29M 模型、句长 74、beam=4 在 2 核上要 2500ms/句，实测 12 方向 × 20 句 20 分钟跑不完。
    """
    if eos_id is None:
        eos_id = _eos_of(model)
    lp_mode = "step" if str(lp_mode).lower() == "step" else "final"
    # 只实现了 encode/decode 的模型（测试桩、旧权重封装的推理对象）没有增量接口，
    # 自动回退到无缓存实现：功能一致，只是慢。这样新增 KV cache 不会破坏既有调用方。
    has_cache_api = hasattr(model, "prepare_cross") and hasattr(model, "decode_step")
    if not use_cache or not has_cache_api:
        return _beam_search_naive(model, src, src_mask, tgt_lang, beam=beam,
                                  length_penalty=length_penalty,
                                  max_new_tokens=max_new_tokens,
                                  no_repeat_ngram=no_repeat_ngram, eos_id=eos_id,
                                  repetition_guard=repetition_guard, lp_mode=lp_mode)
    bsz = src.size(0)
    beam = max(1, int(beam))
    vocab = model.cfg.vocab_size
    max_new_tokens = _clamp_max_new(model, max_new_tokens)
    rows = torch.arange(bsz, device=src.device)[:, None]
    # 屏蔽集在**循环外**算一次。旧写法把它放在 for step 里，每步都重建一次 set
    # 并做一次花式索引：128 步 × 12 方向 × 每方向几十批，属于纯浪费。
    reserved = _reserved_out_ids(model)

    memory = model.encode(src, src_mask)
    memory = memory.repeat_interleave(beam, 0)
    src_mask_b = src_mask.repeat_interleave(beam, 0)
    cross = model.prepare_cross(memory)

    ys = tgt_lang.view(-1, 1).repeat_interleave(beam, 0)        # (B*beam, 1)
    nll = torch.full((bsz * beam,), NEG, device=src.device)
    nll.view(bsz, beam)[:, 0] = 0.0
    # step 模式下最终排序必须用**每步归一化后的分数**，不能再用末尾的
    # ``nll / final_denom`` 重排 ——
    # 那等于"按 step 口径探索、按 final 口径裁决"，而 final 口径恰恰是同长 beam
    # 下排序不变的那一个。实测表现是：调 lp 输出会在中途改变，末尾又被抹回同一个。
    # 这里与 fairseq 一致：维护 score = 累计 logprob / 长度^lp，最后直接取最大。
    score = nll.clone()
    length = torch.zeros(bsz * beam, device=src.device)
    finished = torch.zeros(bsz * beam, dtype=torch.bool, device=src.device)
    caches = None
    last = ys[:, -1]

    for step in range(max_new_tokens):
        # 位置 = 当前输入 token 在序列里的下标：第 0 步输入的是 <tgt_lang>，它在位置 0。
        # 写成 step+1 会让位置编码整体偏移一格，输出与全量 decode 不一致（实测直接改变
        # 生成的 token 序列），而且不会报错，属于最难发现的静默错误。
        logits, new_caches = model.decode_step(last, step, caches, cross, src_mask_b)
        logp = torch.log_softmax(logits.float(), dim=-1)
        logp[:, reserved] = NEG

        if no_repeat_ngram and ys.size(1) > 1:
            for r in range(bsz * beam):
                if bool(finished[r]):
                    continue
                banned = _banned_ngram(ys[r, 1:].tolist(), no_repeat_ngram)
                if not banned:
                    continue
                idx = list(banned)
                if not bool((logp[r, idx] > NEG).all()):
                    logp[r, idx] = NEG

        raw = (nll.unsqueeze(1) + logp).view(bsz, beam, vocab)
        cand = raw
        if lp_mode == "step":
            # 逐步长度归一化（fairseq 的做法）。**只在最终选择时才除以长度**是无效的：
            # 同一句的 beam 通常在同一位置一起吐 <eos>，长度相同 → 归一化因子是常数 →
            # 排序不变（实测 lp 0.4/0.6/0.8/1.0/1.3 五档输出逐字相同）。要让惩罚真正
            # 起作用，必须在**每步 topk 之前**就用当步长度归一化，短假设才可能胜出。
            denom = (((5.0 + length + 1.0) / 6.0) ** length_penalty).view(bsz, beam, 1)
            cand = raw / denom
        cand = cand.reshape(bsz, beam * vocab)
        if bool(finished.any()):
            cand.view(bsz, beam, vocab)[finished.view(bsz, beam)] = NEG

        top_v, top_i = cand.topk(beam, dim=-1)
        parent = (top_i // vocab).reshape(bsz, beam)
        tok = (top_i % vocab).reshape(bsz, beam)
        # 选中的**原始** logprob：step 模式下 top_v 存的是归一化分数，直接累进 nll 会把
        # 归一化因子重复计入，最终分数与"先解码再看长度"的口径对不上。
        pick_v = (raw.gather(2, tok.unsqueeze(-1)).squeeze(-1)
                  if lp_mode == "step" else top_v)

        ys = torch.cat([ys.view(bsz, beam, -1)[rows, parent], tok.unsqueeze(-1)], -1)
        ys = ys.reshape(bsz * beam, -1)

        prev_len = length.view(bsz, beam)[rows, parent].reshape(-1)
        prev_fin = finished.view(bsz, beam)[rows, parent].reshape(-1)
        prev_nll = nll.view(bsz, beam)[rows, parent].reshape(-1)
        prev_score = score.view(bsz, beam)[rows, parent].reshape(-1)

        hit_eos = (tok.reshape(-1) == eos_id)
        nll = torch.where(prev_fin, prev_nll, pick_v.reshape(-1))
        # top_v 在 step 模式下就是 raw/denom（归一化分数），在 final 模式下是 raw。
        score = torch.where(prev_fin, prev_score, top_v.reshape(-1))
        length = torch.where(prev_fin, prev_len, prev_len + 1.0)
        finished = prev_fin | hit_eos

        if bool(finished.any()):
            ys[finished, -1] = eos_id

        caches = _reorder_beams(new_caches, parent, bsz, beam)
        # 交叉注意力的 K/V 绑定的是"这一行现在代表哪一句"，parent 一变就必须跟着变。
        # 漏掉这一步的后果不是崩，而是每步之后所有 beam 都在看别的句子（静默错误）。
        cross = _reorder_beams(cross, parent, bsz, beam)

        if repetition_guard and ys.size(1) >= 13:
            seg = ys[:, -12:]
            dead = ((seg[:, 0:3] == seg[:, 3:6]).all(-1)
                    & (seg[:, 3:6] == seg[:, 6:9]).all(-1)
                    & (seg[:, 6:9] == seg[:, 9:12]).all(-1)).view(bsz, beam).all(-1)
            if bool(dead.any()):
                finished.view(bsz, beam)[dead] = True
                # 必须写成 [dead, :, -1]：`t[dead, -1]` 会被解析成"同时索引第 0 维和第 1 维"，
                # 于是把整行（全部 T 个位置）都写成 eos —— 输出直接变成空串。
                # 实测 Gate2 过拟合 16 句里 7 句因此变成空输出，而 teacher forcing 全对。
                ys.view(bsz, beam, -1)[dead, :, -1] = eos_id

        last = ys[:, -1]
        if bool(finished.all()):
            break

    if lp_mode == "step":
        best = score.view(bsz, beam).argmax(dim=-1)
    else:
        norm = nll / (((5.0 + length) / 6.0) ** length_penalty)
        best = norm.view(bsz, beam).argmax(dim=-1)
    return ys.view(bsz, beam, -1)[rows[:, 0], best]


def _beam_search_naive(model, src, src_mask, tgt_lang, beam: int = 4,
                       length_penalty: float = 0.6, max_new_tokens: int = 256,
                       no_repeat_ngram: int = 0, eos_id: int = None,
                       repetition_guard: bool = False,
                       lp_mode: str = "final") -> torch.Tensor:
    """批量 beam search，返回 (B, T) token id，首 token 为目标语言 token。

    长度归一化用 GNMT 的 ``((5+|y|)/6)^alpha``；已结束的假设按自己的 |y| 计分。
    """
    bsz = src.size(0)
    beam = max(1, int(beam))
    vocab = model.cfg.vocab_size
    if eos_id is None:
        eos_id = _eos_of(model)
    reserved = _reserved_out_ids(model)
    lp_mode = "step" if str(lp_mode).lower() == "step" else "final"
    max_new_tokens = _clamp_max_new(model, max_new_tokens)
    rows = torch.arange(bsz, device=src.device)[:, None]

    memory = model.encode(src, src_mask)                       # (B, S, D)
    # 同一句的所有 beam 共享同一份 encoder 输出，复制后不必再按 parent 重排
    memory = memory.repeat_interleave(beam, 0)
    src_mask = src_mask.repeat_interleave(beam, 0)
    ys = tgt_lang.view(-1, 1).repeat_interleave(beam, 0)        # (B*beam, 1)

    nll = torch.full((bsz * beam,), NEG, device=src.device)     # 累计 logprob
    nll.view(bsz, beam)[:, 0] = 0.0                             # 只有第一条 beam 活着
    length = torch.zeros(bsz * beam, device=src.device)
    finished = torch.zeros(bsz * beam, dtype=torch.bool, device=src.device)

    for _ in range(max_new_tokens):
        logits = model.decode(memory, src_mask, ys)[:, -1]      # (B*beam, V)
        logp = torch.log_softmax(logits.float(), dim=-1)
        # 保留位不能作为生成候选：<pad> 会直接被 decode 截成空串，<unk> 是字节级 BPE
        # 下永远用不到的位，语言 token 解出来是空字节串（会静默吞掉一段文本）。
        # 训练时它们仍然参与 loss（不需要，label 里没有），
        # 但推理必须屏蔽，否则「harness 输出空串」会伪装成「翻译质量差」。
        logp[:, reserved] = NEG

        if no_repeat_ngram and ys.size(1) > 1:
            for r in range(bsz * beam):
                if finished[r]:
                    continue
                seq = ys[r, 1:].tolist()                        # 跳过 <tgt_lang>
                banned = _banned_ngram(seq, no_repeat_ngram)
                if not banned:
                    continue
                idx = list(banned)
                if not bool((logp[r, idx] > NEG).all()):         # 全被禁则不禁
                    logp[r, idx] = NEG

        raw = (nll.unsqueeze(1) + logp).view(bsz, beam, vocab)
        cand = raw
        if lp_mode == "step":
            denom = (((5.0 + length + 1.0) / 6.0) ** length_penalty).view(bsz, beam, 1)
            cand = raw / denom
        cand = cand.reshape(bsz, beam * vocab)
        if bool(finished.any()):
            # 已结束的假设退出竞争：这是上一版缺失的一步
            cand.view(bsz, beam, vocab)[finished.view(bsz, beam)] = NEG

        top_v, top_i = cand.topk(beam, dim=-1)                   # (B, beam)
        parent = (top_i // vocab).reshape(bsz, beam)
        tok = (top_i % vocab).reshape(bsz, beam)
        pick_v = (raw.gather(2, tok.unsqueeze(-1)).squeeze(-1)
                  if lp_mode == "step" else top_v)

        ys = ys.view(bsz, beam, -1)[rows, parent]
        ys = torch.cat([ys, tok.unsqueeze(-1)], dim=-1).reshape(bsz * beam, -1)

        prev_len = length.view(bsz, beam)[rows, parent].reshape(-1)
        prev_fin = finished.view(bsz, beam)[rows, parent].reshape(-1)
        prev_nll = nll.view(bsz, beam)[rows, parent].reshape(-1)

        hit_eos = (tok.reshape(-1) == eos_id)
        # 已结束的假设：分数、长度全部冻结（后续 token 只是占位）
        nll = torch.where(prev_fin, prev_nll, pick_v.reshape(-1))
        length = torch.where(prev_fin, prev_len, prev_len + 1.0)
        finished = prev_fin | hit_eos

        # 已结束的位置统一补 <eos>，保证 decode 时立刻截断，不把占位 token 输出成文本
        if bool(finished.any()):
            ys[finished, -1] = eos_id

        # ---- 重复塌缩早停 ----------------------------------------------------
        # 未收敛 / 未训练的模型不会吐 <eos>，会把 max_new_tokens 跑满，而且输出的是
        # 同一串 token 反复重复。实测 12 方向 × 20 句 beam=4 因此跑 20 分钟没结束。
        # 这里检查「末尾 12 个 token 是不是 4 次相同的 3-gram」：正常翻译几乎不可能命中
        # （要求 4 次完全相同的三连），而塌缩输出 12 步内就会命中。命中后按已结束处理，
        # 分数按当前长度归一化，等价于"这句就译到这里"。
        if repetition_guard and ys.size(1) >= 13:
            seg = ys[:, -12:]
            if bool(((seg[:, 0:3] == seg[:, 3:6]).all(-1)
                     & (seg[:, 3:6] == seg[:, 6:9]).all(-1)
                     & (seg[:, 6:9] == seg[:, 9:12]).all(-1)).view(bsz, beam).all(-1).any()):
                dead = ((seg[:, 0:3] == seg[:, 3:6]).all(-1)
                        & (seg[:, 3:6] == seg[:, 6:9]).all(-1)
                        & (seg[:, 6:9] == seg[:, 9:12]).all(-1)).view(bsz, beam).all(-1)
                finished.view(bsz, beam)[dead] = True
                # 必须写成 [dead, :, -1]：`t[dead, -1]` 会被解析成"同时索引第 0 维和第 1 维"，
                # 于是把整行（全部 T 个位置）都写成 eos —— 输出直接变成空串。
                # 实测 Gate2 过拟合 16 句里 7 句因此变成空输出，而 teacher forcing 全对。
                ys.view(bsz, beam, -1)[dead, :, -1] = eos_id

        if bool(finished.all()):
            break

    norm = nll / (((5.0 + length) / 6.0) ** length_penalty)
    best = norm.view(bsz, beam).argmax(dim=-1)                   # (B,)
    return ys.view(bsz, beam, -1)[rows[:, 0], best]


@torch.no_grad()
def greedy_decode(model, src, src_mask, tgt_lang, max_new_tokens: int = 256,
                  no_repeat_ngram: int = 0, eos_id: int = None) -> torch.Tensor:
    """贪心：等价于 beam=1 的 beam_search（同一套结束语义，便于公平对比）。"""
    return beam_search(model, src, src_mask, tgt_lang, beam=1,
                       length_penalty=1.0, max_new_tokens=max_new_tokens,
                       no_repeat_ngram=no_repeat_ngram, eos_id=eos_id)
