"""Encoder-decoder Transformer for multilingual NMT.

Design follows the mainstream recipe (mBART / NLLB / OPUS-MT):

* **Language is a token, not an embedding added to the residual stream.**
  Source side gets `<lang>` prepended to the encoder input; target side uses
  `<lang>` as the decoder start token (NLLB's `decoder_start_token_id`). The old
  design added two language embeddings to the encoder input and gave the decoder
  *no* language signal at all, so the decoder had to guess the output language
  from a diluted encoder state.
* Pre-LN residual blocks, GELU FFN, shared input/output embedding, learned
  positions (same as mBART).
* `encode()` / `decode()` stay separate; `decode_step()` is the KV-cached
  incremental path used by beam search (O(1) per token instead of O(T)).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e4


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    d_model: int = 384
    n_heads: int = 8
    enc_layers: int = 4
    dec_layers: int = 4
    ffn_dim: int = 1536
    dropout: float = 0.1
    max_len: int = 256
    activation: str = "gelu"          # "gelu" (default) | "relu" | "swiglu"
    tie_embeddings: bool = True
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h = n_heads
        self.dk = d_model // n_heads
        self.scale = self.dk ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x, kv, key_padding_mask: Optional[torch.Tensor] = None,
                causal: bool = False):
        b, t, _ = x.shape
        s = kv.size(1)
        q = self.q_proj(x).view(b, t, self.h, self.dk).transpose(1, 2)
        k = self.k_proj(kv).view(b, s, self.h, self.dk).transpose(1, 2)
        v = self.v_proj(kv).view(b, s, self.h, self.dk).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if causal:
            # 只允许看 <= 自身位置。用 s - t 偏移，使 t != s（prefix 解码）时 mask 仍然正确：
            # 写成 arange(t) 只有 t == s 时才等价，一旦前缀 fed 进来就会静默看穿未来。
            q_idx = torch.arange(t, device=x.device)[:, None] + max(0, s - t)
            scores = scores.masked_fill(q_idx < torch.arange(s, device=x.device)[None, :], NEG)
        if key_padding_mask is not None:
            scores = scores.masked_fill(~key_padding_mask[:, None, None, :], NEG)

        attn = torch.softmax(scores, dim=-1)
        attn = F.dropout(attn, self.dropout, self.training)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.h * self.dk)
        return self.out_proj(out)

    def forward_step(self, x, k, v, key_padding_mask=None, append=True):
        """增量版：x 只有 1 个位置。``append=True`` 时把新 K/V 接到缓存尾部（自注意力），
        ``append=False`` 时 k/v 是完整的外部记忆（交叉注意力，不增长）。

        没有 KV cache 的解码是 O(T^2)（每步重算整段前缀）：实测 29M 模型、句长 74、
        beam=4 在 2 核上是 34ms/步、2500ms/句。加了缓存后每步只算 1 个 token。
        """
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.h, self.dk).transpose(1, 2)
        if append:
            k_new = self.k_proj(x).view(b, t, self.h, self.dk).transpose(1, 2)
            v_new = self.v_proj(x).view(b, t, self.h, self.dk).transpose(1, 2)
            k = k_new if k is None else torch.cat([k, k_new], dim=2)
            v = v_new if v is None else torch.cat([v, v_new], dim=2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if key_padding_mask is not None:
            scores = scores.masked_fill(~key_padding_mask[:, None, None, :], NEG)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.h * self.dk)
        return self.out_proj(out), k, v


class FFN(nn.Module):
    """Gated FFN (SwiGLU) or the classic 2-layer one; hidden width of the gated
    variant is scaled by 2/3 so the parameter count stays comparable."""

    def __init__(self, d_model: int, ffn_dim: int, dropout: float, activation: str):
        super().__init__()
        self.dropout = dropout
        self.act_name = activation
        if activation == "swiglu":
            hidden = int(ffn_dim * 2 / 3)
            self.fc1 = nn.Linear(d_model, hidden)   # gate
            self.fc3 = nn.Linear(d_model, hidden)   # value
            self.fc2 = nn.Linear(hidden, d_model)
        else:
            self.fc1 = nn.Linear(d_model, ffn_dim)
            self.fc2 = nn.Linear(ffn_dim, d_model)

    def forward(self, x):
        if self.act_name == "swiglu":
            h = F.silu(self.fc1(x)) * self.fc3(x)
        else:
            h = self.fc1(x)
            h = F.gelu(h) if self.act_name == "gelu" else F.relu(h)
        return self.fc2(F.dropout(h, self.dropout, self.training))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = Attention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = FFN(cfg.d_model, cfg.ffn_dim, cfg.dropout, cfg.activation)
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.self_attn(h, h, key_padding_mask=mask)
        x = x + self.ffn(self.ln2(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = Attention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.cross_attn = Attention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = FFN(cfg.d_model, cfg.ffn_dim, cfg.dropout, cfg.activation)
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ln3 = nn.LayerNorm(cfg.d_model)

    def forward(self, x, memory, memory_mask, tgt_pad_mask=None):
        h = self.ln1(x)
        x = x + self.self_attn(h, h, key_padding_mask=tgt_pad_mask, causal=True)
        h = self.ln2(x)
        x = x + self.cross_attn(h, memory, key_padding_mask=memory_mask)
        x = x + self.ffn(self.ln3(x))
        return x

    def forward_step(self, x, cross_k, cross_v, memory_mask, cache=None):
        h = self.ln1(x)
        a, k, v = self.self_attn.forward_step(h, cache[0] if cache else None,
                                              cache[1] if cache else None, append=True)
        x = x + a
        h = self.ln2(x)
        c, _, _ = self.cross_attn.forward_step(h, cross_k, cross_v,
                                               key_padding_mask=memory_mask, append=False)
        x = x + c
        x = x + self.ffn(self.ln3(x))
        return x, (k, v)


class Translator(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        # +2: one slot for the language-token prefix, one spare
        self.pos_emb = nn.Embedding(cfg.max_len + 2, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.encoder = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.enc_layers)])
        self.decoder = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.dec_layers)])
        self.enc_ln = nn.LayerNorm(cfg.d_model)
        self.dec_ln = nn.LayerNorm(cfg.d_model)
        if cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.tok_emb.weight
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.apply(self._init_weights)
        # nn.Embedding(padding_idx=0) 的零初始化会被上面的 apply(normal_) 覆盖。
        # 不重新置零虽然被 mask 挡住，但 <pad> 行会在 tied lm_head 里投影出非零 logits，
        # 解码时必须额外屏蔽（已屏蔽），属于"能跑但没必要"的隐患，这里直接补回。
        with torch.no_grad():
            self.tok_emb.weight[cfg.pad_id].zero_()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    # ---------------------------------------------------------------- parts
    def _check_len(self, t: int, what: str):
        cap = self.pos_emb.num_embeddings
        if t > cap:
            raise ValueError(
                f"{what}长度 {t} 超过位置编码容量 {cap}（config.max_len={self.cfg.max_len}）。"
                f"检查 data 的 max_src_len/max_tgt_len 是否大于 config 的 max_len；"
                f"这条断言存在的意义是把「跑到一半 IndexError」变成开训第一秒的明确报错。")

    def encode(self, src, src_mask) -> torch.Tensor:
        b, t = src.shape
        self._check_len(t, "源序列")
        pos = torch.arange(t, device=src.device)[None, :]
        x = self.dropout(self.tok_emb(src) + self.pos_emb(pos))
        for layer in self.encoder:
            x = layer(x, src_mask)
        return self.enc_ln(x)

    def decode(self, memory, memory_mask, tgt_in, tgt_pad_mask=None) -> torch.Tensor:
        b, u = tgt_in.shape
        self._check_len(u, "目标序列")
        pos = torch.arange(u, device=tgt_in.device)[None, :]
        x = self.dropout(self.tok_emb(tgt_in) + self.pos_emb(pos))
        for layer in self.decoder:
            x = layer(x, memory, memory_mask, tgt_pad_mask)
        return self.lm_head(self.dec_ln(x))

    def forward(self, src, src_mask, tgt_in, tgt_pad_mask=None) -> torch.Tensor:
        return self.decode(self.encode(src, src_mask), src_mask, tgt_in, tgt_pad_mask)

    # ------------------------------------------------------ incremental decode
    def prepare_cross(self, memory):
        """把每层交叉注意力的 K/V 预先算好：解码时 memory 不变，重算是纯浪费。"""
        out = []
        for layer in self.decoder:
            a = layer.cross_attn
            b, s, _ = memory.shape
            k = a.k_proj(memory).view(b, s, a.h, a.dk).transpose(1, 2)
            v = a.v_proj(memory).view(b, s, a.h, a.dk).transpose(1, 2)
            out.append((k, v))
        return out

    def decode_step(self, last_tok, pos: int, caches, cross_kvs, memory_mask):
        """推进一步：输入上一步的 token，返回 (logits (B,V), 新的自注意力缓存)。"""
        b = last_tok.size(0)
        p = torch.tensor([pos], device=last_tok.device)
        x = self.tok_emb(last_tok)[:, None, :] + self.pos_emb(p)[None, :, :]
        x = self.dropout(x)
        new_caches = []
        for i, layer in enumerate(self.decoder):
            x, c = layer.forward_step(x, cross_kvs[i][0], cross_kvs[i][1], memory_mask,
                                      caches[i] if caches is not None else None)
            new_caches.append(c)
        return self.lm_head(self.dec_ln(x))[:, -1], new_caches

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def nbytes_int8(self) -> float:
        """Rough INT8 footprint in MiB (weights 1B, biases/norms 4B)."""
        total = 0
        for _, p in self.named_parameters():
            total += p.numel() * (4 if p.dim() <= 1 else 1)
        return total / 2**20


def build_model(cfg: ModelConfig, device="cpu") -> Translator:
    m = Translator(cfg)
    n = m.param_count()
    emb = cfg.vocab_size * cfg.d_model
    print(f"[model] {n/1e6:.2f}M params ({emb/1e6:.2f}M embedding, "
          f"{(n-emb)/1e6:.2f}M body), d_model={cfg.d_model}, "
          f"{cfg.enc_layers}+{cfg.dec_layers} layers, act={cfg.activation}")
    return m.to(device)
