"""解码策略的**单一事实来源**。

这个模块存在的原因不是"整理代码"，而是一类已经发生过的真实缺陷：

同一份权重、同一批句子，在四个入口被用了四套不同的生成长度上限 ——

| 入口 | 旧 cap 规则 | 实际上限 |
|---|---|---|
| ``train.evaluate``（选 best.pt） | ``min(256, 96, 2*src+8)`` | **96** |
| ``evaluate.py``（对外报分） | ``max(96, 3*src+8)``，夹 ``max_len`` | **256** |
| ``scripts/eval_final.py`` | 同 train.evaluate | 96 |
| ``infer.py``（单句） | ``--max-new`` 默认 | **256** |

后果有两层，都是静默的：

1. **best.pt 按 96 截断的分数选，对外却报 256 截断的分数**。两者选的
   checkpoint 不一定是同一个，"训练日志里 chrF 70、最终评测 64"不是模型退化，
   是两把尺子。
2. **短句被 96 的下界放行**。参考译文约 12 token，cap 却给 96，于是"拖尾 80 个
   token 再停"和"正常 12 个 token 停"在同一 cap 下同分，截断红利被算进指标。

同理，``length_penalty`` 在 ``lp_mode="final"`` 下对同长 beam 是常数、排序不变
（实测 0.4/0.6/0.8/1.0/1.3 五档输出逐字相同），但三个入口的默认值分别是
1.0 / 0.6 / 0.6，且都是 ``final``。默认值等于"这个参数不起作用"。

因此：**所有入口只能通过 ``DecodePolicy`` 构造解码参数，不得自行算 cap**。
``DECODE_POLICY_VERSION`` 变了就意味着评测口径变了，旧分数不可直接比较，
要写进 checkpoint 与结果 JSON 一起追踪。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Optional

# 改 cap 规则、默认 lp、默认护栏开关，都必须改这个字符串。
# 它与 checkpoint / 结果 JSON 一起落盘，用于回答"这两个分数是不是同一把尺子"。
DECODE_POLICY_VERSION = "d1"

# 评分与验收禁止开启的护栏（见 search.py 模块注释）：
# tri-gram 禁令会删掉正常译文里的重复虚词，重复守卫会截断合法重复，
# 两者都会让"分数"衡量的是护栏改写后的输出，而不是模型本身。
SCORING_NGRAM = 0


@dataclass(frozen=True)
class DecodePolicy:
    """一次解码的全部可变量。frozen：构造后不可改，避免调用点各改一半。"""

    beam: int = 4
    # step 模式每步 topk 前按 ((5+len+1)/6)^lp 归一化，长度惩罚才真正改变排序。
    # final 模式只在末尾归一化，同批 beam 长度相同时是常数、排序不变 —— 保留它只为复现历史数字。
    length_penalty: float = 1.0
    lp_mode: str = "step"
    no_repeat_ngram: int = SCORING_NGRAM
    # 生成长度硬上限（还要被模型位置容量和 max_len 再夹一次）
    max_new_tokens: int = 256
    # cap = clamp(len_ratio * src_len + len_slack, len_floor, hard)
    # 3.0 的依据：目标/源的平均 token 比实测约 1.0~1.3，3 倍是"足够宽松但不放纵"；
    # 下界 32 让短句不能靠 cap 拿到拖尾空间（旧值 96 等于放行 8 倍源长）。
    len_ratio: float = 3.0
    len_slack: int = 8
    len_floor: int = 32
    # 源侧 token 上限，超过即截断（保留末尾 <eos>）
    max_src_tokens: int = 256

    # ---------------------------------------------------------------- cap
    def cap(self, src_max: int, model_max_len: int = 256,
            pos_cap: Optional[int] = None) -> int:
        """按批内最长源句算本次生成长度上限。

        三道夹：策略上限 → 模型 max_len → 位置编码槽数-1（第 0 步占位）。
        少最后一道会在评测跑到第 N 个方向时 IndexError 崩掉整场。
        """
        hard = min(int(self.max_new_tokens), int(model_max_len))
        if pos_cap:
            hard = min(hard, int(pos_cap) - 1)
        want = int(self.len_ratio * max(1, int(src_max))) + int(self.len_slack)
        return max(1, min(hard, max(int(self.len_floor), want)))

    # ------------------------------------------------------------- kwargs
    def kwargs(self, cap: int, scoring: bool = True) -> dict:
        """直接展开给 ``search.beam_search``。

        ``scoring=True`` 时强制关闭护栏：评分路径不允许被护栏改写。
        这条以前靠注释约定，现在由代码保证 —— 调用点没有机会传错。
        """
        return {
            "beam": int(self.beam),
            "length_penalty": float(self.length_penalty),
            "lp_mode": self.lp_mode,
            "no_repeat_ngram": (SCORING_NGRAM if scoring else int(self.no_repeat_ngram)),
            "max_new_tokens": int(cap),
        }

    # ----------------------------------------------------------------- io
    def to_dict(self) -> dict:
        d = asdict(self)
        d["version"] = DECODE_POLICY_VERSION
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "DecodePolicy":
        if not d:
            return cls()
        keep = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        # 非法 lp_mode 在 search 里会静默回退 final，等于长度惩罚失效且不报错。
        # 这里就拒掉，别让一个拼写错误变成"调了参数没反应"。
        if str(keep.get("lp_mode", "step")).lower() not in ("step", "final"):
            raise ValueError(f"lp_mode={keep.get('lp_mode')!r} 只能是 step / final")
        return cls(**keep)

    def with_(self, **kw) -> "DecodePolicy":
        """派生一个改了若干字段的新策略（frozen dataclass 的正确用法）。"""
        return replace(self, **kw)


# 训练期评测、最终评测、单句推理共用这一个默认值。
# 以前四个入口各自写死数字，改一处不会改其余三处 —— 这是"口径漂移"的机制性来源。
DEFAULT = DecodePolicy()


def from_checkpoint(ck: dict) -> DecodePolicy:
    """从 checkpoint 取解码策略；老 checkpoint 没有该字段时用当前默认并明确提示。

    老 ckpt 的分数是按旧口径算的，不能假装和现在可比。
    """
    d = ck.get("decode_policy") if isinstance(ck, dict) else None
    if d is None:
        return DEFAULT
    return DecodePolicy.from_dict(d)


def describe(p: DecodePolicy) -> str:
    """一行日志，写进 metrics.jsonl，事后能还原"这个分数怎么来的"。"""
    return (f"decode[{DECODE_POLICY_VERSION}] beam={p.beam} lp={p.length_penalty}/"
            f"{p.lp_mode} ngram={p.no_repeat_ngram} "
            f"cap={p.len_ratio}x+{p.len_slack}(floor {p.len_floor}, max {p.max_new_tokens})")
