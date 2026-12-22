"""SASRec：基于商品 ID 的自注意力序列模型，全量 softmax 交叉熵训练。

按方案文档的"强基线"要求：
- 训练目标是对全目录商品的完整交叉熵，不做负采样；
- 每个位置都预测下一个商品（原版 SASRec 的训练方式），只在有效位置上计算损失；
- 输入左侧 padding；
- 评测时取最后一个位置的隐状态，与全部商品向量点积排序（输入/输出商品向量共享）。

注意力用显式矩阵运算实现，不依赖 nn.MultiheadAttention 或 SDPA 的掩码约定，便于排查数值问题。

设备兼容约定：训练和推理路径中不在设备上做 bool 运算（部分后端不支持 bool 输出的 eye 等算子）。
掩码一律用加性浮点掩码（0 / NEG）；有效位用 seq.clamp(0, 1) 得到 0/1 浮点。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9      # 有限大负数：被屏蔽位置 exp 后在 fp32 下精确为 0；整行屏蔽时也不会产生 NaN


class SASRec(nn.Module):
    def __init__(self, n_items: int, dim: int = 64, n_layers: int = 2, n_heads: int = 2,
                 dropout: float = 0.2, max_len: int = 20):
        super().__init__()
        assert dim % n_heads == 0
        self.n_items = n_items          # 不含 padding；编号 1..n_items
        self.max_len = max_len
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(dim, n_heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)
        # 因果加性掩码 [max_len, max_len]：对角线及以下 0，以上 NEG（在 CPU 上构造，随 .to(device) 拷贝）
        self.register_buffer("causal_bias", torch.triu(torch.full((max_len, max_len), NEG), diagonal=1),
                             persistent=False)
        # 打分偏置：padding 列（编号 0）恒为 NEG，避免对输出做原地赋值
        pad_bias = torch.zeros(n_items + 1)
        pad_bias[0] = NEG
        self.register_buffer("pad_bias", pad_bias, persistent=False)
        self._init()

    def _init(self):
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def hidden(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: [B, L]（L <= max_len），左 padding，0 为 padding。返回每个位置的隐状态 [B, L, D]。"""
        B, L = seq.shape
        h = self.item_emb(seq) * math.sqrt(self.item_emb.embedding_dim)
        valid = seq.clamp(0, 1).to(h.dtype)                          # [B, L]，1 有效 / 0 padding
        h = h + self.pos_emb.weight[self.max_len - L:].unsqueeze(0)   # 位置编码右对齐
        h = self.emb_dropout(h) * valid.unsqueeze(-1)
        # 加性掩码 [B, L, L]：因果 + key 为 padding 时屏蔽。
        # padding 行的 key 全被屏蔽时 softmax 退化为均匀分布（值有限，不产生 NaN），其输出随后被 valid 清零、不参与计算。
        bias = self.causal_bias[:L, :L].unsqueeze(0) + (1.0 - valid).unsqueeze(1) * NEG
        for blk in self.blocks:
            h = blk(h, bias) * valid.unsqueeze(-1)
        return self.norm(h)

    def scores(self, h: torch.Tensor) -> torch.Tensor:
        """h: [..., D] -> 对 0..n_items 的打分；padding 列为 NEG。"""
        return h @ self.item_emb.weight.t() + self.pad_bias

    def user_vec(self, seq: torch.Tensor) -> torch.Tensor:
        return self.hidden(seq)[:, -1]


class Block(nn.Module):
    def __init__(self, dim, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(dim * 4, dim), nn.Dropout(dropout))

    def forward(self, x, bias):
        B, L, D = x.shape
        H = self.n_heads
        q, k, v = self.qkv(self.norm1(x)).view(B, L, 3, H, D // H).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(D // H)          # [B,H,L,L]
        att = att + bias.unsqueeze(1)
        att = self.attn_drop(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).reshape(B, L, D)
        x = x + self.drop1(self.proj(out))
        return x + self.ff(self.norm2(x))


def build_train_chunks(train_seqs: dict, max_len: int):
    """把训练序列切成长度 max_len+1 的块（从序列末尾往前切，步长 max_len），
    每块的输入为前 max_len 个、目标为后 max_len 个，左 padding。
    这样每个训练目标（每个用户的第 2 个及之后的商品）恰好被预测一次。"""
    xs, ys = [], []
    for s in train_seqs.values():
        n = len(s)
        end = n
        while end > 1:
            start = max(0, end - max_len - 1)
            c = s[start:end]
            pad = max_len + 1 - len(c)
            c = [0] * pad + c
            xs.append(c[:-1])
            ys.append(c[1:])
            end = start + 1                 # 下一块的最后一个商品作为本块的第一个输入，保证目标不重不漏
            if start == 0:
                break
    X = np.asarray(xs, dtype=np.int64)
    Y = np.asarray(ys, dtype=np.int64)
    Y[X == 0] = 0                           # 输入是 padding 的位置不产生训练目标（序列首个商品不被预测）
    return X, Y


def build_train_windows(train_seqs, max_len):
    """One sliding window per target, aligned with TIGER and MiniOneRec."""
    windows = [(s[max(0, i - max_len):i], s[i])
               for s in train_seqs.values() for i in range(1, len(s))]
    inputs = pad_left([h for h, _ in windows], max_len)
    targets = np.asarray([t for _, t in windows], dtype=np.int64)
    return inputs, targets


def pad_left(histories, max_len: int) -> np.ndarray:
    out = np.zeros((len(histories), max_len), dtype=np.int64)
    for i, h in enumerate(histories):
        h = h[-max_len:]
        if h:
            out[i, max_len - len(h):] = h
    return out
