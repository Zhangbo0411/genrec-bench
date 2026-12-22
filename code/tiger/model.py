"""TIGER 的编码器-解码器（小型 Transformer）。

与 SASRec 的实现约定一致：手写注意力，掩码一律用加性浮点张量，设备路径上不产生 bool 张量
（部分加速卡后端不支持部分 bool 算子，见测试 test_no_bool_tensors_on_device_path）。

- 编码器输入：BOS + 历史商品的 SID token 顺序拼接（与 TIGER 一致，不插分隔符）
- 解码器输入：BOS + 目标商品 SID；训练目标是 目标 SID + EOS
- 词表共享：输出层直接复用 token 嵌入矩阵
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

NEG = -1e9


class MHA(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, kv, mask):
        B, Lq, D = x.shape
        Lk = kv.shape[1]
        q = self.q(x).view(B, Lq, self.h, self.dk).transpose(1, 2)
        k, v = self.kv(kv).view(B, Lk, 2, self.h, self.dk).permute(2, 0, 3, 1, 4)
        att = torch.matmul(q, k.transpose(-1, -2)) * (self.dk ** -0.5) + mask
        att = self.drop(torch.softmax(att, dim=-1))
        out = torch.matmul(att, v).transpose(1, 2).reshape(B, Lq, D)
        return self.o(out)


class FFN(nn.Module):
    def __init__(self, d_model, mult, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_model * mult), nn.GELU(),
                                 nn.Linear(d_model * mult, d_model), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class EncLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(d_model)
        self.att = MHA(d_model, n_heads, dropout)
        self.n2 = nn.LayerNorm(d_model)
        self.ff = FFN(d_model, 4, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.n1(x)
        x = x + self.drop(self.att(h, h, mask))
        return x + self.drop(self.ff(self.n2(x)))


class DecLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(d_model)
        self.self_att = MHA(d_model, n_heads, dropout)
        self.n2 = nn.LayerNorm(d_model)
        self.cross_att = MHA(d_model, n_heads, dropout)
        self.n3 = nn.LayerNorm(d_model)
        self.ff = FFN(d_model, 4, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, self_mask, cross_mask):
        h = self.n1(x)
        x = x + self.drop(self.self_att(h, h, self_mask))
        h = self.n2(x)
        x = x + self.drop(self.cross_att(h, mem, cross_mask))
        return x + self.drop(self.ff(self.n3(x)))


class TIGER(nn.Module):
    def __init__(self, n_tokens, d_model=128, n_heads=4, n_layers=4, dropout=0.1,
                 max_src_len=96, max_tgt_len=8, pad=0):
        super().__init__()
        assert max_tgt_len >= 2, "解码器至少要能放 BOS 和一个 token"
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.temp = 1.0                      # 搜索温度（1.0 表示不缩放）
        self.tok = nn.Embedding(n_tokens, d_model, padding_idx=pad)
        self.enc_pos = nn.Embedding(max_src_len, d_model)
        self.dec_pos = nn.Embedding(max_tgt_len, d_model)
        self.enc = nn.ModuleList([EncLayer(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.dec = nn.ModuleList([DecLayer(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.norm_e = nn.LayerNorm(d_model)
        self.norm_d = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)
        # 因果掩码与 padding 词表偏置：加性浮点，避免设备上生成 bool 张量
        self.register_buffer("causal",
                             torch.triu(torch.full((max_tgt_len, max_tgt_len), NEG), diagonal=1),
                             persistent=False)
        # 初始化：token 嵌入与输出层共享，std = d^-0.5 时输入 (×√d) 与输出 logits 的方差都约为 1；
        # 默认 N(0,1) 会让初始 logits 方差约为 d，首轮 loss 高达 60+
        nn.init.normal_(self.tok.weight, std=d_model ** -0.5)
        nn.init.normal_(self.enc_pos.weight, std=0.02)
        nn.init.normal_(self.dec_pos.weight, std=0.02)
        with torch.no_grad():
            self.tok.weight[pad].zero_()
        pad_bias = torch.zeros(n_tokens)
        pad_bias[pad] = NEG                   # 第 0 号 token（padding）在搜索中永不入选
        self.register_buffer("pad_bias", pad_bias, persistent=False)

    # ------------------------------------------------------------------
    def encode(self, src, src_mask):
        L = src.shape[1]
        x = self.tok(src) * math.sqrt(self.d_model)
        x = self.emb_drop(x + self.enc_pos.weight[:L].unsqueeze(0))
        for blk in self.enc:
            x = blk(x, src_mask)
        return self.norm_e(x)

    def decode(self, dec_in, mem, src_mask, dec_key_mask=None):
        L = dec_in.shape[1]
        x = self.tok(dec_in) * math.sqrt(self.d_model)
        x = self.emb_drop(x + self.dec_pos.weight[:L].unsqueeze(0))
        self_mask = self.causal[:L, :L].unsqueeze(0).unsqueeze(0)
        if dec_key_mask is not None:
            self_mask = self_mask + dec_key_mask
        for blk in self.dec:
            x = blk(x, mem, self_mask, src_mask)
        return self.norm_d(x)

    def forward(self, src, dec_in, src_mask, dec_key_mask=None):
        """返回 (B, Lt, V) 的 logits。"""
        mem = self.encode(src, src_mask)
        h = self.decode(dec_in, mem, src_mask, dec_key_mask)
        return h @ self.tok.weight.t()

    def step_logits(self, dec_in, mem, src_mask):
        """束搜索用：只取解码器最后一个位置的 logits，(B, V)。"""
        return self.decode(dec_in, mem, src_mask)[:, -1] @ self.tok.weight.t()

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
