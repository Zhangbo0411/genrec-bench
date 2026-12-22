"""TIGER 的输入构造：把商品序列展开成语义 ID token 序列。

口径与方案文档第 4 节一致：
- 历史截断到最近 20 个商品（--max_len）；
- 编码器输入 = [BOS] + 历史中每个商品的 SID token 顺序拼接（与 TIGER 一致，不插分隔符）；
- 解码器输入 = [BOS] + 目标商品 SID；训练目标 = 目标商品 SID + [EOS]；
- padding 用 0，掩码在 CPU 侧算成加性浮点张量再上卡（设备上不产生 bool 张量）。
"""
from __future__ import annotations

import json
import os

import numpy as np

NEG = -1e9


def load_sid(semid_dir):
    """读取码本产物，返回 (sid_ids, specials, n_tokens)。

    sid_ids: (n_items+1, Lmax)，第 0 行是 padding，第 i 行是商品编号 i 的 SID（右 padding）
    specials: {"bos": x, "eos": y}，编号接在码本 token 之后；0 仍是 padding
    """
    sid = np.load(os.path.join(semid_dir, "sid_ids.npy"))
    with open(os.path.join(semid_dir, "sid_vocab.json")) as f:
        vocab = json.load(f)
    assert sid.ndim == 2 and (sid[0] == 0).all(), "sid_ids 第 0 行必须是 padding"
    max_tok = max(int(v) for v in vocab.values())
    assert int(sid.max()) <= max_tok, "sid_ids 中的 token 超出词表"
    specials = {"bos": max_tok + 1, "eos": max_tok + 2}
    return sid, specials, max_tok + 3


def item_token_lists(sid):
    """商品编号 -> token 列表（去掉右 padding）。下标 0 为空列表。"""
    out = [[] for _ in range(sid.shape[0])]
    for i in range(1, sid.shape[0]):
        out[i] = [int(t) for t in sid[i] if t != 0]
    return out


class TrainExamples:
    """每个 train 位置 i（1 <= i < len(seq)）是一条样本：输入 seq[:i] 的最近 max_len 个商品，目标 seq[i]。

    把每个用户的历史预先展开成一维 token 数组 flat[u]，并记录商品边界 off[u]，
    这样第 (u, i) 条样本的编码器输入就是一次切片，训练时不用逐商品拼接。
    """

    def __init__(self, train_seqs, item_tokens, max_len, bos):
        self.max_len, self.bos = max_len, bos
        self.item_tokens = item_tokens
        self.flat, self.off, self.seqs = {}, {}, {}
        us, ends = [], []
        for uid, seq in train_seqs.items():
            o = np.zeros(len(seq) + 1, dtype=np.int64)
            for j, it in enumerate(seq):
                o[j + 1] = o[j] + len(item_tokens[it])
            arr = np.zeros(int(o[-1]), dtype=np.int64)
            for j, it in enumerate(seq):
                arr[o[j]:o[j + 1]] = item_tokens[it]
            self.flat[uid], self.off[uid], self.seqs[uid] = arr, o, seq
            for i in range(1, len(seq)):
                us.append(uid)
                ends.append(i)
        self.us = np.asarray(us, dtype=np.int64)
        self.ends = np.asarray(ends, dtype=np.int64)

    def __len__(self):
        return len(self.us)

    def lengths(self):
        """每条样本编码器输入的 token 数（含 BOS），用于长度分桶。"""
        out = np.empty(len(self.us), dtype=np.int64)
        for j, (uid, i) in enumerate(zip(self.us.tolist(), self.ends.tolist())):
            o = self.off[uid]
            out[j] = 1 + o[i] - o[max(0, i - self.max_len)]
        return out

    def src(self, j):
        uid, i = int(self.us[j]), int(self.ends[j])
        o = self.off[uid]
        hist = self.flat[uid][o[max(0, i - self.max_len)]:o[i]]
        return np.concatenate([[self.bos], hist]).astype(np.int64)

    def target(self, j):
        return self.seqs[int(self.us[j])][int(self.ends[j])]

    def batch(self, idx, eos):
        src, mask = pad_src([self.src(j) for j in idx])
        dec_in, dec_out = make_targets([self.target(j) for j in idx], self.item_tokens, self.bos, eos)
        return src, mask, dec_in, dec_out


def encode_history(hist, item_tokens, max_len, bos):
    """评测用：商品编号列表 -> 编码器输入。冷启动用户（空历史）只有 BOS。"""
    hs = hist[-max_len:] if max_len else hist
    toks = [bos]
    for it in hs:
        toks.extend(item_tokens[it])
    return np.asarray(toks, dtype=np.int64)


def pad_src(rows):
    """右 padding 成 (B, L) 并生成加性掩码 (B, 1, 1, L)。"""
    L = max(len(r) for r in rows)
    src = np.zeros((len(rows), L), dtype=np.int64)
    for j, r in enumerate(rows):
        src[j, :len(r)] = r
    mask = np.where(src == 0, NEG, 0.0).astype(np.float32)[:, None, None, :]
    return src, mask


def make_targets(targets, item_tokens, bos, eos):
    """目标商品编号 -> dec_in = [BOS, s1..sn, 0..]，dec_out = [s1..sn, EOS, 0..]，右 padding。

    解码器只用因果掩码：右 padding 时真实位置只会看到更早的真实位置，padding 位置的输出在损失里
    被 ignore_index=0 跳过，因此不需要单独的 key padding 掩码。
    """
    sids = [item_tokens[t] for t in targets]
    Lt = 1 + max(len(s) for s in sids)
    dec_in = np.zeros((len(sids), Lt), dtype=np.int64)
    dec_out = np.zeros((len(sids), Lt), dtype=np.int64)
    for j, s in enumerate(sids):
        dec_in[j, 0] = bos
        dec_in[j, 1:1 + len(s)] = s
        dec_out[j, :len(s)] = s
        dec_out[j, len(s)] = eos
    return dec_in, dec_out
