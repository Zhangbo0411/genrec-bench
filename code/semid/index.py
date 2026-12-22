"""把每层码拼成语义 ID 字符串，并保证全局唯一。

格式与 MiniOneRec 一致：`<a_12> <b_87> <c_203>`，同一 (a,b,c) 前缀下撞车的商品追加 `<d_r>`（组内序号）。
变量长度：只有撞车的商品才多一个 token，前缀树可以直接处理。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

LETTERS = "abcdefgh"


def tokens_for(code_row, level: int) -> str:
    return f"<{LETTERS[level]}_{int(code_row[level])}>"


def build_index(codes: np.ndarray, suffix_all: bool = False):
    """codes: (N, L) 每层码。返回 (index: dict[int, list[str]], stats)。"""
    codes = np.asarray(codes)
    N, L = codes.shape
    groups = defaultdict(list)
    for i, c in enumerate(codes.tolist()):
        groups[tuple(c)].append(i)

    index = {}
    for c, members in groups.items():
        for r, i in enumerate(members):
            toks = [tokens_for(c, l) for l in range(L)]
            if len(members) > 1 or suffix_all:
                toks.append(f"<{LETTERS[L]}_{r}>")
            index[i] = toks

    assert len({tuple(v) for v in index.values()}) == N, "语义 ID 不唯一"
    stats = {
        "n_items": N,
        "levels": L,
        "unique_prefixes": len(groups),
        "collision_items": N - len(groups),            # 多余的商品数（N - 唯一前缀数）
        "items_with_suffix": sum(len(m) for m in groups.values() if len(m) > 1),  # 实际被加后缀的商品数
        "collision_rate": (N - len(groups)) / N,
        "max_collision_group": max(len(m) for m in groups.values()),
        "sid_len_dist": {str(k): int(v) for k, v in
                         __import__("collections").Counter(len(v) for v in index.values()).items()},
    }
    return {i: index[i] for i in range(N)}, stats


def to_id_list(index: dict[int, list[str]], vocab: dict[str, int] | None = None):
    """把字符串 token 转成整数编号；未给 vocab 时按出现顺序新建。返回 (ids (N, maxlen) 右 padding, vocab)。"""
    if vocab is None:
        vocab = {}
        for i in range(len(index)):
            for t in index[i]:
                vocab.setdefault(t, len(vocab))
    L = max(len(v) for v in index.values())
    out = np.zeros((len(index), L), dtype=np.int64)
    for i in range(len(index)):
        for j, t in enumerate(index[i]):
            out[i, j] = vocab[t]
    return out, vocab
