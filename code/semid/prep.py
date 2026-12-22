"""嵌入预处理：居中 + 可选 PCA/白化 + 全局缩放。

PCA 之后把每一维的平均方差缩放到 1，这样不同设置下重建损失的尺度可比。
"""
from __future__ import annotations

import numpy as np


def prep(x: np.ndarray, pca_dim: int = 256, whiten: bool = False):
    x = x.astype(np.float64)
    n, d = x.shape
    mean = x.mean(0)
    xc = x - mean
    if pca_dim > 0:
        k = min(pca_dim, d, n)
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        var = s ** 2 / (n - 1)
        comp = vt[:k]
        y = xc @ comp.T
        explained = float(var[:k].sum() / var.sum())
        if whiten:
            y = y / np.sqrt(var[:k])
    else:
        comp, y, explained = np.eye(d), xc, 1.0
    scale = float(np.sqrt(y.var(0, ddof=1).mean()))
    return (y / scale).astype(np.float32), dict(mean=mean, comp=comp, scale=scale,
                                                whiten=int(bool(whiten)), explained_variance=explained)


def anisotropy(x: np.ndarray, n_sample: int = 2000, seed: int = 0) -> float:
    """平均两两余弦相似度，用来判断嵌入是否过度集中在窄锥里。"""
    rng = np.random.default_rng(seed)
    s = x[rng.choice(len(x), min(n_sample, len(x)), replace=False)]
    s = s / np.linalg.norm(s, axis=1, keepdims=True).clip(1e-9)
    c = s @ s.T
    return float((c.sum() - len(c)) / (len(c) ** 2 - len(c)))
