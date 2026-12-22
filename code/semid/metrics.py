"""语义 ID 的质量指标。

不依赖 sklearn（目标镜像里没有），NMI 用与 sklearn 默认口径一致的平均法自行实现。
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np


def purity(clusters, labels) -> float:
    by = defaultdict(Counter)
    for c, l in zip(clusters, labels):
        by[c][l] += 1
    return sum(max(v.values()) for v in by.values()) / len(clusters)


def _entropy(counts) -> float:
    p = np.asarray(list(counts), dtype=np.float64)
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def nmi(clusters, labels) -> float:
    """归一化互信息，算术平均归一化（与 sklearn 的 normalized_mutual_info_score 一致）。"""
    pairs = Counter(zip(clusters, labels))
    cu = Counter(clusters)
    cl = Counter(labels)
    n = len(clusters)
    mi = 0.0
    for (a, b), c in pairs.items():
        mi += c / n * np.log((c / n) / ((cu[a] / n) * (cl[b] / n)))
    denom = (_entropy(cu.values()) + _entropy(cl.values())) / 2
    return float(mi / denom) if denom > 0 else 0.0


def level_stats(codes: np.ndarray):
    out = []
    L = codes.shape[1]
    for l in range(L):
        c = np.asarray(sorted(Counter(codes[:, l].tolist()).values()), dtype=np.float64)
        p = c / c.sum()
        out.append({"level": l, "used_codes": int(len(c)),
                    "perplexity": float(np.exp(-(p * np.log(p)).sum())),
                    "max_share": float(p.max())})
    return out


def category_consistency(codes: np.ndarray, categories, max_levels=None):
    """前缀与类目路径的一致性：同一前缀的商品是否落在同一类目下。"""
    L = codes.shape[1] if max_levels is None else min(codes.shape[1], max_levels)
    N = len(codes)
    res = {}
    labels = {}
    for depth, name in [(2, "platform(depth2)"), (3, "path(depth3)"), (99, "path(full)")]:
        labels[name] = [" > ".join(c[:depth]) or "NA" for c in categories]
    for p in range(1, L + 1):
        pref = [tuple(r[:p]) for r in codes.tolist()]
        for name, lab in labels.items():
            base = Counter(lab).most_common(1)[0][1] / N
            res[f"prefix{p}_vs_{name}"] = {"purity": purity(pref, lab), "nmi": nmi(pref, lab),
                                           "majority_baseline": base}
    return res


def same_title_groups(codes: np.ndarray, titles):
    """同标题（不同 parent_asin，如不同平台版本）的商品是否得到相同前缀、并被后缀区分开。"""
    groups = defaultdict(list)
    for i, t in enumerate(titles):
        t = (t or "").strip().lower()
        if t:
            groups[t].append(i)
    groups = [g for g in groups.values() if len(g) > 1]
    if not groups:
        return {"n_groups": 0}
    same_full = sum(1 for g in groups if len({tuple(codes[i]) for i in g}) == 1) / len(groups)
    same_prefix = sum(1 for g in groups if len({tuple(codes[i][:1]) for i in g}) == 1) / len(groups)
    return {"n_groups": len(groups), "n_items": sum(len(g) for g in groups),
            "identical_full_codes_rate": same_full, "same_first_token_rate": same_prefix}


def report(codes: np.ndarray, categories, titles) -> dict:
    N = len(codes)
    base = [tuple(r) for r in codes.tolist()]
    uniq = len(set(base))
    cnt = Counter(base)
    m = {
        "n_items": N,
        "levels": int(codes.shape[1]),
        "unique_full_sid": uniq,
        "collision_rate_before_suffix": (N - uniq) / N,
        "max_collision_group": max(cnt.values()),
        "unique_prefix": {f"L{p}": len({b[:p] for b in base}) for p in range(1, codes.shape[1] + 1)},
        "level": level_stats(codes),
        "category": category_consistency(codes, categories),
        "same_title": same_title_groups(codes, titles),
    }
    return m
