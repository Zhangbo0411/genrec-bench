"""统一成本测量：三个模型共用，保证推理延迟的测量口径完全一致。

口径（方案文档"成本"一节）：
- 单卡测量；先预热，再取多次测量的分位数；
- batch=1 的单用户延迟（p50 / p95），代表在线服务；
- 指定批量的吞吐（样本/秒），代表离线批量推理；
- 计时包含把 top-K 结果取回 CPU，等同于服务真正拿到结果的时间。

predict_fn(histories: list[list[int]]) -> np.ndarray[len, K]，由各模型自己实现。
"""
from __future__ import annotations

import time

import numpy as np


def measure_inference(predict_fn, histories, sync=None, batch_sizes=(1, 256),
                      n_warmup=20, n_iter=200, seed=0, batch_size=256):
    """batch_sizes 是测量点；batch_size 是各模型自己的实际推理批大小（决定吞吐的口径）。"""
    rng = np.random.default_rng(seed)
    out = {}
    n = len(histories)
    if n == 0 or n_iter < 1 or any(bs < 1 for bs in batch_sizes):
        raise ValueError("测速需要非空历史、正批量和正迭代次数")
    for bs_eff in dict.fromkeys(min(bs, n) for bs in batch_sizes):
        # 预热
        for _ in range(n_warmup):
            idx = rng.integers(0, n, size=bs_eff)
            predict_fn([histories[i] for i in idx])
        if sync:
            sync()
        times = []
        iters = n_iter if bs_eff == 1 else max(n_iter // 10, 10)
        for _ in range(iters):
            idx = rng.integers(0, n, size=bs_eff)
            batch = [histories[i] for i in idx]
            t = time.perf_counter()
            predict_fn(batch)
            if sync:
                sync()
            times.append(time.perf_counter() - t)
        times = np.asarray(times)
        if bs_eff == 1:
            out["infer_b1_p50_ms"] = round(float(np.percentile(times, 50) * 1000), 4)
            out["infer_b1_p95_ms"] = round(float(np.percentile(times, 95) * 1000), 4)
        else:
            out[f"infer_b{bs_eff}_samples_per_sec"] = round(float(bs_eff / np.median(times)), 1)
    out["infer_batch_size"] = int(min(n, batch_size))
    return out


def card_hours(wall_sec: float, n_cards: int) -> float:
    return round(wall_sec * n_cards / 3600, 5)
