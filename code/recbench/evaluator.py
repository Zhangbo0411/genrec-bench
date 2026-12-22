"""统一评测器：所有模型都把每个样本的 top-K 商品编号交给这里算指标。

- 全目录候选，不采样负例，生成模型使用约束束搜索；单目标下 Recall@K = HR@K，NDCG@K = 1/log2(rank+2)。
- 分层：目标商品按训练集热度（头部/腰部/长尾/新商品），用户按历史长度。
- 时间切分额外给出：新商品 / 老商品、训练未见用户 / 训练已见用户，以及按用户等权的总体指标。
- 生成有效性：无效编号率、列表内重复率（打分式模型恒为 0，生成式模型用来检查约束解码）。
"""
from __future__ import annotations

import numpy as np

from .data import Dataset, EvalSamples

HIST_BINS = [(0, 0, "0"), (1, 4, "1-4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 10**9, "20+")]


class Evaluator:
    def __init__(self, ds: Dataset, ks=(5, 10, 20), head_frac=0.2, torso_frac=0.3):
        self.ks = tuple(sorted(ks))
        self.n_items = ds.n_items
        self.item_group, self.pop_info = self._popularity_groups(ds.item_train_count, head_frac, torso_frac)

    @staticmethod
    def _popularity_groups(cnt, head_frac, torso_frac):
        """训练集出现过的商品按热度降序排列：前 head_frac 为头部，其后 torso_frac 为腰部，其余为长尾。
        训练集未出现的商品记为 new。返回每个商品的分组编号：0 head / 1 torso / 2 tail / 3 new。"""
        group = np.full(len(cnt), 3, dtype=np.int8)
        seen = np.where(cnt[1:] > 0)[0] + 1
        order = seen[np.argsort(-cnt[seen], kind="stable")]
        n = len(order)
        n_head = int(round(n * head_frac))
        n_torso = int(round(n * torso_frac))
        group[order[:n_head]] = 0
        group[order[n_head:n_head + n_torso]] = 1
        group[order[n_head + n_torso:]] = 2
        total = cnt[1:].sum()
        info = {
            "head_items": n_head, "torso_items": n_torso, "tail_items": n - n_head - n_torso,
            "head_min_count": int(cnt[order[n_head - 1]]) if n_head else None,
            "torso_min_count": int(cnt[order[n_head + n_torso - 1]]) if n_torso else None,
            "head_inter_share": float(cnt[order[:n_head]].sum() / total) if total else 0.0,
            "torso_inter_share": float(cnt[order[n_head:n_head + n_torso]].sum() / total) if total else 0.0,
        }
        return group, info

    # ------------------------------------------------------------------
    def per_sample(self, targets: np.ndarray, topk: np.ndarray):
        """返回 rank（0 起；未进 top-K 为 -1）、无效数、重复数。"""
        kmax = min(self.ks[-1], self.n_items)      # 商品总数不足 K 时（仅小样本测试会出现）按全库截断
        assert topk.ndim == 2 and topk.shape[1] >= kmax, f"topk 至少要有 {kmax} 列，实际 {topk.shape}"
        top = topk[:, :kmax]
        hit = top == targets[:, None]
        rank = np.where(hit.any(1), hit.argmax(1), -1)
        invalid = ((top < 1) | (top > self.n_items)).sum(1)
        srt = np.sort(top, axis=1)
        dup = (srt[:, 1:] == srt[:, :-1]).sum(1)
        return rank, invalid, dup

    def _metrics(self, rank: np.ndarray, weights: np.ndarray | None = None):
        out = {"n": int(len(rank))}
        if len(rank) == 0:
            return out
        w = np.ones(len(rank)) if weights is None else weights
        w = w / w.sum()
        for k in self.ks:
            h = (rank >= 0) & (rank < k)
            out[f"recall@{k}"] = float((h * w).sum())
            out[f"ndcg@{k}"] = float((np.where(h, 1.0 / np.log2(np.maximum(rank, 0) + 2), 0.0) * w).sum())
        return out

    def evaluate(self, samples: EvalSamples, topk: np.ndarray) -> dict:
        targets = np.asarray(samples.targets)
        rank, invalid, dup = self.per_sample(targets, np.asarray(topk))
        kmax = min(self.ks[-1], self.n_items)
        res = {"overall": self._metrics(rank)}

        # 按用户等权（时间切分下一个用户可能有很多条测试交互）
        users = np.asarray(samples.users)
        _, inv, cnt = np.unique(users, return_inverse=True, return_counts=True)
        res["overall_user_avg"] = self._metrics(rank, weights=1.0 / cnt[inv])

        g = self.item_group[targets]
        res["by_item_pop"] = {name: self._metrics(rank[g == i])
                              for i, name in enumerate(["head", "torso", "tail", "new"]) if (g == i).any()}
        hl = np.array([len(h) for h in samples.histories])
        res["by_hist_len"] = {name: self._metrics(rank[(hl >= lo) & (hl <= hi)])
                              for lo, hi, name in HIST_BINS if ((hl >= lo) & (hl <= hi)).any()}
        new = np.asarray(samples.target_is_new, dtype=bool)
        cold = np.asarray(samples.user_is_cold, dtype=bool)
        if new.any():
            res["new_item"] = self._metrics(rank[new])
            res["old_item"] = self._metrics(rank[~new])
        if cold.any():
            res["cold_user"] = self._metrics(rank[cold])
            res["warm_user"] = self._metrics(rank[~cold])
            res["warm_user_old_item"] = self._metrics(rank[~cold & ~new])
        res["validity"] = {
            "invalid_rate": float(invalid.sum() / (len(rank) * kmax)),
            "dup_rate": float(dup.sum() / (len(rank) * kmax)),
        }
        return res


def format_line(res: dict, ks=(5, 10, 20)) -> str:
    ks = [k for k in ks if f"recall@{k}" in res["overall"]]
    o = res["overall"]
    return " ".join(f"R@{k}={o[f'recall@{k}']:.4f} N@{k}={o[f'ndcg@{k}']:.4f}" for k in ks)
