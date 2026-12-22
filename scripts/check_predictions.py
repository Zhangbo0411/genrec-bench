"""Verify saved rankings and estimate paired uncertainty for a fixed set of models."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from benchmark import ROOT, SNAPSHOT, SFT, RL, load_runs, main_runs

sys.path.insert(0, str(ROOT / "code"))
from recbench.data import load_dataset
from recbench.evaluator import Evaluator


def paired_interval(users, delta, draws=10000, seed=42):
    """Resample whole users. Preserve sample weighting within each bootstrap replicate."""
    _, inverse, counts = np.unique(users, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=delta)
    rng = np.random.default_rng(seed)
    boot = np.empty(draws)
    n = len(counts)
    for start in range(0, draws, 128):
        batch = rng.integers(n, size=(min(128, draws - start), n))
        boot[start:start + len(batch)] = sums[batch].sum(1) / counts[batch].sum(1)
    return {"delta": float(np.mean(delta)), "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs_dir", required=True, type=Path, help="原始运行目录，含 test_topk.npy")
    p.add_argument("--records", type=Path, default=SNAPSHOT, help="对应的完整结果集")
    p.add_argument("--data_dir", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    runs = load_runs(args.records)
    ds = load_dataset(args.data_dir, "official")
    ev, test = Evaluator(ds), ds.test
    scores = {}
    for name, record in runs.items():
        table = np.load(args.runs_dir / name / "test_topk.npy", allow_pickle=False)
        if table.shape != (len(test), 20):
            raise ValueError(f"{name} 的预测矩阵形状不符")
        expected = record["results"]["test"]
        actual = ev.evaluate(test, table)
        for group in ("overall", "overall_user_avg", "validity", "by_item_pop", "by_hist_len",
                      "cold_user", "warm_user", "warm_user_old_item", "new_item", "old_item"):
            if group not in actual and group not in expected:
                continue
            for key, value in actual[group].items():
                ref = expected[group][key]
                if isinstance(value, dict):
                    value, ref = [value[k] for k in value], [ref[k] for k in value]
                np.testing.assert_allclose(value, ref, atol=1e-12, rtol=0, err_msg=f"{name} {group} {key}")
        rank, _, _ = ev.per_sample(np.asarray(test.targets), table)
        hit = (rank >= 0) & (rank < 10)
        scores[name] = {"recall@10": hit.astype(float),
                        "ndcg@10": hit / np.log2(2 + np.maximum(rank, 0))}
    report = {"checked_runs": len(scores), "samples": len(test), "users": len(set(test.users)),
              "resampling_unit": "user", "draws": 10000, "seed": 42, "comparisons": []}
    for _, base in main_runs(runs):
        if base == RL:
            continue
        report["comparisons"].append({
            "model": RL, "reference": base,
            **{key: paired_interval(test.users, scores[RL][key] - scores[base][key],
                                    report["draws"], report["seed"]) for key in scores[SFT]}
        })
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
