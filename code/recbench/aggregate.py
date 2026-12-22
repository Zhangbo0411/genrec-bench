"""汇总多个运行的 results.json：按（模型, 切分, 配置）分组，报告多种子的均值 ± 标准差。

用法：
  python -m recbench.aggregate --runs_dir runs \
      --pattern 'sasrec_lo_s*' 'sasrec_ts_s*' --out summary_sasrec.md [--quality 0.03]

--quality：达标阈值（valid NDCG@10），从 log.jsonl 里找第一次达到该值时的累计训练秒数，换算成"达标卡时"。
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
from collections import defaultdict

import numpy as np

KS = (5, 10, 20)


def load_run(d):
    p = os.path.join(d, "results.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    r["_name"] = os.path.basename(d)
    r["_curve"] = []
    lp = os.path.join(d, "log.jsonl")
    if os.path.exists(lp):
        for line in open(lp):
            e = json.loads(line)
            if e.get("event") == "epoch" and "valid" in e:
                r["_curve"].append((e["epoch"], e.get("cum_train_sec"), e["valid"]["ndcg@10"]))
    return r


def group_key(r):
    # 去掉任务名末尾的种子后缀，其余相同的视为同一配置
    return re.sub(r"_s\d+$", "", r["_name"])


def ms(vals, fmt="{:.4f}"):
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if len(v) == 0:
        return "-"
    if len(v) == 1:
        return fmt.format(v[0])
    return (fmt + " ± " + fmt).format(v.mean(), v.std(ddof=1))


def time_to_quality(r, thr):
    for ep, cum, nd in r["_curve"]:
        if nd >= thr:
            return cum
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--pattern", nargs="+", default=["*"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--quality", type=float, default=0.03)
    a = ap.parse_args(argv)

    runs = []
    for n in sorted(os.listdir(a.runs_dir)):
        if any(fnmatch.fnmatch(n, p) for p in a.pattern):
            r = load_run(os.path.join(a.runs_dir, n))
            if r is not None:
                runs.append(r)
    groups = defaultdict(list)
    for r in runs:
        groups[group_key(r)].append(r)

    L = []
    L.append(f"# 结果汇总（{len(runs)} 个运行）\n")
    L.append("数值为多种子均值 ± 样本标准差；全库排序，未屏蔽历史商品（除非配置名含 mask）。\n")

    for part in ("test", "valid"):
        L.append(f"## 总体（{part}）\n")
        hdr = "| 配置 | 种子数 | " + " | ".join(f"R@{k} | N@{k}" for k in KS) + " |"
        L.append(hdr)
        L.append("|" + "---|" * (2 + 2 * len(KS)))
        for g, rs in groups.items():
            cells = []
            for k in KS:
                cells.append(ms([r["results"][part]["overall"][f"recall@{k}"] for r in rs]))
                cells.append(ms([r["results"][part]["overall"][f"ndcg@{k}"] for r in rs]))
            L.append(f"| {g} | {len(rs)} | " + " | ".join(cells) + " |")
        L.append("")

    L.append("## 分层（test，R@10）\n")
    for g, rs in groups.items():
        t0 = rs[0]["results"]["test"]
        L.append(f"**{g}**\n")
        L.append("| 分组 | 样本数 | R@10 | N@10 |")
        L.append("|---|---|---|---|")
        rows = []
        for sec in ("by_item_pop", "by_hist_len"):
            for name in t0[sec]:
                rows.append((f"{sec.replace('by_', '')}={name}", lambda r, s=sec, n=name: r["results"]["test"][s][n]))
        for name in ("overall_user_avg", "new_item", "old_item", "cold_user", "warm_user", "warm_user_old_item"):
            if name in t0:
                rows.append((name, lambda r, n=name: r["results"]["test"][n]))
        for label, get in rows:
            L.append(f"| {label} | {get(rs[0])['n']} | {ms([get(r)['recall@10'] for r in rs])} | "
                     f"{ms([get(r)['ndcg@10'] for r in rs])} |")
        L.append("")

    L.append(f"## 成本（单卡，达标阈值 valid NDCG@10 ≥ {a.quality}）\n")
    L.append("| 配置 | 参数量 | best epoch | 训练秒 | 训练卡时 | 达标秒 | 峰值显存 MB | b=1 p50 ms | b=1 p95 ms | 样本/秒（实测批） |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for g, rs in groups.items():
        c = [r["cost"] for r in rs]
        # 各模型的推理批大小不同（生成式模型的批还要乘束宽），按 cost 里记录的 infer_batch_size 取对应列
        def thr(x):
            b = x.get("infer_batch_size", 256)
            return x.get(f"infer_b{b}_samples_per_sec")
        bs = c[0].get("infer_batch_size", 256)
        L.append("| " + " | ".join([
            g, f"{c[0]['params']:,}",
            ms([x["best_epoch"] for x in c], "{:.1f}"),
            ms([x["train_sec"] for x in c], "{:.1f}"),
            ms([x.get("train_card_hours") for x in c], "{:.4f}"),
            ms([time_to_quality(r, a.quality) for r in rs], "{:.1f}"),
            ms([x.get("peak_mem_mb") for x in c], "{:.0f}"),
            ms([x.get("infer_b1_p50_ms") for x in c], "{:.3f}"),
            ms([x.get("infer_b1_p95_ms") for x in c], "{:.3f}"),
            ms([thr(x) for x in c], "{:.0f}") + f"（批 {bs}）",
        ]) + " |")
    L.append("")
    L.append("运行列表：" + ", ".join(r["_name"] for r in runs))

    text = "\n".join(L)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
