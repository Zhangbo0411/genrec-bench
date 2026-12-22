"""Rebuild all eight SVGs from the experiment snapshot, without models or data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark import ROOT, SNAPSHOT, SWEEPS, PAIRS, RL, load_runs, main_runs, select_widths

C = ["#2258A5", "#CB612A", "#04847D", "#7544AB", "#AD4268", "#6B7E26"]
TEXT = "#182F45"
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c4ceda", "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 12,
    "svg.fonttype": "none", "svg.hashsalt": "recbench",
})


def save(fig, path):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="x" if path.name.startswith("fig1_") else "y", color="#e3eaf0", lw=0.8)
    fig.tight_layout(pad=1.5, rect=(0, 0.12, 1, 1) if path.name.startswith("fig4_") else None)
    fig.savefig(path, format="svg", metadata={"Date": None})
    # Matplotlib emits trailing spaces in multiline SVG paths.
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def overall(runs, name, split="test", metric="ndcg@10"):
    return runs[name]["results"][split]["overall"][metric]


def fig_main(runs, out):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    systems = main_runs(runs)
    y = np.arange(len(systems))
    for i, (metric, label) in enumerate([("recall@10", "Recall@10"), ("ndcg@10", "NDCG@10")]):
        vals = [overall(runs, n, metric=metric) for _, n in systems]
        bars = ax.barh(y + (i - 0.5) * 0.35, vals, height=0.3, label=label, color=C[i])
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=8)
    ax.set_yticks(y, [label for label, _ in systems])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.19 * max(overall(runs, n, metric="recall@10") for _, n in systems))
    ax.set_title(f"Test set  /  {runs[RL]['data']['n_test']:,} predictions")
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    save(fig, out)


def fig_capacity(runs, out):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    pairs = sorted(PAIRS[:5], key=lambda pair: runs[pair[1]]["cost"]["trainable_params"])
    for i, (label, sft, rl) in enumerate(pairs):
        c = runs[sft]["cost"]
        share = 100 * c["trainable_params"] / c["params"]
        y = [overall(runs, n) for n in (sft, rl)]
        ax.plot([i, i], y, color="#9aabba", lw=2)
        for j, offset in enumerate([-0.04, 0.04]):
            ax.scatter(i + offset, y[j], s=48, color=C[2 + j],
                       label=["SFT", "SFT + RL"][j] if not i else None, zorder=3)
        ax.text(i, max(y) + 0.0007, f"{y[1] - y[0]:+.4f}", ha="center")
        ax.text(i, 0.100, f"{share:.2f}%", color="#546779", ha="center")
    ax.set_xticks(range(len(pairs)), [p[0] for p in pairs])
    ax.set(xlim=(-0.5, 4.5), ylim=(0.0994, 0.116), ylabel="Test NDCG@10")
    ax.set_title("Trainable share and change after RL")
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    save(fig, out)


def fig_rl(runs, logs, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), sharey=True)
    for i, (label, _, name) in enumerate(PAIRS):
        ax = axes[int(runs[name]["cost"]["best_step"] == 0)]
        vals = [(e["step"], e["valid"]["ndcg@10"]) for e in logs[name] if "valid" in e]
        steps, scores = zip(*vals)
        ax.plot(steps, scores, marker="o", label=label, color=C[i])
        ax.set_xticks(steps)
    for ax, title in zip(axes, ["Selected an RL checkpoint", "Retained the SFT checkpoint"]):
        ax.set_title(title)
        ax.set_xlabel("RL step")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), frameon=False, fontsize=8, ncol=2)
    axes[0].set_ylabel("Validation NDCG@10")
    save(fig, out)


def fig_strata(runs, out):
    panels = [("Item popularity", "by_item_pop", ["head", "torso", "tail", "new"]),
              ("History length", "by_hist_len", ["1-4", "5-9", "10-19"]),
              ("User type", "", ["cold_user", "warm_user"])]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True, width_ratios=[4, 3, 2])
    for ax, (title, group, keys) in zip(axes, panels):
        for i, (label, name) in enumerate(main_runs(runs)):
            result = runs[name]["results"]["test"]
            data = result[group] if group else result
            vals = [data[k]["ndcg@10"] for k in keys]
            ax.bar(np.arange(len(keys)) + (i - 1.5) * 0.2, vals, color=C[i], width=0.18, label=label)
        ax.set_xticks(range(len(keys)), [k.replace("_user", "") for k in keys])
        ax.set_title(title)
    axes[0].set_ylabel("Test NDCG@10")
    legend = axes[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.34, -0.14),
                            frameon=False, fontsize=8)
    legend.set_in_layout(False)
    save(fig, out)


def fig_widths(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), sharey=True)
    selected = select_widths(runs)
    for ax, (model, sweep) in zip(axes, SWEEPS.items()):
        for i, split in enumerate(["valid", "test"]):
            ax.plot([w for w, _ in sweep], [overall(runs, n, split) for _, n in sweep],
                    color=C[i], marker="o", label=split, ls="--" if i else "-")
        w, run = selected[model]
        ax.scatter(w, overall(runs, run, "valid"), s=95, fc="none", ec=C[0], lw=1.4, zorder=3)
        ax.set_xticks([w for w, _ in sweep])
        ax.set_xlabel("Hidden width")
        ax.set_title(f"{model}  /  validation pick d{w}")
        ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.4))
    axes[0].set_ylabel("NDCG@10")
    save(fig, out)


def fig_curves(logs, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), sharey=True)
    for ax, (model, sweep) in zip(axes, SWEEPS.items()):
        for i, (w, name) in enumerate(sweep):
            vals = [(e["epoch"], e["valid"]["ndcg@10"]) for e in logs[name] if "valid" in e]
            ep, ys = zip(*vals)
            best = np.argmax(ys)
            ax.plot(ep, ys, label=f"d{w}  (ep {ep[best]})", lw=1.6, color=C[i])
            ax.scatter(ep[best], ys[best], s=30, color=C[i])
        ax.set_title(model)
        ax.set_xlabel("Epoch")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), frameon=False, fontsize=8, ncol=2)
    axes[0].set_ylabel("Validation NDCG@10")
    save(fig, out)


def fig_compute(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for i, (label, name) in enumerate(main_runs(runs)):
        c = runs[name]["cost"]
        xs = (c["params"] / 1e6, c.get("total_train_card_hours", c["train_card_hours"]))
        for ax, x in zip(axes, xs):
            y = overall(runs, name)
            ax.scatter(x, y, color=C[i], s=58)
            ax.annotate(label, (x, y), xytext=(8 if i < 2 else -8, 0), ha="left" if i < 2 else "right",
                        va="center", textcoords="offset points", color=C[i], fontsize=8)
    for ax, title, xlabel in zip(axes, ["Model size", "Training cost including SFT"],
                                 ["Parameters (millions, log scale)", "Accelerator-hours (log scale)"]):
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.margins(x=0.1, y=0.17)
    axes[0].set_ylabel("Test NDCG@10")
    save(fig, out)


def fig_dynamics(logs, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    for i in (0, 2):
        label, _, name = PAIRS[i]
        samples = [e for e in logs[name] if e["event"] == "rl_step"]
        for ax, key in zip(axes, ["hit_at_G", "kl"]):
            y = [s[key] for s in samples]
            means = [np.mean(y[max(0, j - 19):j + 1]) for j in range(len(y))]
            ax.plot([s["step"] for s in samples], means, label=label, color=C[i], lw=1.5)
    for ax, title in zip(axes, ["Training hit@16", "KL to reference"]):
        ax.set_title(title + "  /  20 logged points")
        ax.set_xlabel("RL step")
        ax.legend(frameon=False, fontsize=8)
    save(fig, out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs_dir", type=Path, default=SNAPSHOT, help="完整的基准实验记录")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    out = args.out or (ROOT / "figures" if args.runs_dir.resolve() == SNAPSHOT.resolve()
                       else args.runs_dir / "report/figures")
    try:
        runs = load_runs(args.runs_dir)
        select_widths(runs)
        required = {name for sweep in SWEEPS.values() for _, name in sweep}
        required.update(n for _, _, n in PAIRS)
        logs = {}
        for name in sorted(required):
            path = args.runs_dir / name / "log.jsonl"
            logs[name] = [json.loads(line) for line in path.read_text().splitlines()]
            if not any("valid" in e for e in logs[name]):
                raise ValueError(f"{name} 缺少验证日志")
        for _, sft, rl in PAIRS:
            if sft not in runs or rl not in runs:
                raise ValueError(f"缺少成对的 {sft} 和 {rl} 运行记录")
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    out.mkdir(parents=True, exist_ok=True)
    fig_main(runs, out / "fig1_main_results.svg")
    fig_capacity(runs, out / "fig2_capacity.svg")
    fig_rl(runs, logs, out / "fig3_rl_curves.svg")
    fig_strata(runs, out / "fig4_strata.svg")
    fig_widths(runs, out / "fig5_capacity_law.svg")
    fig_curves(logs, out / "fig6_capacity_curves.svg")
    fig_compute(runs, out / "fig7_compute.svg")
    fig_dynamics(logs, out / "fig8_rl_dynamics.svg")
    print(f"已在 {out} 生成 8 张图")


if __name__ == "__main__":
    main()
