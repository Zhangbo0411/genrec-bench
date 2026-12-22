"""Generate the width sweep table and chart from the same validation-based selection."""
import argparse
from pathlib import Path

from benchmark import ROOT, SNAPSHOT, SWEEPS, load_runs, select_widths


def table(runs):
    selected = select_widths(runs)
    lines = ["# 宽度扫描", "",
             "每个模型固定层数、批量、学习率和 dropout。宽度与注意力头数共同变化。"
             "按验证集 NDCG@10 选择配置，测试集仅作描述。", "",
             "| 模型 | 宽度 | 头数 | 参数量 | 种子 | valid N@10 | test N@10 | test R@10 | 最优轮 | 主表 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for model, sweep in SWEEPS.items():
        for width, name in sweep:
            d = runs[name]
            a, c, result = d["args"], d["cost"], d["results"]
            chosen = "✓" if selected[model][1] == name else ""
            lines.append(f"| {model} | {width} | {a['n_heads']} | {c['params']:,} | {a['seed']} | "
                         f"{result['valid']['overall']['ndcg@10']:.4f} | "
                         f"{result['test']['overall']['ndcg@10']:.4f} | "
                         f"{result['test']['overall']['recall@10']:.4f} | {c['best_epoch']} | {chosen} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    from make_figures import fig_widths

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs_dir", type=Path, default=SNAPSHOT)
    p.add_argument("--out", type=Path)
    p.add_argument("--figdir", type=Path)
    a = p.parse_args(argv)
    dest = ROOT if a.runs_dir.resolve() == SNAPSHOT.resolve() else a.runs_dir / "report"
    out, figdir = a.out or dest / "results", a.figdir or dest / "figures"
    try:
        runs = load_runs(a.runs_dir)
        report = table(runs)
    except ValueError as exc:
        p.error(str(exc))
    out.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    fig_widths(runs, figdir / "fig5_capacity_law.svg")
    (out / "capacity.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
