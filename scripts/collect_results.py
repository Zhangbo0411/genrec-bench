"""Aggregate any completed runs. No weights or plotting dependencies required."""
import argparse
import csv
from pathlib import Path

from benchmark import ROOT, SNAPSHOT, load_runs, main_runs


def variant(args):
    if "dim" in args or "d_model" in args:
        width = args.get("dim", args.get("d_model"))
        return f"d{width} / h{args['n_heads']} / B{args['batch_size']}"
    if args.get("lora_rank"):
        layers = "".join(x.split("_")[0] for x in args["lora_targets"].split(","))
        sid = "训练" if args.get("lora_train_sid") else "冻结"
        return f"LoRA r{args['lora_rank']} {layers} / SID {sid}"
    if args.get("freeze_mode") == "sid+last":
        return f"末 {args['freeze_last']} 层 + SID"
    if args.get("align_tasks") == "title2sid,sid2title":
        return "去 seq2title"
    return args.get("freeze_mode") if args.get("freeze_mode") not in (None, "none") else "全参数"


def row_of(name, record, runs):
    a, c = record["args"], record["cost"]
    model = record["model"]
    rl = model == "MiniOneRec-RL"
    sft = record.get("sft_run") or Path(a.get("sft_ckpt", "")).parent.name
    stage = "SFT+RL" if rl else ("SFT" if model == "MiniOneRec" else "监督训练")
    desc = variant(a)
    if rl and sft in runs and variant(runs[sft]["args"]) == "去 seq2title":
        desc += " / SFT 去 seq2title"
    tp = c.get("trainable_params", c["params"])
    bs = c.get("infer_batch_size")
    row = dict(run=name, model="MiniOneRec" if rl else model, stage=stage, variant=desc,
               trainable_params=tp, params=c["params"], trainable_frac=tp / c["params"],
               best_epoch=None if rl else c.get("best_epoch"), best_step=c.get("best_step"),
               train_card_hours=c["train_card_hours"],
               total_train_card_hours=c.get("total_train_card_hours") if rl else c["train_card_hours"],
               infer_samples_per_sec=c.get(f"infer_b{bs}_samples_per_sec"))
    for key in ("n_cards", "train_sec", "wall_sec", "wall_card_hours", "peak_mem_mb",
                "infer_b1_p50_ms", "infer_b1_p95_ms", "infer_batch_size"):
        row[key] = c.get(key)
    for key in ("align_tasks", "align_ratio", "split", "max_len", "seed", "lr", "batch_size",
                "grad_accum", "epochs", "freeze_mode", "freeze_last", "lora_rank", "lora_train_sid",
                "n_heads", "group", "prompts_per_step", "reward", "kl_cap", "skip_zero_adv",
                "latency_iters", "device"):
        row[key] = a.get(key)
    for split, metrics in record["results"].items():
        for key, value in metrics["overall"].items():
            row[f"{split}_{key}"] = value
        for group in ("overall_user_avg", "by_item_pop", "by_hist_len", "cold_user",
                      "warm_user", "warm_user_old_item", "validity"):
            for key, value in metrics.get(group, {}).items():
                if isinstance(value, dict):
                    for metric in ("n", "ndcg@10", "recall@10"):
                        row[f"{split}_{group}_{key}_{metric}"] = value.get(metric)
                elif key in ("ndcg@10", "recall@10", "invalid_rate", "dup_rate"):
                    row[f"{split}_{group}_{key}"] = value
    return row


def fmt(v, digits=4):
    return "—" if v is None else f"{v:.{digits}f}"


def markdown(rows, selected):
    lines = [f"# 离线评测汇总（{len(rows)} 次运行）", "",
             "R 为 Recall，N 为 NDCG。主指标按测试样本平均，用户等权列先在用户内取平均。",
             "训练卡时只计算训练循环。RL 的累计卡时包含前置 SFT，最优步为 0 表示回退到起点。", ""]
    if selected:
        lines += ["## 主表", "", "宽度按验证集 N@10 选择，MiniOneRec 使用全参数配置。",
                  "完整配置与曲线见 [snapshot](snapshot/)，宽度扫描见 [capacity.md](capacity.md)。", "",
                  "| 配置 | valid N@10 | test R@10 | test N@10 | 用户等权 N@10 | 累计训练卡时 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for label, name in selected:
            r = rows[name]
            lines.append(f"| {label} | {r['valid_ndcg@10']:.4f} | {r['test_recall@10']:.4f} | "
                         f"{r['test_ndcg@10']:.4f} | {r['test_overall_user_avg_ndcg@10']:.4f} | "
                         f"{r['total_train_card_hours']:.5f} |")
        lines += [""]
    lines += ["## 运行明细", "", "B 为训练批量，h 为注意力头数。每行卡时仅计该阶段。", "",
              "| 运行 | 阶段 | 配置 | 可训练参数 | 最优轮或步 | 卡时 | test R@10 | test N@10 |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for name, r in rows.items():
        best = r["best_step"] if r["best_step"] is not None else r["best_epoch"]
        lines.append(f"| {name} | {r['stage']} | {r['variant']} | {r['trainable_params']:,} | "
                     f"{best} | {r['train_card_hours']:.5f} | {fmt(r.get('test_recall@10'))} | "
                     f"{fmt(r.get('test_ndcg@10'))} |")
    lines += ["", "## 测试分群 NDCG@10", "",
              "| 运行 | 头部 | 腰部 | 长尾 | 新商品 | 历史 1–4 | 5–9 | 10–19 | 冷用户 | 暖用户 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups = ["by_item_pop_" + x for x in ("head", "torso", "tail", "new")]
    groups += ["by_hist_len_" + x for x in ("1-4", "5-9", "10-19")] + ["cold_user", "warm_user"]
    for name, r in rows.items():
        cells = [fmt(r.get(f"test_{g}_ndcg@10")) for g in groups]
        lines.append("| " + " | ".join([name] + cells) + " |")
    lines += ["", "## 推理与资源", "",
              "延迟按单请求测量，含取回 Top-K。吞吐使用表内批量，批量不同的行不作等条件比较。",
              "峰值为包括训练在内的进程显存分配峰值。墙钟时间为本阶段读数，包含训练、评测与测速。", "",
              "| 运行 | 训练卡数 | 墙钟秒 | P50 ms | P95 ms | 测量次数 | 推理批量 | 样本/秒 | 峰值 MiB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in rows.items():
        lines.append(f"| {name} | {r['n_cards']} | {fmt(r['wall_sec'], 1)} | "
                     f"{fmt(r['infer_b1_p50_ms'], 2)} | {fmt(r['infer_b1_p95_ms'], 2)} | "
                     f"{r['latency_iters']} | {r['infer_batch_size']} | "
                     f"{fmt(r['infer_samples_per_sec'], 1)} | {fmt(r['peak_mem_mb'], 1)} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs_dir", type=Path, default=SNAPSHOT)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    published = args.runs_dir.resolve() == SNAPSHOT.resolve()
    out = args.out or (ROOT / "results" if published else args.runs_dir / "report")
    try:
        runs = load_runs(args.runs_dir)
    except ValueError as exc:
        p.error(str(exc))
    if not published and out.resolve() == (ROOT / "results").resolve():
        p.error("请将新实验汇总到单独目录，避免覆盖发布结果。")
    rows = {name: row_of(name, r, runs) for name, r in runs.items()}
    report = markdown(rows, main_runs(runs) if published else [])
    keys = list(dict.fromkeys(k for row in rows.values() for k in row))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows.values())
    (out / "summary.md").write_text(report, encoding="utf-8")
    print(f"写入 {out}/summary.csv 和 summary.md，共 {len(rows)} 次运行")


if __name__ == "__main__":
    main()
