"""Replay configurations from the published snapshot, one run at a time."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from benchmark import ROOT, SNAPSHOT, load_runs, main_runs

MODULES = {"SASRec": "sasrec.train", "TIGER": "tiger.train",
           "MiniOneRec": "minionerec.train", "MiniOneRec-RL": "minionerec.rl"}


def command(name, record, output, qwen_dir, rl_cards=None, device=None):
    module = MODULES[record["model"]]
    argv = [sys.executable, "-m"]
    if module == "minionerec.rl":
        cards = rl_cards if rl_cards is not None else record["cost"]["n_cards"]
        if cards < 1 or record["args"]["prompts_per_step"] % cards:
            raise ValueError("RL 卡数必须是每步 prompt 数的正因数")
        if cards > 1:
            argv += ["torch.distributed.run", "--standalone", f"--nproc_per_node={cards}", "-m"]
    argv += [module, "--data_dir", str(ROOT / "data"), "--out", str(output / name)]
    if module != "sasrec.train":
        argv += ["--semid_dir", str(ROOT / "artifacts/semid_official")]
    if module.startswith("minionerec."):
        argv += ["--model_dir", str(qwen_dir)]
    if module == "minionerec.rl":
        argv += ["--sft_ckpt", str(output / record["sft_run"] / record["sft_file"])]
    params = record["args"].copy()
    if device:
        params["device"] = device
    for key, value in params.items():
        if value is None or value is False:
            continue
        argv.append("--" + key)
        if value is not True:
            argv.append(str(value))
    return argv


def main():
    runs = load_runs(SNAPSHOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", nargs="?", choices=sorted(runs))
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--rl-cards", type=int)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.run:
        print("主表运行顺序")
        for label, name in main_runs(runs):
            print(f"{label:24s} {name}")
        print("全部配置可通过 --help 查看")
        return
    record = runs[args.run]
    out = args.out.resolve()
    qwen = Path(os.environ.get("QWEN_DIR") or "Qwen2.5-0.5B").resolve()
    try:
        argv = command(args.run, record, out, qwen, args.rl_cards, args.device)
    except ValueError as exc:
        p.error(str(exc))
    print(shlex.join(argv), flush=True)
    if args.dry_run:
        return
    if (out / args.run).exists():
        p.error("输出目录已存在，请用 --out 指定新的运行根目录。")
    if "--model_dir" in argv and not (qwen / "config.json").is_file():
        p.error("请设置 QWEN_DIR 指向 Qwen2.5-0.5B 权重目录。")
    if "--sft_ckpt" in argv and not Path(argv[argv.index("--sft_ckpt") + 1]).is_file():
        p.error(f"缺少 SFT 检查点，请先运行 {record['sft_run']}。")
    subprocess.run(argv, cwd=ROOT / "code", check=True)


if __name__ == "__main__":
    main()
