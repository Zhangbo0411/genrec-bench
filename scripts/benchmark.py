"""Shared run identifiers and the validation-only width selection rule."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "results/snapshot"
SWEEPS = {
    "SASRec": [(64, "r5k_sasrec_s42"), (128, "r5k_scale_sas_d128_s42"),
               (256, "r5k_scale_sas_d256_s42"), (512, "r5k_scale_sas_d512_s42")],
    "TIGER": [(128, "r5k_tiger_off_s42"), (192, "r5k_scale_tig_d192_s42"),
              (256, "r5k_scale_tig_d256_s42"), (384, "r5k_scale_tig_d384_s42")],
}
SFT = "r5k_mor_off_s42"
RL = "r5k_morrl_off_s42"
PAIRS = [
    ("Full", SFT, RL),
    ("Last 12 layers", "r5k_mor_frz_l12_s42", "r5k_morrl_frz_l12_s42"),
    ("Last 4 layers", "r5k_mor_frz_l4_s42", "r5k_morrl_frz_l4_s42"),
    ("LoRA r8 q/v", "r5k_mor_lora_sid_s42", "r5k_morrl_lora_sid_s42v3"),
    ("LoRA r32 qkvo", "r5k_mor_lora_r32qkvo_s42", "r5k_morrl_lora_r32qkvo_s42v3"),
    ("No seq2title", "r5k_mor_tasktitle_s42", "r5k_morrl_tasktitle_s42"),
]


def load_runs(directory):
    runs = {}
    for path in sorted(Path(directory).glob("*/results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "results" in data and {"valid", "test"} <= data["results"].keys():
            runs[path.parent.name] = data
    if not runs:
        raise ValueError(f"{directory} 下没有可汇总的 */results.json，未写入文件。")
    return runs


def select_widths(runs):
    selected = {}
    for model, sweep in SWEEPS.items():
        missing = [name for _, name in sweep if name not in runs]
        if missing:
            raise ValueError("缺少扫描记录 " + ", ".join(missing))
        # Sweep order breaks exact ties in favor of the smaller width.
        selected[model] = max(sweep, key=lambda p: runs[p[1]]["results"]["valid"]["overall"]["ndcg@10"])
    return selected


def main_runs(runs):
    return [(f"{m} (d{w})", n) for m, (w, n) in select_widths(runs).items()] + [
        ("MiniOneRec SFT", SFT), ("MiniOneRec SFT+RL", RL)]
