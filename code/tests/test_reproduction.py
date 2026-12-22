"""Offline regression checks for the published benchmark and training entry points."""
import contextlib
import hashlib
import importlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark import SNAPSHOT, load_runs, main_runs, select_widths
from check_predictions import paired_interval
from collect_results import main as collect
from minionerec.data import build_examples
from prepare_data import ensure_file
from recbench.cost import measure_inference
from reproduce import MODULES, command
from sasrec.model import build_train_windows
from sasrec.train import main as train
from tests.test_sasrec import make_tiny_official


class TestReproduction(unittest.TestCase):
    def test_width_uses_only_validation(self):
        runs = load_runs(SNAPSHOT)
        expected = {"SASRec": (256, "r5k_scale_sas_d256_s42"), "TIGER": (128, "r5k_tiger_off_s42")}
        self.assertEqual(select_widths(runs), expected)
        for run in runs.values():
            del run["results"]["test"]
        self.assertEqual(select_widths(runs), expected)

    def test_recorded_commands_parse(self):
        runs = load_runs(SNAPSHOT)
        self.assertEqual(len(runs), 23)
        for name, record in runs.items():
            with self.subTest(name=name):
                cmd = command(name, record, Path("runs"), Path("weights"))
                module = MODULES[record["model"]]
                parsed = importlib.import_module(module).parse_args(cmd[cmd.index(module) + 1:])
                for key, val in record["args"].items():
                    self.assertEqual(getattr(parsed, key), val)
                if module == "minionerec.rl":
                    self.assertEqual((parsed.align_ratio, parsed.skip_zero_adv, parsed.kl_cap), (0, 0, 0))
                    self.assertIn("--nproc_per_node=8", cmd)
                    self.assertIn(record["sft_run"], runs)
                    ckpt = "best_merged.pt" if parsed.lora_rank else "best.pt"
                    self.assertEqual(Path(parsed.sft_ckpt).name, ckpt)

    def test_cpu_to_report(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            root = Path(d)
            make_tiny_official(str(root))
            runs = root / "runs"
            train(["--data_dir", d, "--out", str(runs / "sasrec"), "--split", "official",
                   "--dim", "8", "--epochs", "1", "--latency_iters", "1", "--device", "cpu"])
            collect(["--runs_dir", str(runs)])
            summary = (runs / "report/summary.csv").read_text().splitlines()
            self.assertEqual(len(summary), 2)
            self.assertTrue(summary[1].startswith("sasrec,"))
            self.assertIn("infer_b1_p95_ms", summary[0])

    def test_empty_input_preserves_report(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            target = Path(d, "summary.csv")
            target.write_text("original")
            with self.assertRaises(SystemExit):
                collect(["--runs_dir", d, "--out", d])
            self.assertEqual(target.read_text(), "original")

    def test_windows_preserve_cross_chunk_history(self):
        seqs = {0: [1, 2, 3, 4, 5, 6], 1: [4, 3]}
        x, y = build_train_windows(seqs, 3)
        hist, tgt = build_examples(seqs, None, 3)
        self.assertEqual([row[row > 0].tolist() for row in x], hist)
        self.assertEqual(y.tolist(), tgt)

    def test_tiny_timing_uses_actual_batch(self):
        stats = measure_inference(lambda x: x, [[1], [2]], n_iter=1, n_warmup=0)
        self.assertEqual(stats["infer_batch_size"], 2)
        self.assertIn("infer_b2_samples_per_sec", stats)

    def test_bootstrap_clusters_whole_users(self):
        # Both users have a mean of zero. Row resampling would introduce variance.
        ci = paired_interval([0, 0, 1], np.array([-1., 1., 0.]), draws=500)
        self.assertEqual(ci["ci95"], [0., 0.])

    def test_offline_validation_preserves_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d, "input")
            target.write_bytes(b"local")
            ensure_file(target, "", hashlib.sha256(b"local").hexdigest(), offline=True)
            with self.assertRaises(ValueError):
                ensure_file(target, "", "bad", offline=True)
            self.assertEqual(target.read_bytes(), b"local")

    def test_primary_result_table(self):
        runs = load_runs(SNAPSHOT)
        self.assertEqual([round(runs[name]["results"]["test"]["overall"]["ndcg@10"], 4)
                          for _, name in main_runs(runs)], [0.1080, 0.0964, 0.1061, 0.1131])


if __name__ == "__main__":
    unittest.main()
