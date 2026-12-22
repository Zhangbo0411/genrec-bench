"""本地验收测试：数据口径、评测器数值、模型性质、训练脚本端到端。

运行： python -m unittest discover -s code/tests -t code -v
"""
import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recbench.data import Dataset, EvalSamples, load_dataset  # noqa: E402
from recbench.evaluator import Evaluator  # noqa: E402
from sasrec.model import SASRec, build_train_chunks, pad_left  # noqa: E402


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "parent_asin", "rating", "timestamp"])
        w.writerows(rows)


def make_tiny(root):
    """u1: a b c d，last_out: valid=c, test=d；timestamp 切分用同一份数据。"""
    os.makedirs(os.path.join(root, "5core"), exist_ok=True)
    rows = [("u1", "a", 5, 1), ("u1", "b", 5, 2), ("u1", "c", 5, 3), ("u1", "d", 5, 4),
            ("u2", "a", 4, 1), ("u2", "b", 4, 2), ("u2", "a", 4, 5)]
    write_csv(os.path.join(root, "5core", "rating_only_Video_Games.csv"), rows)
    write_csv(os.path.join(root, "5core", "last_out_Video_Games.train.csv"),
              [("u1", "a", 5, 1), ("u1", "b", 5, 2), ("u2", "a", 4, 1), ("u2", "b", 4, 2)])
    write_csv(os.path.join(root, "5core", "last_out_Video_Games.valid.csv"),
              [("u1", "c", 5, 3), ("u2", "a", 4, 5)])
    write_csv(os.path.join(root, "5core", "last_out_Video_Games.test.csv"),
              [("u1", "d", 5, 4), ("u2", "b", 4, 2)])
    write_csv(os.path.join(root, "5core", "timestamp_Video_Games.train.csv"),
              [("u1", "a", 5, 1), ("u1", "b", 5, 2), ("u2", "a", 4, 1), ("u2", "b", 4, 2)])
    write_csv(os.path.join(root, "5core", "timestamp_Video_Games.valid.csv"),
              [("u1", "c", 5, 3), ("u2", "a", 4, 5)])
    write_csv(os.path.join(root, "5core", "timestamp_Video_Games.test.csv"), [("u1", "d", 5, 4)])


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        make_tiny(cls.tmp)

    def test_item_map_is_dense_and_sorted(self):
        ds = load_dataset(self.tmp, "last_out")
        self.assertEqual(ds.n_items, 4)
        self.assertEqual(ds.item2id, {"a": 1, "b": 2, "c": 3, "d": 4})

    def test_last_out_history_semantics(self):
        ds = load_dataset(self.tmp, "last_out")
        i = ds.test.users.index(0)                      # u1 的编号是 0
        # test 输入 = train 全序列 + valid 目标
        self.assertEqual(ds.test.histories[i], [1, 2, 3])
        self.assertEqual(ds.test.targets[i], 4)
        j = ds.valid.users.index(0)
        self.assertEqual(ds.valid.histories[j], [1, 2])
        self.assertEqual(ds.valid.targets[j], 3)

    def test_timestamp_multi_interaction_history(self):
        ds = load_dataset(self.tmp, "timestamp")
        # u2 在 valid 里的交互是 a，它之前的全部历史 = train 的 [a, b]
        u2 = ds.user2id["u2"]
        k = ds.valid.users.index(u2)
        self.assertEqual(ds.valid.histories[k], [1, 2])
        self.assertEqual(ds.valid.targets[k], 1)
        # valid 交互要进入此后的历史
        self.assertEqual(ds.test.histories[0][-1], 3)   # u1: a b c

    def test_new_item_and_cold_user_flags(self):
        ds = load_dataset(self.tmp, "last_out")
        self.assertFalse(ds.train_items[4])             # d 未在 train 出现
        self.assertTrue(ds.train_items[1])
        i = ds.test.users.index(ds.user2id["u1"])
        self.assertTrue(ds.test.target_is_new[i])
        self.assertFalse(any(ds.test.user_is_cold))

    def test_max_users_smoke(self):
        ds = load_dataset(self.tmp, "last_out", max_users=1)
        self.assertEqual(len(ds.user2id), 1)
        self.assertEqual(len(ds.test), 1)


OFFICIAL_HEADER = ["user_id", "history_item_title", "item_title",
                   "history_item_id", "item_id", "history_item_sid", "item_sid"]


def write_official(root, part, rows):
    """rows: [(user, [history ids], target id)]，写成官方 11 列的裁剪版。"""
    d = os.path.join(root, "official", part)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "Tiny_5_2016-10-2018-11.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(OFFICIAL_HEADER)
        for u, hist, tgt in rows:
            w.writerow([u, "", "", "[" + ", ".join(str(x) for x in hist) + "]", tgt, "", ""])


def make_tiny_official(root):
    """u1: 0 → 1（两行滑窗），u2: 1 → 0，valid 里有个 train 没出现过的 u3。"""
    write_official(root, "train", [("u1", [], 0), ("u1", [0], 1), ("u2", [1], 0)])
    write_official(root, "valid", [("u3", [0], 1)])
    write_official(root, "test", [("u1", [1, 0], 1)])


class TestOfficialData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        make_tiny_official(cls.tmp)

    def test_ids_shifted_by_one(self):
        ds = load_dataset(self.tmp, "official")
        self.assertEqual(ds.split, "official")
        self.assertEqual(ds.n_items, 2)
        # 官方编号 0 起，我们 1 起，0 留给 padding
        self.assertEqual(ds.item2id, {"0": 1, "1": 2})
        for s in ds.train_seqs.values():
            self.assertTrue(all(x >= 1 for x in s))

    def test_train_sequence_reconstructed(self):
        ds = load_dataset(self.tmp, "official")
        self.assertEqual(ds.train_seqs[ds.user2id["u1"]], [1, 2])
        self.assertEqual(ds.train_seqs[ds.user2id["u2"]], [2, 1])

    def test_valid_history_is_used_as_given(self):
        ds = load_dataset(self.tmp, "official")
        self.assertEqual(len(ds.valid), 1)
        self.assertEqual(ds.valid.histories[0], [1])
        self.assertEqual(ds.valid.targets[0], 2)
        self.assertEqual(ds.test.histories[0], [2, 1])
        self.assertEqual(ds.test.targets[0], 2)

    def test_cold_user_and_new_item_flags(self):
        ds = load_dataset(self.tmp, "official")
        self.assertTrue(ds.valid.user_is_cold[0])           # u3 不在 train
        self.assertFalse(ds.test.user_is_cold[0])
        self.assertFalse(ds.test.target_is_new[0])          # 商品 1 在 train 出现过
        self.assertEqual(ds.train_items.tolist(), [False, True, True])

    def test_max_users_smoke(self):
        ds = load_dataset(self.tmp, "official", max_users=1)
        self.assertEqual(len(ds.user2id), 1)
        self.assertEqual(len(ds.train_seqs), 1)

    def test_non_contiguous_ids_raise(self):
        root = tempfile.mkdtemp()
        write_official(root, "train", [("u1", [], 0), ("u1", [], 2)])
        write_official(root, "valid", [("u1", [0], 2)])
        write_official(root, "test", [("u1", [0], 2)])
        with self.assertRaises(RuntimeError):
            load_dataset(root, "official")

    def test_broken_train_window_raises(self):
        root = tempfile.mkdtemp()
        # 第二行的历史不是前文的后缀，说明窗口不连续，还原出来的序列会是错的
        write_official(root, "train", [("u1", [], 0), ("u1", [1], 1)])
        write_official(root, "valid", [("u1", [0], 1)])
        write_official(root, "test", [("u1", [0], 1)])
        with self.assertRaises(RuntimeError):
            load_dataset(root, "official")

    def test_duplicate_part_files_raise(self):
        root = tempfile.mkdtemp()
        make_tiny_official(root)
        d = os.path.join(root, "official", "train")
        with open(os.path.join(d, "Another_5_2016-10-2018-11.csv"), "w") as f:
            f.write(",".join(OFFICIAL_HEADER) + "\n")
        with self.assertRaises(RuntimeError):
            load_dataset(root, "official")


def write_official_index(root, sids, titles):
    """sids: {官方编号: [a, b, c]}，titles: {官方编号: 标题}。"""
    d = os.path.join(root, "official", "index")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "Tiny.index.json"), "w") as f:
        json.dump({str(k): [f"<a_{v[0]}>", f"<b_{v[1]}>", f"<c_{v[2]}>"] for k, v in sids.items()}, f)
    with open(os.path.join(d, "Tiny.item.json"), "w") as f:
        json.dump({str(k): {"title": t, "description": f"['desc {t}']", "brand": "B", "categories": ""}
                   for k, t in titles.items()}, f)


def make_collision_official(root):
    """6 个官方商品：
    0、1 同 SID 同标题        -> 合并（重复上架）
    2、3、4 同 SID，2/4 同标题 -> 2/4 合并，再与 3 区分：2 得 <d_0>，3 得 <d_1>
    5 与 1 标题相同但 SID 不同 -> 不合并（规则只在冲突组内生效）
    新编号：代表 0,2,3,5 按官方编号升序 -> 1,2,3,4
    """
    write_official_index(root,
                         {0: (1, 1, 1), 1: (1, 1, 1), 2: (2, 2, 2), 3: (2, 2, 2), 4: (2, 2, 2), 5: (3, 3, 3)},
                         {0: "X", 1: "X", 2: "Y", 3: "Z", 4: "Y", 5: "X"})
    write_official(root, "train", [("u1", [], 0), ("u1", [0], 1), ("u1", [0, 1], 3),
                                   ("u2", [], 2), ("u2", [2], 4), ("u2", [2, 4], 5)])
    write_official(root, "valid", [("u1", [0, 1, 3], 2)])
    write_official(root, "test", [("u2", [2, 4, 5], 1)])


class TestOfficialCollisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        make_collision_official(cls.tmp)
        cls.ds = load_dataset(cls.tmp, "official")
        cls.out = os.path.join(cls.tmp, "cb")
        from recbench.official import write_codebook
        cls.report = write_codebook(cls.tmp, cls.out)

    def test_same_title_in_group_merged(self):
        self.assertEqual(self.ds.n_items, 4)
        m = self.ds.item2id
        self.assertEqual(m["0"], m["1"])          # 同 SID 同标题
        self.assertEqual(m["2"], m["4"])
        self.assertNotEqual(m["2"], m["3"])       # 同 SID 不同标题：不合并

    def test_same_title_outside_group_not_merged(self):
        m = self.ds.item2id
        self.assertNotEqual(m["5"], m["0"])       # 标题都是 X，但 SID 不同

    def test_dense_ids_follow_official_order(self):
        self.assertEqual(self.ds.item2id, {"0": 1, "1": 1, "2": 2, "3": 3, "4": 2, "5": 4})

    def test_sequences_use_merged_ids(self):
        ds = self.ds
        self.assertEqual(ds.train_seqs[ds.user2id["u1"]], [1, 1, 3])
        self.assertEqual(ds.train_seqs[ds.user2id["u2"]], [2, 2, 4])
        self.assertEqual(ds.valid.histories[0], [1, 1, 3])
        self.assertEqual(ds.test.targets[0], 1)

    def test_suffix_only_for_distinct_items(self):
        idx = json.load(open(os.path.join(self.out, "index.json")))
        self.assertEqual(idx["1"], ["<a_1>", "<b_1>", "<c_1>"])           # 合并后无冲突，不加后缀
        self.assertEqual(idx["2"], ["<a_2>", "<b_2>", "<c_2>", "<d_0>"])
        self.assertEqual(idx["3"], ["<a_2>", "<b_2>", "<c_2>", "<d_1>"])
        self.assertEqual(idx["4"], ["<a_3>", "<b_3>", "<c_3>"])
        self.assertEqual(self.report["merged_groups"], 2)
        self.assertEqual(self.report["suffixed_items"], 2)

    def test_codebook_matches_dataset(self):
        sid = np.load(os.path.join(self.out, "sid_ids.npy"))
        self.assertEqual(sid.shape, (5, 4))
        self.assertTrue((sid[0] == 0).all())
        self.assertEqual(len({tuple(r) for r in sid[1:].tolist()}), 4)
        imap = json.load(open(os.path.join(self.out, "item_map.json")))
        self.assertEqual(imap, self.ds.item2id)
        vocab = json.load(open(os.path.join(self.out, "sid_vocab.json")))
        self.assertEqual(sorted(vocab.values()), list(range(1, len(vocab) + 1)))
        self.assertIn("<d_1>", vocab)
        self.assertNotIn("<d_2>", vocab)                                  # 只收实际用到的 token

    def test_item_metadata_in_new_order(self):
        from semid.text import load_items
        keys, items = load_items(self.tmp)
        self.assertEqual(keys, ["0", "2", "3", "5"])
        self.assertEqual([it["title"] for it in items], ["X", "Y", "Z", "X"])
        self.assertEqual(items[0]["description"], "desc X")              # 去掉官方列表外壳
        self.assertEqual(items[0]["store"], "B")

    def test_index_item_key_mismatch_raises(self):
        root = tempfile.mkdtemp()
        make_collision_official(root)
        with open(os.path.join(root, "official", "index", "Tiny.item.json"), "w") as f:
            json.dump({"0": {"title": "X"}}, f)
        with self.assertRaises(RuntimeError):
            load_dataset(root, "official")


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.ds = Dataset("x", 10, {}, {}, {0: [1, 2]}, EvalSamples(), EvalSamples(),
                          np.array([0, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0]), np.array([0] + [1] * 5 + [0] * 5, bool))
        self.ev = Evaluator(self.ds, ks=(1, 5))
        self.ev10 = Evaluator(self.ds, ks=(5, 10))

    def test_rank_and_metrics(self):
        s = EvalSamples(users=[0, 0], histories=[[1], [1, 2]], targets=[3, 8],
                        target_is_new=[False, True], user_is_cold=[False, False])
        # 样本 0：目标 3 排第 2（0 起 rank=1）；样本 1：目标 8 排第 1（rank=0）
        topk = np.array([[5, 3, 1, 2, 4], [8, 9, 1, 2, 3]])
        r = self.ev.evaluate(s, topk)
        self.assertAlmostEqual(r["overall"]["recall@5"], 1.0)
        self.assertAlmostEqual(r["overall"]["ndcg@5"], (1 / np.log2(3) + 1.0) / 2)
        self.assertAlmostEqual(r["overall"]["ndcg@1"], 0.5)
        self.assertAlmostEqual(r["new_item"]["recall@5"], 1.0)

    def test_miss_and_hit_at_k(self):
        s = EvalSamples(users=[0], histories=[[]], targets=[7], target_is_new=[True], user_is_cold=[True])
        topk = np.array([[1, 2, 3, 4, 5, 6, 8, 9, 10, 7]])
        r = self.ev10.evaluate(s, topk)
        self.assertAlmostEqual(r["overall"]["recall@5"], 0.0)
        self.assertAlmostEqual(r["overall"]["recall@10"], 1.0)
        self.assertAlmostEqual(r["overall"]["ndcg@10"], 1 / np.log2(11))

    def test_invalid_and_duplicate_detection(self):
        s = EvalSamples(users=[0], histories=[[]], targets=[3], target_is_new=[False], user_is_cold=[False])
        topk = np.array([[0, 3, 3, 99, 3]])
        r = self.ev.evaluate(s, topk)
        self.assertAlmostEqual(r["validity"]["invalid_rate"], 2 / 5)     # 0 与 99
        self.assertAlmostEqual(r["validity"]["dup_rate"], 2 / 5)         # 3 出现 3 次
        self.assertAlmostEqual(r["overall"]["recall@5"], 1.0)

    def test_user_average(self):
        s = EvalSamples(users=[0, 0, 1], histories=[[], [], []], targets=[1, 2, 3],
                        target_is_new=[False] * 3, user_is_cold=[False] * 3)
        topk = np.array([[1, 9, 9, 9, 9], [9, 9, 9, 9, 9], [3, 9, 9, 9, 9]])
        r = self.ev.evaluate(s, topk)
        self.assertAlmostEqual(r["overall"]["recall@5"], 2 / 3)          # 按样本：2/3
        self.assertAlmostEqual(r["overall_user_avg"]["recall@5"], 0.75)  # 按用户：(1/2 + 1) / 2


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = SASRec(20, dim=16, n_layers=2, n_heads=2, dropout=0.0, max_len=6)

    def test_scores_shape_and_padding_masked(self):
        x = torch.tensor([[0, 0, 1, 2, 3, 4]])
        s = self.m.scores(self.m.user_vec(x))
        self.assertEqual(tuple(s.shape), (1, 21))
        self.assertTrue(torch.isfinite(s).all())
        self.assertLess(float(s[0, 0]), -1e8)                 # padding 列永远排在最后
        self.assertNotEqual(int(s.argmax()), 0)

    def test_all_padding_row_is_finite(self):
        # 整行 padding（冷启动用户、空历史）不能产生 NaN
        h = self.m.hidden(torch.zeros(2, 6, dtype=torch.long))
        self.assertTrue(torch.isfinite(h).all())

    def test_no_bool_tensors_on_device_path(self):
        """部分加速卡后端不支持若干 bool 输出的算子（实测 eye(dtype=bool) 失败）。
        这里在前向+反向+损失整个训练步上拦截所有算子，断言没有任何算子产生 bool 张量。"""
        from torch.utils._python_dispatch import TorchDispatchMode

        bool_ops = []

        class Spy(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                for o in (out if isinstance(out, (tuple, list)) else [out]):
                    if isinstance(o, torch.Tensor) and o.dtype == torch.bool:
                        bool_ops.append(str(func))
                return out

        m = SASRec(20, dim=16, n_layers=2, n_heads=2, dropout=0.1, max_len=6)
        m.train()
        x = torch.tensor([[0, 0, 1, 2, 3, 4], [5, 6, 7, 8, 9, 10]])
        y = torch.tensor([[0, 0, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]])
        with Spy():
            logits = m.scores(m.hidden(x))
            loss = torch.nn.functional.cross_entropy(logits.view(-1, 21), y.view(-1), ignore_index=0)
            loss.backward()
            m.eval()
            m.scores(m.user_vec(x)).topk(5, dim=1)
        self.assertEqual(bool_ops, [], f"设备路径上出现 bool 张量：{sorted(set(bool_ops))}")

    def test_causality(self):
        a = torch.tensor([[0, 0, 1, 2, 3, 4]])
        b = torch.tensor([[0, 0, 1, 2, 3, 5]])          # 只改最后一个位置
        ha, hb = self.m.hidden(a), self.m.hidden(b)
        self.assertTrue(torch.allclose(ha[:, :5], hb[:, :5], atol=1e-5))
        self.assertFalse(torch.allclose(ha[:, 5], hb[:, 5], atol=1e-5))

    def test_padding_invariance(self):
        short = torch.tensor([[1, 2, 3, 4]])
        long = torch.tensor([[0, 0, 1, 2, 3, 4]])
        hs, hl = self.m.hidden(short)[0], self.m.hidden(long)[0]
        self.assertTrue(torch.allclose(hs, hl[2:], atol=1e-5))

    def test_train_chunks_cover_every_target_once(self):
        seqs = {0: [1, 2, 3, 4, 5], 1: [6, 7]}
        X, Y = build_train_chunks(seqs, max_len=3)
        got = sorted(int(t) for x, y in zip(X, Y) for t in y if t != 0)
        self.assertEqual(got, [2, 3, 4, 5, 7])       # 每个用户的第 2 个及之后商品各一次
        self.assertEqual(X.shape[1], 3)

    def test_pad_left(self):
        out = pad_left([[1, 2, 3], [4]], 3)
        self.assertEqual(out.tolist(), [[1, 2, 3], [0, 0, 4]])


class TestEndToEnd(unittest.TestCase):
    def test_train_script_tiny(self):
        from sasrec.train import main
        tmp = tempfile.mkdtemp()
        data = os.path.join(tmp, "data")
        make_tiny(data)
        out = os.path.join(tmp, "out")
        summary = main(["--data_dir", data, "--out", out, "--epochs", "3", "--max_len", "4",
                        "--dim", "8", "--n_heads", "2", "--n_layers", "1", "--batch_size", "2",
                        "--eval_batch", "2", "--device", "cpu"])
        self.assertEqual(summary["data"]["n_items"], 4)
        self.assertTrue(os.path.exists(os.path.join(out, "results.json")))
        self.assertTrue(os.path.exists(os.path.join(out, "test_topk.npy")))
        topk = np.load(os.path.join(out, "test_topk.npy"))
        self.assertEqual(topk.shape, (2, 4))     # K 被截到商品总数 4
        self.assertIn("recall@5", summary["results"]["test"]["overall"])


if __name__ == "__main__":
    unittest.main()
