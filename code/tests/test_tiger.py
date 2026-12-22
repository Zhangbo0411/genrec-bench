"""TIGER 的本地验收测试。

运行：python -m unittest discover -s tests -t .
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_sasrec import make_tiny  # noqa: E402
from tiger.data import TrainExamples, encode_history, item_token_lists, make_targets, pad_src  # noqa: E402
from tiger.model import TIGER  # noqa: E402
from tiger.trie import SidTrie, beam_search  # noqa: E402

# 6 个商品；商品 5、6 前三位相同，靠后缀区分（与真实码本同构：3 层 + 少数第 4 位）
# token：1..4 第一层，5..8 第二层，9..12 第三层，13..14 后缀；BOS=15, EOS=16, V=17
SID = np.array([
    [0, 0, 0, 0],
    [1, 5, 9, 0],
    [1, 5, 10, 0],
    [1, 6, 9, 0],
    [2, 7, 11, 0],
    [3, 8, 12, 13],
    [3, 8, 12, 14],
])
BOS, EOS, V = 15, 16, 17


def brute_force_rank(model, src, mask, sid):
    """穷举每个商品，算 log p(SID + EOS | 历史)，返回按分数降序的商品编号。"""
    model.eval()
    toks = item_token_lists(sid)
    with torch.no_grad():
        mem = model.encode(src, mask)
        scores = []
        for it in range(1, sid.shape[0]):
            seq = toks[it] + [EOS]
            dec = [BOS]
            s = 0.0
            for t in seq:
                lp = torch.log_softmax(model.step_logits(torch.tensor([dec]), mem, mask), -1)[0]
                s += float(lp[t])
                dec.append(t)
            scores.append((s, it))
    return [it for _, it in sorted(scores, key=lambda x: -x[0])]


class TestTrie(unittest.TestCase):
    def test_tables(self):
        tr = SidTrie(SID, BOS, EOS)
        st = tr.stats()
        self.assertEqual(st["max_sid_len"], 4)
        self.assertEqual(st["nodes_per_depth"], [1, 3, 4, 5, 2])     # 根 / 1,2,3 / 4 个二元前缀 / 5 个三元 / 2 个后缀
        tok, nxt, itm = tr.tables[0]
        self.assertEqual(tok[0, 0].item(), 0)                         # 根不是完整 SID，第 0 列不放 EOS
        self.assertEqual(sorted(tok[0, 1:].tolist()), [1, 2, 3])
        # (1,5,9) 是完整 SID：第 0 列为 EOS，商品编号 1
        tok3, nxt3, itm3 = tr.tables[3]
        r = tr.prefix_row[3][(1, 5, 9)]
        self.assertEqual(tok3[r, 0].item(), EOS)
        self.assertEqual(itm3[r].item(), 1)
        # (3,8,12) 不是完整 SID（有后缀），第 0 列无 EOS
        r = tr.prefix_row[3][(3, 8, 12)]
        self.assertEqual(tok3[r, 0].item(), 0)
        self.assertEqual(itm3[r].item(), 0)

    def test_rejects_duplicate_sid(self):
        bad = SID.copy()
        bad[2] = bad[1]
        with self.assertRaises(AssertionError):
            SidTrie(bad, BOS, EOS)


class TestBeamSearch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = TIGER(V, d_model=32, n_heads=2, n_layers=2, dropout=0.0, max_src_len=16, max_tgt_len=5)
        # 随机初始化的输出过于平坦，放大一下让不同商品分数拉开
        with torch.no_grad():
            self.m.tok.weight.mul_(3.0)
        self.m.eval()
        self.trie = SidTrie(SID, BOS, EOS)
        rows = [np.array([BOS, 1, 5, 9]), np.array([BOS]), np.array([BOS, 3, 8, 12, 13, 2, 7, 11])]
        s, k = pad_src(rows)
        self.src, self.mask = torch.from_numpy(s), torch.from_numpy(k)

    def test_exhaustive_beam_equals_brute_force(self):
        """束宽 >= 每层节点数时，束搜索就是精确搜索，排序必须与穷举一致。"""
        top, st = beam_search(self.m, self.src, self.mask, self.trie, beam=8, kmax=6)
        self.assertEqual(st["short"], 0)
        for b in range(3):
            ref = brute_force_rank(self.m, self.src[b:b + 1], self.mask[b:b + 1], SID)
            self.assertEqual(top[b].tolist(), ref, f"样本 {b}")

    def test_padding_does_not_change_result(self):
        """右 padding 与单独计算结果一致（掩码正确）。"""
        top, _ = beam_search(self.m, self.src, self.mask, self.trie, beam=8, kmax=6)
        for b in range(3):
            n = int((self.src[b] != 0).sum())
            s, k = pad_src([self.src[b, :n].numpy()])
            t1, _ = beam_search(self.m, torch.from_numpy(s), torch.from_numpy(k), self.trie, beam=8, kmax=6)
            self.assertEqual(t1[0].tolist(), top[b].tolist())

    def test_outputs_valid_unique_items(self):
        top, st = beam_search(self.m, self.src, self.mask, self.trie, beam=3, kmax=3)
        self.assertEqual(top.shape, (3, 3))
        for row in top:
            self.assertTrue(all(1 <= x <= 6 for x in row))
            self.assertEqual(len(set(row.tolist())), 3)

    def test_narrow_beam_fills_with_zero_when_short(self):
        """束宽 1 最多只能产出少量商品，不足 kmax 的位置补 0（评测器记为无效）。"""
        top, st = beam_search(self.m, self.src, self.mask, self.trie, beam=1, kmax=6)
        self.assertEqual(top.shape, (3, 6))
        self.assertGreater(st["short"], 0)
        self.assertTrue((top[:, -1] == 0).all())


class TestData(unittest.TestCase):
    def test_targets(self):
        toks = item_token_lists(SID)
        din, dout = make_targets([1, 5], toks, BOS, EOS)
        self.assertEqual(din.tolist(), [[BOS, 1, 5, 9, 0], [BOS, 3, 8, 12, 13]])
        self.assertEqual(dout.tolist(), [[1, 5, 9, EOS, 0], [3, 8, 12, 13, EOS]])

    def test_examples_truncate_and_shift(self):
        toks = item_token_lists(SID)
        ex = TrainExamples({0: [1, 2, 5, 4]}, toks, max_len=2, bos=BOS)
        self.assertEqual(len(ex), 3)                       # 目标为第 2、3、4 个商品
        self.assertEqual(ex.src(0).tolist(), [BOS, 1, 5, 9])
        self.assertEqual(ex.target(0), 2)
        self.assertEqual(ex.src(2).tolist(), [BOS, 1, 5, 10, 3, 8, 12, 13])   # 只保留最近 2 个商品
        self.assertEqual(ex.target(2), 4)
        self.assertEqual(ex.lengths().tolist(), [4, 7, 8])
        # 与评测路径的编码一致
        self.assertEqual(ex.src(2).tolist(), encode_history([1, 2, 5], toks, 2, BOS).tolist())


class TestModel(unittest.TestCase):
    def test_initial_loss_near_uniform(self):
        """初始化合理：未训练时的交叉熵应接近 ln(V)，而不是数倍于它。"""
        torch.manual_seed(0)
        Vb = 776
        m = TIGER(Vb, d_model=128, n_heads=4, n_layers=4, dropout=0.0, max_src_len=81, max_tgt_len=5)
        src = torch.randint(1, 770, (64, 40))
        mask = torch.zeros(64, 1, 1, 40)
        din = torch.randint(1, 770, (64, 4))
        logits = m(src, din, mask)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, Vb), torch.randint(1, 770, (64 * 4,)))
        self.assertLess(float(loss), 1.5 * np.log(Vb))

    def test_decoder_causal(self):
        torch.manual_seed(0)
        m = TIGER(V, d_model=32, n_heads=2, n_layers=2, dropout=0.0, max_src_len=16, max_tgt_len=5).eval()
        s, k = pad_src([np.array([BOS, 1, 5, 9])])
        src, mask = torch.from_numpy(s), torch.from_numpy(k)
        a = m(src, torch.tensor([[BOS, 1, 5, 9]]), mask)
        b = m(src, torch.tensor([[BOS, 1, 5, 10]]), mask)
        self.assertTrue(torch.allclose(a[:, :3], b[:, :3], atol=1e-5))
        self.assertFalse(torch.allclose(a[:, 3], b[:, 3], atol=1e-5))

    def test_src_padding_masked(self):
        torch.manual_seed(0)
        m = TIGER(V, d_model=32, n_heads=2, n_layers=2, dropout=0.0, max_src_len=16, max_tgt_len=5).eval()
        din = torch.tensor([[BOS, 1]])
        s1, k1 = pad_src([np.array([BOS, 1, 5, 9])])
        s2, k2 = pad_src([np.array([BOS, 1, 5, 9]), np.array([BOS, 1, 5, 9, 2, 7, 11, 3])])
        a = m(torch.from_numpy(s1), din, torch.from_numpy(k1))
        b = m(torch.from_numpy(s2[:1]), din, torch.from_numpy(k2[:1]))
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_no_bool_tensors_on_device_path(self):
        """训练一步 + 束搜索全过程拦截所有算子，断言不产生 bool 张量（设备兼容）。"""
        from torch.utils._python_dispatch import TorchDispatchMode

        bool_ops = []

        class Spy(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                for o in (out if isinstance(out, (tuple, list)) else [out]):
                    if isinstance(o, torch.Tensor) and o.dtype == torch.bool:
                        bool_ops.append(str(func))
                return out

        torch.manual_seed(0)
        m = TIGER(V, d_model=32, n_heads=2, n_layers=2, dropout=0.1, max_src_len=16, max_tgt_len=5)
        toks = item_token_lists(SID)
        ex = TrainExamples({0: [1, 2, 5, 4, 6], 1: [3, 1]}, toks, max_len=3, bos=BOS)
        s, k, din, dout = ex.batch(np.arange(len(ex)), EOS)
        trie = SidTrie(SID, BOS, EOS)
        tensors = [torch.from_numpy(x) for x in (s, k, din, dout)]
        with Spy():
            src, mask, din_t, dout_t = tensors
            logits = m(src, din_t, mask)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), dout_t.reshape(-1), ignore_index=0)
            loss.backward()
            m.eval()
            beam_search(m, src, mask, trie, beam=4, kmax=4)
        self.assertEqual(bool_ops, [], f"设备路径上出现 bool 张量：{sorted(set(bool_ops))}")


class TestTrainEndToEnd(unittest.TestCase):
    def test_train_script_runs_and_overfits(self):
        """在小数据上跑通训练脚本全流程，并能把训练集过拟合（loss 明显下降）。"""
        from tiger.train import main

        root = tempfile.mkdtemp()
        make_tiny(root)
        semid = os.path.join(root, "semid")
        os.makedirs(semid)
        # tiny 数据有 4 个商品 a b c d -> 编号 1..4
        sid = SID[:5].copy()
        np.save(os.path.join(semid, "sid_ids.npy"), sid)
        json.dump({str(t): t for t in range(1, 15)}, open(os.path.join(semid, "sid_vocab.json"), "w"))
        out = os.path.join(root, "out")
        summ = main(["--data_dir", root, "--semid_dir", semid, "--out", out, "--epochs", "30",
                     "--d_model", "32", "--n_layers", "1", "--n_heads", "2", "--dropout", "0",
                     "--lr", "3e-3", "--batch_size", "4", "--patience", "100", "--device", "cpu",
                     "--latency_iters", "3", "--ks", "1,2"])
        logs = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
        losses = [r["loss"] for r in logs if r["event"] == "epoch"]
        self.assertLess(losses[-1], losses[0] * 0.5)
        self.assertEqual(summ["results"]["test"]["validity"]["invalid_rate"], 0.0)
        self.assertEqual(summ["results"]["test"]["validity"]["dup_rate"], 0.0)
        self.assertIn("infer_b1_p50_ms", summ["cost"])
        self.assertTrue(os.path.exists(os.path.join(out, "test_topk.npy")))


if __name__ == "__main__":
    unittest.main()
