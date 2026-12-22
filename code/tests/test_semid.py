"""码本流水线的本地验收测试。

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

from semid import metrics as M  # noqa: E402
from semid.index import build_index, to_id_list  # noqa: E402
from semid.prep import anisotropy, prep  # noqa: E402
from semid.rqvae import RQVAE, dist2, kmeans, resolve_collisions, train_rqvae  # noqa: E402
from semid.text import build_text, clean  # noqa: E402


class TestArtifacts(unittest.TestCase):
    def test_ids_aligned_to_item_id_with_padding_row(self):
        """对外产物必须按商品编号 1..N 对齐，第 0 行是 padding —— 防止下游差一位。"""
        import json
        from semid.build import write_sid_artifacts

        tmp = tempfile.mkdtemp()
        codes = np.array([[1, 2, 3], [1, 2, 3], [4, 5, 6]])
        asins = ["asinA", "asinB", "asinC"]
        by_id, stats = write_sid_artifacts(codes, asins, tmp)
        self.assertEqual(sorted(by_id), [1, 2, 3])
        idx = json.load(open(os.path.join(tmp, "index.json")))
        self.assertEqual(sorted(int(k) for k in idx), [1, 2, 3])
        self.assertEqual(idx["1"], ["<a_1>", "<b_2>", "<c_3>", "<d_0>"])
        # asin 视图与编号视图一致
        ia = json.load(open(os.path.join(tmp, "index_asin.json")))
        self.assertEqual(ia["asinA"], idx["1"])
        self.assertEqual(ia["asinC"], idx["3"])
        # sid_ids：第 0 行为 padding，第 i 行 = 商品编号 i
        sid = np.load(os.path.join(tmp, "sid_ids.npy"))
        self.assertEqual(sid.shape[0], 4)
        self.assertTrue((sid[0] == 0).all())
        self.assertTrue((np.count_nonzero(sid[1:], axis=1) == [4, 4, 3]).all())   # 右 padding
        vocab = json.load(open(os.path.join(tmp, "sid_vocab.json")))
        self.assertEqual(min(vocab.values()), 1)          # 0 只留给 padding
        self.assertEqual(sid[1, 0], vocab["<a_1>"])
        self.assertEqual(stats["id_offset"], 1)


class TestText(unittest.TestCase):
    def test_clean_handles_list_none_html(self):
        self.assertEqual(clean(None), "")
        self.assertEqual(clean(["a", "b"]), "a b")
        self.assertEqual(clean("<b>x</b>  y "), "x y")
        self.assertEqual(clean("&amp;"), "&")

    def test_build_text_skips_missing_fields(self):
        t = build_text({"title": "NBA 2K17", "store": "2K"})
        self.assertEqual(t, "Title: NBA 2K17\nBrand: 2K")
        self.assertNotIn("Description", t)

    def test_price_not_used(self):
        # 价格覆盖率只有 66.9%，模板里不应出现
        t = build_text({"title": "x", "price": 19.99})
        self.assertNotIn("19.99", t)


class TestIndex(unittest.TestCase):
    def test_unique_with_suffix_on_collision(self):
        codes = np.array([[1, 2, 3], [1, 2, 3], [4, 5, 6]])
        index, stats = build_index(codes)
        # 口径：collision_items = N - 唯一前缀数（多余商品数）；items_with_suffix = 组内成员数
        self.assertEqual(stats["collision_items"], 1)
        self.assertEqual(stats["items_with_suffix"], 2)
        self.assertEqual(stats["max_collision_group"], 2)
        self.assertEqual(len({tuple(v) for v in index.values()}), 3)   # 全局唯一
        self.assertEqual(index[0], ["<a_1>", "<b_2>", "<c_3>", "<d_0>"])
        self.assertEqual(index[1], ["<a_1>", "<b_2>", "<c_3>", "<d_1>"])
        self.assertEqual(index[2], ["<a_4>", "<b_5>", "<c_6>"])        # 无冲突不加后缀

    def test_suffix_all_gives_fixed_length(self):
        codes = np.array([[1, 2, 3], [4, 5, 6]])
        index, _ = build_index(codes, suffix_all=True)
        self.assertTrue(all(len(v) == 4 for v in index.values()))

    def test_to_id_list_padding_and_vocab(self):
        index = {0: ["<a_1>", "<b_2>"], 1: ["<a_1>", "<b_2>", "<c_3>"]}
        ids, vocab = to_id_list(index)
        self.assertEqual(ids.shape, (2, 3))
        self.assertEqual(ids[0].tolist(), [vocab["<a_1>"], vocab["<b_2>"], 0])
        self.assertEqual(len(vocab), 3)


class TestMetrics(unittest.TestCase):
    def test_purity_and_nmi_perfect_partition(self):
        clusters = [0, 0, 1, 1]
        labels = ["x", "x", "y", "y"]
        self.assertAlmostEqual(M.purity(clusters, labels), 1.0)
        self.assertAlmostEqual(M.nmi(clusters, labels), 1.0)

    def test_nmi_matches_sklearn(self):
        try:
            from sklearn.metrics import normalized_mutual_info_score  # noqa
        except Exception:
            self.skipTest("本机无 sklearn")
        from sklearn.metrics import normalized_mutual_info_score
        rng = np.random.default_rng(0)
        c = rng.integers(0, 7, 500).tolist()
        l = rng.integers(0, 5, 500).tolist()
        self.assertAlmostEqual(M.nmi(c, l), normalized_mutual_info_score(l, c), places=6)

    def test_level_stats(self):
        codes = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        st = M.level_stats(codes)
        self.assertEqual(st[0]["used_codes"], 2)
        self.assertAlmostEqual(st[0]["perplexity"], 2.0)   # 均匀二分，困惑度 2

    def test_report_detects_collisions(self):
        codes = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1]])
        rep = M.report(codes, [["a"], ["a"], ["b"]], ["t", "t", "u"])
        self.assertAlmostEqual(rep["collision_rate_before_suffix"], 1 / 3)   # N-唯一前缀 = 1
        self.assertEqual(rep["unique_prefix"]["L1"], 2)
        self.assertEqual(rep["same_title"]["n_groups"], 1)


class TestPrep(unittest.TestCase):
    def test_pca_shape_and_unit_variance(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(500, 64)).astype(np.float32)
        y, p = prep(x, pca_dim=16)
        self.assertEqual(y.shape, (500, 16))
        self.assertAlmostEqual(float(y.var(0, ddof=1).mean()), 1.0, places=4)
        self.assertLessEqual(p["explained_variance"], 1.0)

    def test_pca_off(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(100, 32)).astype(np.float32)
        y, _ = prep(x, pca_dim=0)
        self.assertEqual(y.shape, (100, 32))

    def test_anisotropy_bounds(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(300, 16))
        self.assertLess(abs(anisotropy(x)), 0.2)
        same = np.tile(rng.normal(size=(1, 16)), (300, 1))
        self.assertAlmostEqual(anisotropy(same), 1.0, places=3)


class TestRQVae(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(200, 16)).astype(np.float32)

    def test_dist2_matches_naive(self):
        a, b = torch.randn(7, 4), torch.randn(5, 4)
        ref = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        self.assertTrue(torch.allclose(dist2(a, b), ref, atol=1e-5))

    def test_kmeans_uses_all_centres(self):
        c = kmeans(torch.from_numpy(self.x), 8, iters=30, n_init=1)
        self.assertEqual(tuple(c.shape), (8, 16))

    def test_kmeans_k_larger_than_n_clamped_by_caller(self):
        # k > n 时由 train_rqvae 负责裁剪，这里确认 K=N 可运行
        c = kmeans(torch.from_numpy(self.x[:5]), 5, iters=5, n_init=1)
        self.assertEqual(tuple(c.shape), (5, 16))

    def test_codes_in_range_and_shape(self):
        m = RQVAE(16, hidden=(32, 16), e_dim=8, K=16, L=3)
        xr, qloss, codes, res = m(torch.from_numpy(self.x))
        self.assertEqual(tuple(xr.shape), (200, 16))
        self.assertEqual(tuple(codes.shape), (200, 3))
        self.assertTrue(int(codes.min()) >= 0 and int(codes.max()) < 16)
        self.assertTrue(torch.isfinite(qloss))

    def test_resolve_collisions_reduces_groups(self):
        m = RQVAE(16, hidden=(32, 16), e_dim=8, K=8, L=2)
        x = torch.from_numpy(self.x)
        with torch.no_grad():
            _, _, codes, _ = m(x)
        _, after = (None, resolve_collisions(m, x, codes, rounds=5))
        before = len({tuple(r) for r in codes.tolist()})
        now = len({tuple(r) for r in after.tolist()})
        self.assertGreaterEqual(now, before)

    def test_train_smoke_produces_valid_codes_and_unique_sids(self):
        tmp = tempfile.mkdtemp()
        model, codes, m, _ = train_rqvae(self.x, tmp, K=32, L=3, epochs=60, eval_every=30,
                                         batch_size=64, device="cpu", log=lambda r: None)
        self.assertEqual(codes.shape, (200, 3))
        self.assertTrue(int(codes.min()) >= 0 and int(codes.max()) < 32)
        self.assertTrue(np.isfinite(m["exported_recon_mse"]))
        # 唯一性由语义 ID 层保证（加后缀），RQ-VAE 层允许残留冲突
        index, stats = build_index(codes)
        self.assertEqual(len({tuple(v) for v in index.values()}), 200)
        self.assertGreaterEqual(m["collision_after_resolve"], 0.0)


if __name__ == "__main__":
    unittest.main()
