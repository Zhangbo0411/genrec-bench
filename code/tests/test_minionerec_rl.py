"""MiniOneRec 强化学习阶段（minionerec/rl.py）的本地验收测试。

运行：python -m unittest tests.test_minionerec_rl -v
"""
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minionerec import data as D  # noqa: E402
from minionerec import rl as RL  # noqa: E402
from minionerec.model import MiniOneRec  # noqa: E402
from tests.test_minionerec import QWEN, SID, VOCAB, wr_meta, wr_semid  # noqa: E402


class TestRewards(unittest.TestCase):
    """奖励与优势：逐项对照官方 rl.py / minionerec_trainer.py 的写法。"""

    def test_rank_penalties_match_official(self):
        G = 16
        raw = [-1.0 / math.log2(i + 2) for i in range(G)]
        ref = [-e / sum(raw) for e in raw]          # 官方：ndcg_rewards = [-elm/sum(ndcg_rewards) ...]
        pen = RL.rank_penalties(G)
        # 注意官方写法的符号：raw 全为负，sum 为负，-e/sum 仍为负；总和为 -1
        np.testing.assert_allclose(pen, ref)
        self.assertAlmostEqual(pen.sum(), -1.0)
        self.assertTrue((np.diff(pen) > 0).all(), "名次越靠前罚得越重")

    def test_group_reward_hit(self):
        G = 4
        r, v = RL.group_rewards([7, 3, 9, 5], target=9, G=G)
        pen = RL.rank_penalties(G)
        np.testing.assert_allclose(r, [pen[0], pen[1], 1.0, pen[3]])
        np.testing.assert_array_equal(v, [1, 1, 1, 1])

    def test_group_reward_miss_zeroes_ranking_term(self):
        """官方 ndcg_rule_reward：组内没有命中时，整组排序奖励替换为 0。"""
        r, _ = RL.group_rewards([7, 3, 9, 5], target=1, G=4)
        np.testing.assert_array_equal(r, [0, 0, 0, 0])

    def test_rule_reward_only(self):
        r, _ = RL.group_rewards([7, 3, 9, 5], target=3, G=4, kind="rule")
        np.testing.assert_array_equal(r, [0, 1, 0, 0])

    def test_invalid_candidates_excluded(self):
        r, v = RL.group_rewards([7, 9, 0, 0], target=9, G=4)
        np.testing.assert_array_equal(v, [1, 1, 0, 0])
        self.assertEqual(r[2], 0)
        a = RL.group_advantages(r, v)
        self.assertEqual(a[2], 0)
        self.assertEqual(a[3], 0)
        self.assertGreater(a[1], 0)
        self.assertLess(a[0], 0)

    def test_advantage_matches_official(self):
        """官方：(r - mean) / (std + 1e-4)，std 是 torch 默认的无偏估计。"""
        r = np.array([0.1, -0.2, 1.0, -0.3])
        a = RL.group_advantages(r, np.ones(4))
        t = torch.tensor(r)
        ref = ((t - t.mean()) / (t.std() + 1e-4)).numpy()
        np.testing.assert_allclose(a, ref, rtol=1e-6)

    def test_all_equal_rewards_give_zero_advantage(self):
        a = RL.group_advantages(np.zeros(4), np.ones(4))
        np.testing.assert_array_equal(a, 0)


class TestDistSetup(unittest.TestCase):
    def test_reuses_already_initialized_group(self):
        """torchrun 之外由调用方建好进程组时，dist_setup 不能重复初始化（会抛 "initialize twice"）。"""
        import torch.distributed as dist
        if not dist.is_available():
            self.skipTest("torch.distributed 不可用")
        store = dist.TCPStore("127.0.0.1", 0, 1, True) if hasattr(dist, "TCPStore") else None
        if store is None:
            self.skipTest("没有 TCPStore")
        dist.init_process_group("gloo", store=store, world_size=1, rank=0)
        try:
            self.assertEqual(RL.dist_setup("gloo"), (0, 1, False))
        finally:
            dist.destroy_process_group()

    def test_noop_without_group(self):
        self.assertEqual(RL.dist_setup("gloo"), (0, 1, False))


class TestGradReduce(unittest.TestCase):
    def test_params_without_grad_are_filled_with_zero(self):
        """没有梯度的参数必须补 0 参与集合通信：否则各 rank 的 all_reduce 次数不同，会互相等死。"""
        p1 = torch.nn.Parameter(torch.zeros(2))
        p2 = torch.nn.Parameter(torch.zeros(3))
        (p1 * 2).sum().backward()
        self.assertIsNone(p2.grad)
        RL.fill_missing_grads([p1, p2])
        self.assertIsNotNone(p2.grad)
        self.assertTrue(torch.equal(p2.grad, torch.zeros(3)))
        self.assertTrue(torch.equal(p1.grad, torch.full((2,), 2.0)))


class TestLoss(unittest.TestCase):
    def test_kl_k3_and_zero_at_ref(self):
        logp = torch.tensor([[-1.0, -2.0]], requires_grad=True)
        adv = torch.tensor([0.0])
        m = torch.ones(1, 2)
        _, kl, _ = RL.grpo_loss(logp, logp.detach(), adv, m, beta=1.0, denom=1.0)
        self.assertAlmostEqual(float(kl), 0.0, places=7)
        ref = torch.tensor([[-1.5, -1.0]])
        _, kl2, _ = RL.grpo_loss(logp, ref, adv, m, beta=1.0, denom=1.0)
        d = ref - logp.detach()
        self.assertAlmostEqual(float(kl2), float((torch.exp(d) - d - 1).mean()), places=6)
        self.assertGreater(float(kl2), 0)

    def test_policy_gradient_direction(self):
        """优势为正的序列，损失对它 logp 的梯度为负（梯度下降会提高它的概率）。"""
        logp = torch.tensor([[-1.0, -1.0], [-1.0, -1.0]], requires_grad=True)
        adv = torch.tensor([1.0, -1.0])
        loss, _, _ = RL.grpo_loss(logp, logp.detach(), adv, torch.ones(2, 2), beta=0.0, denom=2.0)
        loss.backward()
        self.assertTrue((logp.grad[0] < 0).all())
        self.assertTrue((logp.grad[1] > 0).all())
        # 每条序列在 token 上取平均、再除以 denom：每个 token 的梯度 = -adv / (len * denom)
        np.testing.assert_allclose(logp.grad.numpy(), [[-0.25, -0.25], [0.25, 0.25]])

    def test_kl_cap_bounds_loss_and_gradient(self):
        """k3 KL 无上界：一个离群候选能让单步损失到 1e6。截断后损失有界，且截断处不产生梯度。"""
        # d = ref - logp = -30 → 未截断时 kl ≈ 29，截断到 5
        logp = torch.tensor([[-0.0]], requires_grad=True)
        ref = torch.tensor([[-30.0]])
        loss, kl, frac = RL.grpo_loss(logp, ref, torch.tensor([0.0]), torch.ones(1, 1),
                                      beta=1.0, denom=1.0, kl_cap=5.0)
        self.assertAlmostEqual(float(kl), 5.0, places=5)
        self.assertAlmostEqual(float(frac), 1.0, places=6)
        self.assertAlmostEqual(float(loss), 5.0, places=5)      # loss = beta * kl = 5
        loss.backward()
        self.assertEqual(float(logp.grad[0, 0]), 0.0)           # 截断处梯度为 0

        _, kl_off, frac_off = RL.grpo_loss(logp, ref, torch.tensor([0.0]), torch.ones(1, 1),
                                           beta=1.0, denom=1.0, kl_cap=0.0)
        self.assertGreater(float(kl_off), 25.0)
        self.assertEqual(float(frac_off), 0.0)

    def test_kl_cap_does_not_touch_normal_tokens(self):
        logp = torch.tensor([[-1.0, -2.0]])
        ref = torch.tensor([[-1.2, -1.9]])
        _, kl, frac = RL.grpo_loss(logp, ref, torch.tensor([0.0]), torch.ones(1, 2),
                                   beta=1.0, denom=1.0, kl_cap=10.0)
        d = ref - logp
        self.assertAlmostEqual(float(kl), float((torch.exp(d) - d - 1).mean()), places=6)
        self.assertEqual(float(frac), 0.0)

    def test_padding_tokens_ignored(self):
        logp = torch.tensor([[-1.0, -5.0]], requires_grad=True)
        loss, _, _ = RL.grpo_loss(logp, logp.detach(), torch.tensor([1.0]), torch.tensor([[1.0, 0.0]]),
                               beta=0.0, denom=1.0)
        loss.backward()
        self.assertEqual(float(logp.grad[0, 1]), 0.0)


@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestCompletionLogps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(QWEN)
        tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, tmp, True)
        wr_semid(tmp, SID, VOCAB)
        _, toks, cls.per_item = D.load_sid(tmp)
        D.add_sid_tokens(cls.tok, toks)
        cls.model = MiniOneRec(QWEN)
        cls.model.resize(len(cls.tok))
        cls.model.eval()

    def test_matches_full_recompute_with_left_padding(self):
        """拼批（左 padding 的 prompt + 右 padding 的 completion）算出的逐 token logp
        必须与单条序列整段前向一致。"""
        p1 = D.prompt_ids(self.tok, [self.per_item[1], self.per_item[2]])
        p2 = D.prompt_ids(self.tok, [])                          # 更短的 prompt，测左 padding
        c1 = D.target_ids(self.tok, self.per_item[5])[0]          # 4 位 SID + eos
        c2 = D.target_ids(self.tok, self.per_item[3])[0]          # 3 位 SID + eos，测右 padding
        ids, att, cid, cmk, P = RL.build_pc([p1, p2], [c1, c2], self.tok.pad_token_id)
        with torch.no_grad():
            lp = RL.completion_logps(self.model, torch.from_numpy(ids), torch.from_numpy(att),
                                     torch.from_numpy(cid), P)
            for b, (p, c) in enumerate(((p1, c1), (p2, c2))):
                seq = torch.tensor([p + c])
                logits = self.model(seq, torch.ones_like(seq))[0].float()
                ref = torch.log_softmax(logits, -1)
                for j, t in enumerate(c):
                    self.assertAlmostEqual(float(lp[b, j]), float(ref[len(p) - 1 + j, t]), places=3,
                                           msg=f"样本 {b} 位置 {j}")
        self.assertEqual(cmk[1].tolist(), [1, 1, 1, 1, 0])

    def test_one_step_raises_positive_advantage_completion(self):
        """一次 GRPO 更新后，优势为正的候选概率上升、为负的下降。"""
        m = MiniOneRec(QWEN)
        m.resize(len(self.tok))
        p = D.prompt_ids(self.tok, [self.per_item[1]])
        good = D.target_ids(self.tok, self.per_item[4])[0]
        bad = D.target_ids(self.tok, self.per_item[2])[0]
        ids, att, cid, cmk, P = RL.build_pc([p, p], [good, bad], self.tok.pad_token_id)
        t = [torch.from_numpy(x) for x in (ids, att, cid, cmk)]

        def seq_logp():
            with torch.no_grad():
                lp = RL.completion_logps(m, t[0], t[1], t[2], P)
            return (lp * t[3]).sum(1)

        before = seq_logp()
        opt = torch.optim.SGD(m.parameters(), lr=1e-3)
        m.train()
        lp = RL.completion_logps(m, t[0], t[1], t[2], P)
        loss, _, _ = RL.grpo_loss(lp, lp.detach(), torch.tensor([1.0, -1.0]), t[3], beta=0.0, denom=2.0)
        loss.backward()
        opt.step()
        after = seq_logp()
        self.assertGreater(float(after[0]), float(before[0]))
        self.assertLess(float(after[1]), float(before[1]))


class TestReference(unittest.TestCase):
    def test_sync_ref_mixup(self):
        """Near cancellation requires an absolute tolerance at float32 precision."""
        policy, ref = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        with torch.no_grad():
            policy.weight.copy_(torch.tensor([[0.4, -0.3], [0.1, 0.5]]))
            ref.weight.copy_(torch.tensor([[-0.6, -0.5], [0.3, 0.2]]))
        expected = 0.6 * policy.weight.double() + 0.4 * ref.weight.double()
        RL.sync_ref(ref, policy, 0.6)
        torch.testing.assert_close(ref.weight.double(), expected, rtol=1e-6,
                                   atol=torch.finfo(torch.float32).eps)


@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestRLSmoke(unittest.TestCase):
    def test_rl_script_runs_from_sft_checkpoint(self):
        """先跑 1 轮 SFT 得到检查点，再从它开始跑 RL：日志完整、无效率 0、第 0 步 valid 等于 SFT 的最终 valid。"""
        from minionerec.train import main as sft_main
        from tests.test_sasrec import make_tiny

        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        make_tiny(root)
        wr_meta(root)
        semid = os.path.join(root, "semid")
        os.makedirs(semid)
        wr_semid(semid, SID[:5], VOCAB)
        sft_out = os.path.join(root, "sft")
        sft = sft_main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN, "--out", sft_out,
                        "--epochs", "1", "--batch_size", "2", "--grad_ckpt", "0", "--device", "cpu",
                        "--ks", "1,2", "--latency_iters", "1", "--seed", "0"])
        out = os.path.join(root, "rl")
        summ = RL.main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN,
                        "--sft_ckpt", os.path.join(sft_out, "best.pt"), "--out", out,
                        "--group", "4", "--prompts_per_step", "2", "--micro_prompts", "1", "--epochs", "1",
                        "--align_ratio", "0.5", "--device", "cpu", "--ks", "1,2", "--latency_iters", "1",
                        "--probe_n", "2", "--log_every", "1", "--seed", "0", "--skip_zero_adv", "0"])
        logs = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
        ev = [r["event"] for r in logs]
        for e in ("rl_data", "rl_step", "epoch", "final_test", "done"):
            self.assertIn(e, ev)
        ep0 = [r for r in logs if r["event"] == "epoch" and r["step"] == 0][0]
        self.assertAlmostEqual(ep0["valid"]["ndcg@2"], sft["results"]["valid"]["overall"]["ndcg@2"], places=9,
                               msg="RL 第 0 步的 valid 必须等于 SFT 检查点的 valid（检查点加载正确）")
        self.assertEqual(summ["results"]["test"]["validity"]["invalid_rate"], 0.0)
        steps = [r for r in logs if r["event"] == "rl_step"]
        self.assertTrue(all(np.isfinite(r["loss"]) for r in steps))
        self.assertGreater(summ["cost"]["rollout_sec"], 0)

    def test_freeze_sid_plus_last_shrinks_optimizer(self):
        """RL 阶段的部分冻结：日志里的可训练参数和 cost 都要反映冻结，且训练能跑通。

        冻结只在策略模型上做；参考模型仍保留完整参数（它只做前向）。优化器按 requires_grad 收参，
        所以冻结后优化器变小，但 loss/评测路径不变。
        """
        from minionerec.train import main as sft_main
        from tests.test_sasrec import make_tiny

        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        make_tiny(root)
        wr_meta(root)
        semid = os.path.join(root, "semid")
        os.makedirs(semid)
        wr_semid(semid, SID[:5], VOCAB)
        sft_out = os.path.join(root, "sft")
        sft_main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN, "--out", sft_out,
                  "--epochs", "1", "--batch_size", "2", "--grad_ckpt", "0", "--device", "cpu",
                  "--ks", "1,2", "--latency_iters", "1", "--seed", "0"])
        out = os.path.join(root, "rl")
        summ = RL.main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN,
                        "--sft_ckpt", os.path.join(sft_out, "best.pt"), "--out", out,
                        "--group", "4", "--prompts_per_step", "2", "--micro_prompts", "1", "--epochs", "1",
                        "--align_ratio", "0", "--device", "cpu", "--ks", "1,2", "--latency_iters", "1",
                        "--probe_n", "2", "--log_every", "1", "--seed", "0", "--skip_zero_adv", "0",
                        "--beta", "0", "--freeze_mode", "sid+last", "--freeze_last", "1"])
        logs = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
        m = [r for r in logs if r["event"] == "model"][0]
        self.assertEqual(m["freeze"]["mode"], "sid+last")
        self.assertEqual(m["freeze"]["n_last"], 1)
        self.assertLess(m["trainable_params"], m["params"])
        self.assertAlmostEqual(m["trainable_frac"], m["trainable_params"] / m["params"], places=3)
        self.assertEqual(summ["cost"]["trainable_params"], m["trainable_params"])
        self.assertEqual(summ["cost"]["freeze"]["mode"], "sid+last")
        # 冻结不影响训练本身
        self.assertEqual(summ["results"]["test"]["validity"]["invalid_rate"], 0.0)
        steps = [r for r in logs if r["event"] == "rl_step"]
        self.assertTrue(all(np.isfinite(r["loss"]) for r in steps))

    def test_no_freeze_keeps_all_params_trainable(self):
        """默认（--freeze_mode none）必须保持与官方一致的全参数训练。"""
        from minionerec.train import main as sft_main
        from tests.test_sasrec import make_tiny

        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        make_tiny(root)
        wr_meta(root)
        semid = os.path.join(root, "semid")
        os.makedirs(semid)
        wr_semid(semid, SID[:5], VOCAB)
        sft_out = os.path.join(root, "sft")
        sft_main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN, "--out", sft_out,
                  "--epochs", "1", "--batch_size", "2", "--grad_ckpt", "0", "--device", "cpu",
                  "--ks", "1,2", "--latency_iters", "1", "--seed", "0"])
        out = os.path.join(root, "rl")
        RL.main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN,
                 "--sft_ckpt", os.path.join(sft_out, "best.pt"), "--out", out,
                 "--group", "2", "--prompts_per_step", "2", "--micro_prompts", "1", "--epochs", "1",
                 "--align_ratio", "0", "--device", "cpu", "--ks", "1,2", "--latency_iters", "1",
                 "--probe_n", "2", "--log_every", "1", "--seed", "0", "--skip_zero_adv", "0",
                 "--beta", "0"])
        m = [json.loads(l) for l in open(os.path.join(out, "log.jsonl")) if '"model"' in l][0]
        self.assertEqual(m["freeze"]["mode"], "none")
        self.assertEqual(m["trainable_params"], m["params"])


try:
    import peft as _peft          # noqa: F401
    HAS_PEFT = True
except Exception:                 # noqa: BLE001
    HAS_PEFT = False


@unittest.skipUnless(os.path.isdir(QWEN) and HAS_PEFT, "本机没有 Qwen2.5-0.5B 或没装 peft")
class TestRLLoRA(unittest.TestCase):
    """RL 也走 LoRA：从合并后的 SFT 检查点出发，可训练集合一致，第 0 步与 SFT 等价。"""

    def _sft(self, root):
        from minionerec.train import main as sft_main
        from tests.test_sasrec import make_tiny
        make_tiny(root)
        wr_meta(root)
        semid = os.path.join(root, "semid")
        os.makedirs(semid)
        wr_semid(semid, SID[:5], VOCAB)
        out = os.path.join(root, "sft")
        sft = sft_main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN, "--out", out,
                        "--epochs", "1", "--batch_size", "2", "--grad_ckpt", "0", "--device", "cpu",
                        "--ks", "1,2", "--latency_iters", "1", "--seed", "0", "--lora_rank", "8"])
        return sft, semid, os.path.join(out, "best_merged.pt")

    def test_rl_from_merged_lora_checkpoint(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        sft, semid, merged = self._sft(root)
        self.assertTrue(os.path.exists(merged), "SFT 必须产出 best_merged.pt")
        out = os.path.join(root, "rl")
        summ = RL.main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN,
                        "--sft_ckpt", merged, "--out", out,
                        "--group", "4", "--prompts_per_step", "2", "--micro_prompts", "1", "--epochs", "1",
                        "--align_ratio", "0", "--device", "cpu", "--ks", "1,2", "--latency_iters", "1",
                        "--probe_n", "2", "--log_every", "1", "--seed", "0", "--skip_zero_adv", "0",
                        # beta>0 才建参考模型，ref_sync_steps=1 让每一步都走 sync_ref：
                        # 这是实测 step 512 崩溃的那条路径，本地必须覆盖到
                        "--beta", "1e-3", "--ref_sync_steps", "1", "--lora_rank", "8"])
        logs = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
        m = [r for r in logs if r["event"] == "model"][0]
        self.assertEqual(m["freeze"]["mode"], "lora")
        self.assertTrue(m["freeze"]["train_sid"])
        self.assertLess(m["trainable_params"], m["params"])
        self.assertEqual(summ["cost"]["freeze"]["mode"], "lora")
        # 合并后的检查点加载进适配器模型后，策略与 SFT 完全一致
        ep0 = [r for r in logs if r["event"] == "epoch" and r["step"] == 0][0]
        self.assertAlmostEqual(ep0["valid"]["ndcg@2"], sft["results"]["valid"]["overall"]["ndcg@2"], places=9,
                               msg="第 0 步必须等于 SFT 的最终指标（合并 + 重挂适配器）")
        # best_step=0 时回退的是带适配器的起点快照，而不是合并后的普通检查点
        self.assertTrue(os.path.exists(os.path.join(out, "init.pt")))
        self.assertEqual(summ["results"]["test"]["validity"]["invalid_rate"], 0.0)
        steps = [r for r in logs if r["event"] == "rl_step"]
        self.assertTrue(all(np.isfinite(r["loss"]) for r in steps))

    def test_sync_ref_pairs_by_name_under_lora(self):
        """LoRA 下策略与参考模型的参数个数不同，按名配对才不会错位。"""
        from tests.test_minionerec import QWEN as Q, SID as S, VOCAB as V, wr_semid as ws
        import tempfile as tf
        from minionerec.model import MiniOneRec

        tmp = tf.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        ws(tmp, S, V)
        _, toks, _ = D.load_sid(tmp)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(Q)
        lo, _, _ = D.add_sid_tokens(tok, toks)

        def mk():
            m = MiniOneRec(Q)
            m.resize(len(tok))
            m.attach_lora(8, 16, 0.0, ["q_proj", "v_proj"], sid_lo=lo)
            return m

        a, b = mk(), mk()
        # 把一个适配器改掉，确认同步真的按名字作用到了对应张量上
        with torch.no_grad():
            nb = dict(b.named_parameters())
            key = [k for k in nb if "layers.0.self_attn.q_proj.lora_B" in k][0]
            nb[key].add_(1.0)
            na = dict(a.named_parameters())
            before = float(na[key].abs().sum())
        RL.sync_ref(a, b, 0.6)
        after = dict(a.named_parameters())
        self.assertNotEqual(float(after[key].abs().sum()), before, "被改动的适配器应参与同步")
        # 没改的层保持不变
        self.assertTrue(torch.equal(after[key], nb[key] * 0.6), "ref = 0.6*policy + 0.4*ref（ref 侧原为 0）")
        # 参数个数确实不同，zip 会错位——这里必须抛错而不是静默损坏
        plain = MiniOneRec(Q)
        plain.resize(len(tok))
        with self.assertRaises(RuntimeError):
            RL.sync_ref(plain, a, 0.6)

    def test_lora_conflicts_with_freeze_mode(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        sft, semid, merged = self._sft(root)
        with self.assertRaises(SystemExit):
            RL.main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN,
                     "--sft_ckpt", merged, "--out", os.path.join(root, "o2"),
                     "--group", "2", "--prompts_per_step", "2", "--micro_prompts", "1", "--epochs", "1",
                     "--align_ratio", "0", "--device", "cpu", "--ks", "1", "--latency_iters", "1",
                     "--seed", "0", "--lora_rank", "8", "--freeze_mode", "sid"])


if __name__ == "__main__":
    unittest.main()
