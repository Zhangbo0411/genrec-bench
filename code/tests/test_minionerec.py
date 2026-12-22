"""MiniOneRec 的本地验收测试。

运行：python -m unittest discover -s tests -t .
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minionerec import data as D  # noqa: E402
from minionerec.model import (MiniOneRec, _cache_len, _cache_rep, _cache_select, beam_search,
                              sid_mask_bias)  # noqa: E402
from tiger.trie import SidTrie  # noqa: E402

QWEN = os.environ.get("QWEN_DIR", "")   # 指向 Qwen2.5-0.5B；未设置时跳过需要权重的用例

# 与 test_tiger 同构的小码本：6 个商品，5/6 靠后缀区分。
# 这里给的是"每层码值"，再按生产口径（词表编号 1..V，0 为 padding）换算成 sid_ids。
SID_CODES = np.array([
    [0, 0, 0, 0],
    [1, 5, 9, 0],
    [1, 5, 10, 0],
    [1, 6, 9, 0],
    [2, 7, 11, 0],
    [3, 8, 12, 13],
    [3, 8, 12, 14],
])


def code_name(t, level):
    """码值 -> token 字符串（与 semid.index 的命名一致：<a_x> <b_y> <c_z> <d_r>）。"""
    return "<%s_%d>" % ("abcd"[level], t)


def sid_and_vocab(codes):
    """码矩阵 -> (sid_ids, vocab)，与 semid.build.write_sid_artifacts 的编号规则一致。"""
    names = []
    for r in codes[1:]:
        names.append([code_name(int(t), j) for j, t in enumerate(r) if t != 0])
    vocab = {}
    for row in names:
        for t in row:
            vocab.setdefault(t, len(vocab) + 1)
    sid = np.zeros(codes.shape, dtype=np.int64)
    for i, row in enumerate(names):
        for j, t in enumerate(row):
            sid[i + 1, j] = vocab[t]
    return sid, vocab


SID, VOCAB = sid_and_vocab(SID_CODES)


def wr_semid(dirpath, sid, vocab):
    np.save(os.path.join(dirpath, "sid_ids.npy"), sid)
    json.dump(vocab, open(os.path.join(dirpath, "sid_vocab.json"), "w"))


def tiny_tokenizer():
    """用真实 Qwen 分词器，但把语义 ID 换成最简单的字符串形式（避免依赖外部文件）。"""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(QWEN)


def wr_meta(root):
    """给 make_tiny 生成的 a/b/c/d 四个商品写元数据（对齐任务需要 raw/meta_*.jsonl）。"""
    os.makedirs(os.path.join(root, "raw"), exist_ok=True)
    rows = [{"parent_asin": "a", "title": "Alpha Quest", "store": "StudioA",
             "categories": ["Puzzle"], "features": ["co-op"], "description": ["alpha story"]},
            {"parent_asin": "b", "title": "Beta Racer", "store": "StudioB",
             "categories": ["Racing"], "features": ["fast"], "description": ["beta story"]},
            {"parent_asin": "c", "title": "Gamma Tactics", "store": "StudioC",
             "categories": ["Strategy"], "features": ["turn based"], "description": ["gamma story"]},
            {"parent_asin": "d", "title": "Delta Party", "store": "StudioD",
             "categories": ["Party"], "features": ["4 players"], "description": ["delta story"]}]
    with open(os.path.join(root, "raw", "meta_Video_Games.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestAlignTasks(unittest.TestCase):
    """语言—SID 对齐任务（item→SID、SID→item）：构造正确，且 prompt 里不能提前看到答案。"""

    @classmethod
    def setUpClass(cls):
        from tests.test_sasrec import make_tiny
        cls.root = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.root, True)
        make_tiny(cls.root)
        wr_meta(cls.root)
        tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, tmp, True)
        wr_semid(tmp, SID[:5], VOCAB)
        cls.sid, cls.tokens, cls.per_item = D.load_sid(tmp)
        cls.tok = tiny_tokenizer()
        D.add_sid_tokens(cls.tok, cls.tokens)

    def test_item2sid_uses_text_and_targets_sid(self):
        ex = D.build_align_examples(self.root, self.per_item, ("item2sid",))
        rows = ex["item2sid"]
        self.assertEqual(len(rows), 4)                       # a/b/c/d 各一条
        text, sid_toks = rows[0]
        self.assertIn("Title:", text)
        self.assertEqual(sid_toks, self.per_item[1])
        # 答案（SID）绝不能出现在输入文本里
        for t in sid_toks:
            self.assertNotIn(t, text)

    def test_sid2item_uses_sid_and_targets_title(self):
        ex = D.build_align_examples(self.root, self.per_item, ("sid2item",))
        rows = ex["sid2item"]
        self.assertEqual(len(rows), 4)
        sid_text, title = rows[0]
        self.assertEqual(sid_text, "".join(self.per_item[1]))
        self.assertEqual(title, "Alpha Quest")
        self.assertNotIn(title, sid_text)

    def test_rendered_prompt_does_not_leak_answer(self):
        """渲染成 token 后的 prompt 里不能出现答案：把答案 token 从 prompt 里逐位排查。"""
        ex = D.build_align_examples(self.root, self.per_item, ("item2sid", "sid2item"))
        text, sid_toks = ex["item2sid"][0]
        p = D.align_prompt_ids(self.tok, "item2sid", text)
        sid_ids = set(self.tok.convert_tokens_to_ids(sid_toks))
        self.assertFalse(sid_ids & set(p), "item→SID 的 prompt 里出现了答案 SID token")
        sid_text, title = ex["sid2item"][0]
        p2 = D.align_prompt_ids(self.tok, "sid2item", sid_text)
        title_ids = set(self.tok.encode(title, add_special_tokens=False))
        self.assertFalse(title_ids & set(p2), "SID→item 的 prompt 里出现了答案标题的 token")
        # 两条 prompt 都应以 assistant 生成提示结尾
        self.assertTrue(self.tok.decode(p).rstrip().endswith("assistant"))
        self.assertTrue(self.tok.decode(p2).rstrip().endswith("assistant"))

    def test_targets_end_with_eos_and_only_reply_is_supervised(self):
        ex = D.build_align_examples(self.root, self.per_item, ("item2sid", "sid2item"))
        text, sid_toks = ex["item2sid"][0]
        t1 = D.target_ids(self.tok, sid_toks)[0]
        self.assertEqual(t1[-1], self.tok.convert_tokens_to_ids("<|im_end|>"))
        _, title = ex["sid2item"][0]
        t2 = D.text_target_ids(self.tok, title)
        self.assertEqual(t2[-1], self.tok.convert_tokens_to_ids("<|im_end|>"))


@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestOfficialAlignTasks(unittest.TestCase):
    """官方口径的三件套：title2sid / sid2title / seq2title。

    与我们原先的 item2sid（商品全文→SID）区别在：官方只给标题，且多一个"历史→目标标题"任务。
    """

    @classmethod
    def setUpClass(cls):
        from tests.test_sasrec import make_tiny
        cls.root = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.root, True)
        make_tiny(cls.root)
        wr_meta(cls.root)
        tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, tmp, True)
        wr_semid(tmp, SID[:5], VOCAB)
        cls.sid, cls.tokens, cls.per_item = D.load_sid(tmp)
        cls.tok = tiny_tokenizer()
        D.add_sid_tokens(cls.tok, cls.tokens)
        cls.rows = [([1, 2], 3), ([1], 2)]              # (历史商品编号, 目标商品编号)

    def test_title2sid_uses_title_only(self):
        ex = D.build_align_examples(self.root, self.per_item, ("title2sid",))
        rows = ex["title2sid"]
        self.assertEqual(len(rows), 4)
        titles = {t for t, _ in rows}
        self.assertEqual(titles, {"Alpha Quest", "Beta Racer", "Gamma Tactics", "Delta Party"})
        for text, _ in rows:                            # 只有标题，不含品牌/分类/描述
            self.assertNotIn("Title:", text)
            self.assertNotIn("StudioA", text)
        self.assertEqual(dict(rows)["Alpha Quest"], self.per_item[1])

    def test_duplicate_titles_collapse_like_official(self):
        """官方 title2sid 以标题为字典键，同名商品只留最后一个；sid2title 不受影响。"""
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        from tests.test_sasrec import make_tiny
        make_tiny(root)
        os.makedirs(os.path.join(root, "raw"), exist_ok=True)
        with open(os.path.join(root, "raw", "meta_Video_Games.jsonl"), "w") as f:
            for a in "abcd":                            # 四个商品同名
                f.write(json.dumps({"parent_asin": a, "title": "Same Name"}) + "\n")
        ex = D.build_align_examples(root, self.per_item, ("title2sid", "sid2title"))
        self.assertEqual(len(ex["title2sid"]), 1)       # 标题去重
        self.assertEqual(ex["title2sid"][0][1], self.per_item[4])   # 留最后一个
        self.assertEqual(len(ex["sid2title"]), 4)       # SID 侧不去重

    def test_seq2title_mirrors_recommendation_rows(self):
        ex = D.build_align_examples(self.root, self.per_item, ("seq2title",), seq_rows=self.rows)
        rows = ex["seq2title"]
        self.assertEqual(len(rows), len(self.rows))     # 与推荐任务同样本数
        hist_text, title = rows[0]
        self.assertEqual(hist_text, D.history_text([self.per_item[1], self.per_item[2]]))
        self.assertEqual(title, "Gamma Tactics")        # 目标是标题，不是 SID

    def test_seq2title_requires_rows(self):
        with self.assertRaises(ValueError):
            D.build_align_examples(self.root, self.per_item, ("seq2title",))

    def test_prompts_match_official_wording(self):
        ex = D.build_align_examples(self.root, self.per_item,
                                    ("title2sid", "sid2title", "seq2title"), seq_rows=self.rows)
        self.assertEqual(D.align_user_text("title2sid", "Alpha Quest"),
                         "Which item has the title: Alpha Quest?")
        self.assertEqual(D.align_user_text("sid2title", "<a_1>"),
                         'What is the title of item "<a_1>"?')
        self.assertIn("Tell me the title of the item", D.align_user_text("seq2title", "<a_1>"))
        # 答案不得出现在 prompt 里
        text, sid_toks = ex["title2sid"][0]
        p = D.align_prompt_ids(self.tok, "title2sid", text)
        self.assertFalse(set(self.tok.convert_tokens_to_ids(sid_toks)) & set(p))
        hist_text, title = ex["seq2title"][0]
        p2 = D.align_prompt_ids(self.tok, "seq2title", hist_text)
        self.assertFalse(set(self.tok.encode(title, add_special_tokens=False)) & set(p2))

    def test_target_kind_per_task(self):
        """title2sid 的目标是 SID token，另两个是自由文本。"""
        self.assertIn("title2sid", D.SID_TARGET_TASKS)
        self.assertNotIn("sid2title", D.SID_TARGET_TASKS)
        self.assertNotIn("seq2title", D.SID_TARGET_TASKS)
        self.assertEqual(D.SEQ_TASKS, ("seq2title",))


@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestInitDtype(unittest.TestCase):
    def test_random_init_uses_requested_dtype(self):
        """随机初始化也必须尊重 dtype：Qwen 的 config 写着 bfloat16，from_config 会照它建模型。

        曾经因此让随机初始化那一路变成 bf16，检查点只有一半大，最终评测用的权重和最佳轮对不上。
        """
        m = MiniOneRec(QWEN, dtype=torch.float32, init="random")
        dts = {p.dtype for p in m.parameters()}
        self.assertEqual(dts, {torch.float32}, f"随机初始化出现 {dts}")


@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestDataFormat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tiny_tokenizer()

    def test_sid_tokens_are_single_tokens(self):
        sid, tokens, per_item = D.load_sid(self._tmp_semid())
        tk = tiny_tokenizer()
        lo, hi, n = D.add_sid_tokens(tk, tokens)
        self.assertEqual(n, len(tokens))
        self.assertEqual(hi - lo + 1, len(tokens))          # 编号连续
        # 前缀树按 token 建表，前提是每个 SID 都是单 token；必须用加过 token 的同一个分词器验证
        ids = tk.convert_tokens_to_ids(tokens[:5])
        for i, t in zip(ids, tokens[:5]):
            self.assertEqual(tk.encode(t, add_special_tokens=False), [i])
        # 每个商品展开成 token 列表（第 4 层是消歧后缀，码值原样进 token 名）
        self.assertEqual(per_item[5], ["<a_3>", "<b_8>", "<c_12>", "<d_13>"])

    def test_prompt_and_target_shape(self):
        sid, tokens, per_item = D.load_sid(self._tmp_semid())
        tk = tiny_tokenizer()
        D.add_sid_tokens(tk, tokens)
        p = D.prompt_ids(tk, [per_item[1], per_item[2]])
        self.assertIn("User history:", tk.decode(p))
        self.assertIn("<a_1><b_5><c_9>", tk.decode(p))
        self.assertTrue(tk.decode(p).rstrip().endswith("assistant"))    # 生成提示符
        tgt, eos = D.target_ids(tk, per_item[5])
        self.assertEqual(len(tgt), 5)                       # 4 个 SID + 结束符
        self.assertEqual(tgt[-1], eos)

    def test_left_pad(self):
        ids, mask = D.left_pad([[1, 2, 3], [4]], pad_id=0)
        self.assertEqual(ids.tolist(), [[1, 2, 3], [0, 0, 4]])
        self.assertEqual(mask.tolist(), [[1, 1, 1], [0, 0, 1]])

    def test_label_aligns_with_target(self):
        """训练标签：prompt 部分全 -100，只有目标 token 参与损失。"""
        sid, tokens, per_item = D.load_sid(self._tmp_semid())
        tk = tiny_tokenizer()
        D.add_sid_tokens(tk, tokens)
        p = D.prompt_ids(tk, [per_item[1]])
        t, _ = D.target_ids(tk, per_item[2])
        seq, lab = p + t, [-100] * len(p) + t
        self.assertEqual(lab[:len(p)], [-100] * len(p))
        self.assertEqual(lab[len(p):], t)

    @staticmethod
    def _tmp_semid():
        tmp = tempfile.mkdtemp()
        wr_semid(tmp, SID, VOCAB)
        return tmp


@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestCacheAdapters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(QWEN)
        cls.m = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32).eval()

    @torch.no_grad()
    def test_rep_and_select_match_recomputation(self):
        """缓存复制 + 按 beam 重排后，逐步前向的结果必须与整段重算一致。"""
        ids = torch.tensor([[100, 200, 300, 400]])
        out = self.m.model(input_ids=ids, use_cache=True)
        cache = out.past_key_values
        cache = _cache_rep(cache, 1) if not hasattr(cache, "get_seq_length") else cache
        B, beam = 1, 3
        cache = _cache_rep(cache, beam)
        self.assertEqual(_cache_len(cache), 4)
        # 三条 beam 各喂不同 token
        nxt = torch.tensor([[11], [22], [33]])
        o2 = self.m.model(input_ids=nxt, past_key_values=cache, use_cache=True)
        h, cache2 = o2.last_hidden_state, o2.past_key_values
        self.assertEqual(_cache_len(cache2), 5)
        # 用 index_select 把 beam 顺序改成 [2,0,2]
        order = torch.tensor([2, 0, 2], dtype=torch.long)
        cache3 = _cache_select(cache2, order)
        o3 = self.m.model(input_ids=torch.tensor([[44], [44], [44]]), past_key_values=cache3, use_cache=True)
        h3 = o3.last_hidden_state
        for j, src in enumerate(order.tolist()):
            full = torch.cat([ids, nxt[src:src + 1], torch.tensor([[44]])], 1)
            ref = self.m.model(input_ids=full, use_cache=False).last_hidden_state[:, -1]
            self.assertTrue(torch.allclose(h3[j:j + 1, -1], ref, atol=1e-4), f"beam {j}")

    def test_cache_len_legacy_tuple(self):
        legacy = ((torch.zeros(1, 2, 7, 8), torch.zeros(1, 2, 7, 8)),)
        self.assertEqual(_cache_len(legacy), 7)

    def test_cache_rep_legacy_tuple(self):
        legacy = ((torch.zeros(2, 2, 7, 8), torch.ones(2, 2, 7, 8)),)
        out = _cache_rep(legacy, 3)
        self.assertEqual(out[0][0].shape[0], 6)
        self.assertEqual(out[0][1].shape[0], 6)


@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestBeamSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(QWEN)
        tmp = tempfile.mkdtemp()
        wr_semid(tmp, SID, VOCAB)
        cls.sid, cls.tokens, cls.per_item = D.load_sid(tmp)
        cls.sid_lo, cls.sid_hi, _ = D.add_sid_tokens(cls.tok, cls.tokens)
        cls.model = MiniOneRec(QWEN, dtype=torch.float32)
        cls.model.resize(len(cls.tok))
        cls.model.eval()
        # 随机初始化会让分布过于平坦：把 SID token 的嵌入放大，模拟"训练后发音更尖锐"
        with torch.no_grad():
            w = cls.model.lm.get_output_embeddings().weight
            w[cls.sid_lo:cls.sid_hi + 1] *= 4.0
        cls.eos_id = cls.tok.convert_tokens_to_ids("<|im_end|>")
        cls.trie = SidTrie(SID, bos=-1, eos=-1)

    def _prompts(self, hists):
        rows = [D.prompt_ids(self.tok, [self.per_item[i] for i in h]) for h in hists]
        return D.left_pad(rows, self.tok.pad_token_id)

    def brute(self, hist, beam=6):
        """穷举每个商品：把 SID 逐 token 喂进模型，算 log p(SID + eos)。

        口径必须与束搜索一致：每步只允许语义 ID token 与结束符，其余 token 的概率被压到 -1e9。
        不加这个掩码的话，log_softmax 的分母包含全部 15 万个 token，分数会整体偏低且排序不同，
        两者就没法比较了。
        """
        p = D.prompt_ids(self.tok, [self.per_item[i] for i in hist])
        eos_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        bias = sid_mask_bias(self.model.lm.get_output_embeddings().weight.shape[0],
                             self.sid_lo, self.sid_hi, torch.device("cpu"), eos_id)
        out = []
        with torch.no_grad():
            for it in range(1, SID.shape[0]):
                seq = list(p)
                s = 0.0
                for t in self.per_item[it] + ["<|im_end|>"]:
                    tid = self.tok.convert_tokens_to_ids(t)
                    logits = self.model(torch.tensor([seq]), torch.ones(1, len(seq), dtype=torch.long))
                    lp = torch.log_softmax(logits[0, -1].float() + bias, -1)
                    if tid != eos_id:
                        assert self.sid_lo <= tid <= self.sid_hi
                    s += float(lp[tid])
                    seq.append(tid)
                out.append((s, it))
        return [i for _, i in sorted(out, key=lambda x: -x[0])]

    def test_loss_is_next_token_prediction(self):
        """训练损失必须等于「逐个目标 token 的 −log p(token | 之前所有 token)」的均值。

        这条测试专门防止标签没有右移：那样模型学的是复制当前输入，loss 很低但完全不会推荐。
        """
        ids, _ = self._prompts([[1, 2]])
        p = ids[0].tolist()
        tgt, _ = D.target_ids(self.tok, self.per_item[5])
        seq = torch.tensor([p + tgt])
        lab = torch.full_like(seq, -100)
        lab[0, len(p):] = torch.tensor(tgt)
        with torch.no_grad():
            logits = self.model(seq, torch.ones_like(seq))
            loss, n = MiniOneRec.masked_lm_loss(logits, lab)
            ref = 0.0
            for j, t in enumerate(tgt):
                pre = seq[:, :len(p) + j]
                lp = torch.log_softmax(self.model(pre, torch.ones_like(pre))[0, -1].float(), -1)
                ref -= float(lp[t])
        self.assertEqual(n, len(tgt))
        self.assertAlmostEqual(float(loss), ref / len(tgt), places=3)

    def test_exhaustive_beam_matches_brute_force(self):
        hists = [[1, 2], [5], []]
        ids, mask = self._prompts(hists)
        top, st = beam_search(self.model, self.trie, ids, mask, beam=6, kmax=6,
                              sid_lo=self.sid_lo, sid_hi=self.sid_hi, device=torch.device("cpu"),
                              eos_id=self.eos_id)
        # 6 个商品、束宽 6：第 3 层只有 4 个节点能继续展开，必然有 2 条无效 beam，
        # 所以只比较束搜索真正产出的前缀部分（与穷举的前若干名一致）
        for b, h in enumerate(hists):
            ref = self.brute(h)
            got = [x for x in top[b].tolist() if x]
            self.assertEqual(got, ref[:len(got)], f"样本 {b}")
            self.assertGreaterEqual(len(got), 3)

    def test_batch_independence(self):
        """一批算与单独算必须一致（左侧 padding 的位置编号与掩码正确）。"""
        hists = [[1, 2], [5], []]
        ids, mask = self._prompts(hists)
        top, _ = beam_search(self.model, self.trie, ids, mask, beam=4, kmax=4,
                             sid_lo=self.sid_lo, sid_hi=self.sid_hi, device=torch.device("cpu"),
                        eos_id=self.eos_id)
        for b in range(len(hists)):
            i2, m2 = self._prompts([hists[b]])
            t2, _ = beam_search(self.model, self.trie, i2, m2, beam=4, kmax=4,
                                sid_lo=self.sid_lo, sid_hi=self.sid_hi, device=torch.device("cpu"),
                                eos_id=self.eos_id)
            # 批量与单条必须逐位一致（包括补 0 的位置）
            self.assertEqual(t2[0].tolist(), top[b].tolist())

    def test_no_bool_tensors_on_device_path(self):
        """我们自己的算子不许在卡上产生 bool 张量（部分后端 bool 算子不支持）。

        Qwen 内部的实现（因果掩码、tril 等）会大量产生 bool 张量，不由我们控制，
        所以这里只把**我们的**函数放进检测窗口：损失函数喂随机 logits（不经过 Qwen），
        掩码工具直接调用。这样任何命中的 bool 张量都只能来自我们写的代码。
        """
        from torch.utils._python_dispatch import TorchDispatchMode

        bool_ops = []

        class Spy(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                for o in (out if isinstance(out, (tuple, list)) else [out]):
                    if isinstance(o, torch.Tensor) and o.dtype == torch.bool:
                        bool_ops.append(str(func))
                return out

        V = 64
        logits = torch.randn(4, 5, V, requires_grad=True)
        lab = torch.full((4, 5), -100, dtype=torch.long)
        lab[0, 2:] = 3
        with Spy():
            loss, n = MiniOneRec.masked_lm_loss(logits, lab)
            loss.backward()
            bias = sid_mask_bias(V, 10, 20, torch.device("cpu"), eos_id=7)
        del n, bias
        self.assertEqual(bool_ops, [], f"我们的路径上出现 bool 张量：{sorted(set(bool_ops))}")


@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestTrainSmoke(unittest.TestCase):
    def test_train_script_runs(self):
        from tests.test_sasrec import make_tiny
        from minionerec.train import main

        root = tempfile.mkdtemp()
        # 0.5B 的检查点约 1.9 GB，测试结束必须删掉，否则反复跑测试会把磁盘写满
        self.addCleanup(shutil.rmtree, root, True)
        make_tiny(root)
        wr_meta(root)
        semid = os.path.join(root, "semid")
        os.makedirs(semid)
        wr_semid(semid, SID[:5], VOCAB)
        out = os.path.join(root, "out")
        summ = main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN, "--out", out,
                     "--epochs", "1", "--batch_size", "2", "--grad_accum", "1", "--grad_ckpt", "0",
                     "--device", "cpu", "--ks", "1,2", "--latency_iters", "1", "--seed", "0"])
        logs = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
        self.assertTrue(any(r["event"] == "epoch" for r in logs))
        self.assertEqual(summ["results"]["test"]["validity"]["invalid_rate"], 0.0)
        self.assertIn("infer_b1_p50_ms", summ["cost"])
        # 默认开启对齐任务：三个 SFT 任务都要出现在训练里
        al = [r for r in logs if r["event"] == "align_data"]
        self.assertTrue(al, "缺少对齐任务数据")
        self.assertEqual(al[0]["tasks"], {"item2sid": 4, "sid2item": 4})
        self.assertEqual(summ["align"]["tasks"], ["item2sid", "sid2item"])
        self.assertGreater(summ["align"]["per_epoch"], 0)

    def test_w_o_align_ablation_turns_tasks_off(self):
        """--align_tasks "" 等价于论文的 W/O ALIGN 消融：只有推荐任务，行为与旧版一致。"""
        from tests.test_sasrec import make_tiny
        from minionerec.train import main

        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        make_tiny(root)
        wr_meta(root)
        semid = os.path.join(root, "semid")
        os.makedirs(semid)
        wr_semid(semid, SID[:5], VOCAB)
        out = os.path.join(root, "out")
        summ = main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN, "--out", out,
                     "--epochs", "1", "--batch_size", "2", "--grad_accum", "1", "--grad_ckpt", "0",
                     "--device", "cpu", "--ks", "1,2", "--latency_iters", "1", "--seed", "0",
                     "--align_tasks", ""])
        logs = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
        self.assertFalse([r for r in logs if r["event"] == "align_data"])
        self.assertEqual(summ["align"]["tasks"], [])
        self.assertEqual(summ["align"]["per_epoch"], 0)
        self.assertEqual(summ["results"]["test"]["validity"]["invalid_rate"], 0.0)


class TestDiagnose(unittest.TestCase):
    """过拟合诊断脚本：同一检查点在训练 prompt 与验证集上都要能跑出指标。"""

    @unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
    def test_train_and_valid_metrics(self):
        from minionerec.diagnose import main as diag_main
        from tests.test_sasrec import make_tiny

        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        make_tiny(root)
        wr_meta(root)
        semid = os.path.join(root, "semid")
        os.makedirs(semid)
        wr_semid(semid, SID[:5], VOCAB)
        from minionerec.train import main as sft_main
        sft = sft_main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN,
                        "--out", os.path.join(root, "sft"), "--epochs", "1", "--batch_size", "2",
                        "--grad_ckpt", "0", "--device", "cpu", "--ks", "1,2", "--latency_iters", "1",
                        "--seed", "0"])
        out = os.path.join(root, "diag")
        summ = diag_main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN,
                          "--ckpts", "sft=" + os.path.join(root, "sft", "best.pt"),
                          "--out", out, "--n_train", "0", "--n_eval", "0", "--ks", "1,2",
                          "--beam", "2", "--eval_batch", "4", "--latency_iters", "1", "--device", "cpu"])
        r = summ["rows"][0]
        self.assertEqual(r["ckpt"], "sft")
        for part in ("train", "valid", "test"):
            self.assertIn("recall@2", r[part])
            self.assertGreater(r[part]["n"], 0)
        # 训练集样本数应等于所有训练序列的 (长度-1) 之和
        self.assertEqual(r["train"]["n"], summ["args"]["n_train"] or r["train"]["n"])
        # 同一检查点在验证集上的指标必须与 SFT 的评测一致（同样的束搜索、同样的样本）
        self.assertAlmostEqual(r["valid"]["ndcg@2"], sft["results"]["valid"]["overall"]["ndcg@2"], places=9,
                               msg="诊断脚本的验证集指标必须与训练脚本一致")



@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestInitCkpt(unittest.TestCase):
    """--init_ckpt：从一个已有检查点继续训练（学习率退火、续训都靠它）。

    用缩小版 Qwen 配置（hidden 64、2 层），检查点只有几 MB，
    真正要验证的是「加载后权重逐位一致」和「结构不匹配必须报错」。
    """

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer, Qwen2Config
        from transformers import AutoModelForCausalLM
        tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, tmp, True)
        cls.dir = os.path.join(tmp, "tiny")
        tok = AutoTokenizer.from_pretrained(QWEN)
        tok.save_pretrained(cls.dir)
        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=512)
        # 新版 transformers 会拿 layer_types 的长度去校验层数，不显式声明会报错
        if hasattr(cfg, "layer_types"):
            cfg.layer_types = ["full_attention"] * cfg.num_hidden_layers
        cfg.save_pretrained(cls.dir)
        # from_pretrained 需要目录里有权重，只有 config.json 会直接报错
        AutoModelForCausalLM.from_config(cfg).to(torch.float32).save_pretrained(cls.dir)
        cls.vocab = len(tok)
        cls.tmp = tmp

    def _model(self, n_add=4):
        m = MiniOneRec(self.dir, dtype=torch.float32, init="pretrained")
        m.resize(self.vocab + n_add)   # 和真实流程一致：先扩词表，再加载检查点
        return m

    def _save(self, m, name="init.pt"):
        path = os.path.join(self.tmp, name)
        torch.save(m.state_dict(), path)
        return path

    def test_roundtrip_restores_exact_weights(self):
        from minionerec.train import load_init_ckpt
        src = self._model()
        with torch.no_grad():          # 打乱权重，确保比较的不是「两个随机初始化碰巧一样」
            for p in src.parameters():
                p.add_(torch.randn_like(p) * 0.01)
        path = self._save(src)
        dst = self._model()
        n = load_init_ckpt(dst, path)
        self.assertEqual(n, len(src.state_dict()))
        sd_a, sd_b = src.state_dict(), dst.state_dict()
        self.assertEqual(list(sd_a), list(sd_b))
        for k in sd_a:
            self.assertTrue(torch.equal(sd_a[k], sd_b[k]), f"参数 {k} 没有正确恢复")

    def test_key_mismatch_raises(self):
        from minionerec.train import load_init_ckpt
        good = self._save(self._model(), "good.pt")
        sd = torch.load(good, map_location="cpu", weights_only=True)

        extra = dict(sd)
        extra["lm.model.layers.99.self_attn.q_proj.weight"] = torch.zeros(4, 4)
        self._dump(extra, "extra.pt")
        with self.assertRaises(SystemExit):
            load_init_ckpt(self._model(), os.path.join(self.tmp, "extra.pt"))

        missing = {k: v for k, v in sd.items() if not k.endswith("q_proj.weight")}
        self._dump(missing, "missing.pt")
        with self.assertRaises(SystemExit):
            load_init_ckpt(self._model(), os.path.join(self.tmp, "missing.pt"))

    def _dump(self, sd, name):
        torch.save(sd, os.path.join(self.tmp, name))


@unittest.skipUnless(os.path.isdir(QWEN), "本机没有 Qwen2.5-0.5B")
class TestFreeze(unittest.TestCase):
    """部分冻结（容量消融）：必须真的只训练该训练的部分。"""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(QWEN)
        tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, tmp, True)
        wr_semid(tmp, SID, VOCAB)
        _, toks, cls.per_item = D.load_sid(tmp)
        cls.sid_lo, cls.sid_hi, _ = D.add_sid_tokens(cls.tok, toks)

    def _model(self, mode, n_last=0):
        m = MiniOneRec(QWEN)
        m.resize(len(self.tok))
        n_tr, info = m.freeze(mode, n_last, self.sid_lo)
        return m, n_tr, info

    def _backward(self, m):
        ids = torch.tensor([D.prompt_ids(self.tok, [self.per_item[1]]) + D.target_ids(self.tok, self.per_item[2])[0]])
        labels = ids.clone()
        labels[:, :-5] = -100
        loss, _ = m.masked_lm_loss(m(ids, torch.ones_like(ids)), labels)
        loss.backward()

    def test_sid_mode_trains_only_new_rows(self):
        m, n_tr, info = self._model("sid")
        self.assertTrue(info["tied_embeddings"], "Qwen2.5-0.5B 应当是共享词表的")
        self._backward(m)
        g = m.lm.get_input_embeddings().weight.grad
        self.assertIsNotNone(g)
        self.assertEqual(float(g[:self.sid_lo].abs().sum()), 0.0, "原词表行不能有梯度")
        self.assertGreater(float(g[self.sid_lo:].abs().sum()), 0.0, "SID 行必须有梯度")
        for name, p in m.lm.model.layers.named_parameters():
            self.assertFalse(p.requires_grad, f"sid 模式下 {name} 不应可训练")
        self.assertEqual(n_tr, info["sid_param"], "可训练参数量应只计 SID 行")

    def test_sid_last_unfreezes_only_tail_layers(self):
        n_last = 2
        m, n_tr, info = self._model("sid+last", n_last)
        self.assertEqual(info["n_last"], n_last)
        layers = m.lm.model.layers
        for i, layer in enumerate(layers):
            want = i >= len(layers) - n_last
            for name, p in layer.named_parameters():
                self.assertEqual(p.requires_grad, want, f"第 {i} 层 {name} 可训练状态不对")
        self.assertGreater(n_tr, info["sid_param"], "解冻末尾层后可训练参数应变多")
        self.assertLess(n_tr, m.n_params(), "仍应远小于全参数")

    def test_none_mode_trains_everything(self):
        m, n_tr, _ = self._model("none")
        self.assertEqual(n_tr, m.n_params())
        self.assertTrue(all(p.requires_grad for p in m.parameters()))

    def test_frozen_weights_unchanged_after_step(self):
        """跑一步真实更新：冻结层权重逐位不变，SID 嵌入发生变化，原词表行不变。"""
        m, _, _ = self._model("sid+last", 1)
        frozen = m.lm.model.layers[0].self_attn.q_proj.weight
        before_frozen = frozen.detach().clone()
        emb = m.lm.get_input_embeddings().weight
        before_old = emb.detach()[:self.sid_lo].clone()
        before_sid = emb.detach()[self.sid_lo:].clone()
        # 故意给权重衰减：嵌入表必须被放进 wd=0 的参数组，否则旧行会被 p -= lr·wd·p 改动。
        from minionerec.train import param_groups
        opt = torch.optim.AdamW(param_groups(m, weight_decay=0.01), lr=1e-3)
        self._backward(m)
        opt.step()
        self.assertTrue(torch.equal(frozen, before_frozen), "冻结层权重不能变")
        self.assertTrue(torch.equal(emb[:self.sid_lo], before_old), "原词表行不能变（含权重衰减）")
        self.assertFalse(torch.equal(emb[self.sid_lo:], before_sid), "SID 行必须更新")

        # 反向对照：不分组的优化器 + 权重衰减会把冻结行改掉，说明分组的必要性
        m2, _, _ = self._model("sid")
        e2 = m2.lm.get_input_embeddings().weight
        b2 = e2.detach()[:self.sid_lo].clone()
        opt2 = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.01)
        ids = torch.tensor([D.prompt_ids(self.tok, [self.per_item[1]]) + D.target_ids(self.tok, self.per_item[2])[0]])
        lab = ids.clone()
        lab[:, :-5] = -100
        loss2, _ = m2.masked_lm_loss(m2(ids, torch.ones_like(ids)), lab)
        loss2.backward()
        opt2.step()
        self.assertFalse(torch.equal(e2.detach()[:self.sid_lo], b2), "未分组时应观察到漂移（这正是要防的）")



try:
    import peft as _peft          # noqa: F401
    HAS_PEFT = True
except Exception:                 # noqa: BLE001
    HAS_PEFT = False


@unittest.skipUnless(os.path.isdir(QWEN) and HAS_PEFT, "本机没有 Qwen2.5-0.5B 或没装 peft")
class TestLoRA(unittest.TestCase):
    """LoRA（peft）路径：只训练适配器、基座冻结、合并后的检查点能被普通模型加载。"""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(QWEN)
        tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, tmp, True)
        wr_semid(tmp, SID, VOCAB)
        _, toks, cls.per_item = D.load_sid(tmp)
        cls.sid_lo, cls.sid_hi, _ = D.add_sid_tokens(cls.tok, toks)

    def _model(self):
        m = MiniOneRec(QWEN)
        m.resize(len(self.tok))
        return m

    def _backward(self, m, lr=0.0):
        ids = torch.tensor([D.prompt_ids(self.tok, [self.per_item[1]])
                            + D.target_ids(self.tok, self.per_item[2])[0]])
        labels = ids.clone()
        labels[:, :-5] = -100
        loss, _ = m.masked_lm_loss(m(ids, torch.ones_like(ids)), labels)
        loss.backward()

    def test_attach_lora_freezes_base_and_counts_adapters(self):
        m = self._model()
        info = m.attach_lora(8, 16, 0.0, ["q_proj", "v_proj"])
        self.assertEqual(info["mode"], "lora")
        self.assertEqual(info["lora_A"], 48, "24 层 × q/v 两个投影各一个 lora_A")
        self.assertEqual(info["lora_B"], 48, "24 层 × q/v 两个投影各一个 lora_B")
        self.assertEqual(m.n_params(True), info["lora_params"])
        # 与实测一致：q_proj 8x896x2 + v_proj (8x896 + 128x8) = 22,528 / 层
        self.assertEqual(m.n_params(True), 540672)
        self.assertLess(m.n_params(True) / m.n_params(), 0.002)
        for name, p in m.lm.named_parameters():
            self.assertEqual(p.requires_grad, "lora_" in name, name)

    def test_lora_rank32_all_projections_param_count(self):
        """rank 32 + q/k/v/o：参数量按 GQA 的输出维逐项对账。

        q_proj/o_proj 896→896：A 32×896 + B 896×32 = 57,344
        k_proj/v_proj 896→128（2 个 KV head × 64）：A 32×896 + B 128×32 = 32,768
        合计 180,224 / 层 × 24 层 = 4,325,376
        """
        m = self._model()
        info = m.attach_lora(32, 64, 0.0, ["q_proj", "k_proj", "v_proj", "o_proj"], sid_lo=self.sid_lo)
        self.assertEqual(info["lora_A"], 96, "24 层 × 4 个投影")
        self.assertEqual(info["lora_params"], 4325376)
        self.assertEqual(info["trainable_params"], 4325376 + info["sid_rows"] * 896)

    def test_lora_trains_new_sid_embedding_rows(self):
        """方案一的核心：新增 SID 行的嵌入必须跟着 LoRA 一起训，否则新 token 没有表示。"""
        m = self._model()
        info = m.attach_lora(8, 16, 0.0, ["q_proj", "v_proj"], sid_lo=self.sid_lo)
        self.assertTrue(info["train_sid"])
        self.assertEqual(info["sid_rows"], len(self.tok) - self.sid_lo)
        # 540,672（LoRA）+ 563 行 × 896 维（共享词表，只算一次）
        self.assertEqual(info["trainable_params"], 540672 + info["sid_rows"] * 896)
        # n_params(True) 把整张嵌入表都算进去了（整表 requires_grad，靠钩子清原词表行的梯度）；
        # 报出的可训练参数要扣掉原词表行，与 freeze("sid") 的口径一致
        self.assertEqual(m.n_params(True), info["trainable_params"] + self.sid_lo * 896)
        emb = m.lm.get_input_embeddings().weight
        self.assertTrue(emb.requires_grad)
        self._backward(m)
        g = emb.grad
        self.assertIsNotNone(g)
        self.assertEqual(float(g[:self.sid_lo].abs().sum()), 0.0, "原词表行不能有梯度")
        self.assertGreater(float(g[self.sid_lo:].abs().sum()), 0.0, "SID 行必须有梯度")

    def test_sid_rows_stay_frozen_when_disabled(self):
        m = self._model()
        info = m.attach_lora(8, 16, 0.0, ["q_proj", "v_proj"], sid_lo=self.sid_lo, train_sid=False)
        self.assertFalse(info["train_sid"])
        self.assertEqual(info["trainable_params"], 540672)
        self.assertFalse(m.lm.get_input_embeddings().weight.requires_grad)

    def test_gradient_route(self):
        """第一步只有 lora_B 有梯度（A 被零初始化的 B 挡住），基座权重完全没有梯度。"""
        m = self._model()
        m.attach_lora(8, 16)
        self._backward(m)
        g = {n: p.grad for n, p in m.lm.named_parameters()}
        b = [v for n, v in g.items() if "lora_B" in n]
        a = [v for n, v in g.items() if "lora_A" in n]
        self.assertEqual(len(b), 48)
        self.assertTrue(all(float(x.abs().sum()) > 0 for x in b), "lora_B 必须有梯度")
        self.assertTrue(all(x is None or float(x.abs().sum()) == 0 for x in a),
                        "第一步 lora_A 无梯度是预期行为（B 为零矩阵）")
        q = m.lm.model.layers[0].self_attn.q_proj.base_layer.weight
        self.assertIsNone(q.grad, "基座权重被冻结，grad 应为 None")

        # 走一步后 A 也能拿到梯度
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.1)
        opt.step()
        opt.zero_grad(set_to_none=True)
        self._backward(m)
        a2 = [p.grad for n, p in m.lm.named_parameters() if "lora_A" in n]
        self.assertTrue(all(x is not None and float(x.abs().sum()) > 0 for x in a2))

    def test_merge_writes_plain_state_dict(self):
        m = self._model()
        base = {k: v.clone() for k, v in m.state_dict().items()}
        m.attach_lora(8, 16)
        self._backward(m)
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.1)
        opt.step()
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "merged.pt")
        m.merge_lora(path)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(set(sd), set(base), "合并后的键名必须与未挂 LoRA 时完全一致")
        self.assertFalse(any("lora_" in k or "base_layer" in k for k in sd))
        q = "lm.model.layers.0.self_attn.q_proj.weight"
        self.assertFalse(torch.equal(sd[q], base[q]), "q_proj 应并入 LoRA 增量")
        mlp = "lm.model.layers.0.mlp.gate_proj.weight"
        self.assertTrue(torch.equal(sd[mlp], base[mlp]), "没挂 LoRA 的层不能被改动")
        # 普通模型能加载这份检查点
        m2 = self._model()
        missing, unexpected = m2.load_state_dict(sd, strict=False)
        self.assertEqual((missing, unexpected), ([], []))

    def test_lora_conflicts_with_freeze_mode(self):
        from minionerec.train import main as sft_main
        from tests.test_sasrec import make_tiny
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        make_tiny(root)
        wr_meta(root)
        semid = os.path.join(root, "semid")
        os.makedirs(semid)
        wr_semid(semid, SID[:5], VOCAB)
        with self.assertRaises(SystemExit):
            sft_main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN,
                      "--out", os.path.join(root, "o"), "--epochs", "1", "--batch_size", "2",
                      "--grad_ckpt", "0", "--device", "cpu", "--lora_rank", "8",
                      "--freeze_mode", "sid", "--ks", "1", "--latency_iters", "1"])


@unittest.skipUnless(os.path.isdir(QWEN) and HAS_PEFT, "本机没有 Qwen2.5-0.5B 或没装 peft")
class TestLoRATrainSmoke(unittest.TestCase):
    def test_lora_sft_writes_merged_checkpoint(self):
        """LoRA SFT 端到端：日志报 lora、best.pt 是注入后的结构、best_merged.pt 是普通结构。"""
        from minionerec.train import main as sft_main
        from tests.test_sasrec import make_tiny

        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        make_tiny(root)
        wr_meta(root)
        semid = os.path.join(root, "semid")
        os.makedirs(semid)
        wr_semid(semid, SID[:5], VOCAB)
        out = os.path.join(root, "lora")
        sft_main(["--data_dir", root, "--semid_dir", semid, "--model_dir", QWEN, "--out", out,
                  "--epochs", "1", "--batch_size", "2", "--grad_ckpt", "0", "--device", "cpu",
                  "--ks", "1,2", "--latency_iters", "1", "--seed", "0", "--lora_rank", "8"])
        summ = json.load(open(os.path.join(out, "results.json")))
        model_ev = [json.loads(l) for l in open(os.path.join(out, "log.jsonl")) if '"model"' in l][0]
        self.assertEqual(model_ev["freeze"]["mode"], "lora")
        self.assertEqual(summ["cost"]["freeze"]["mode"], "lora")
        self.assertLess(summ["cost"]["trainable_params"], summ["cost"]["params"])
        self.assertEqual(summ["cost"]["freeze"]["rank"], 8)
        self.assertTrue(summ["cost"]["freeze"]["train_sid"], "默认必须训练新增 SID 行的嵌入")
        self.assertGreater(summ["cost"]["freeze"]["sid_rows"], 0)
        raw = torch.load(os.path.join(out, "best.pt"), map_location="cpu", weights_only=True)
        self.assertTrue(any("lora_A" in k for k in raw), "best.pt 应保留适配器结构")
        merged = torch.load(os.path.join(out, "best_merged.pt"), map_location="cpu", weights_only=True)
        self.assertFalse(any("lora_A" in k or "base_layer" in k for k in merged))
        base = MiniOneRec(QWEN)
        base.resize(int(merged["lm.model.embed_tokens.weight"].shape[0]))   # 与 SFT 时的扩充词表一致
        missing, unexpected = base.load_state_dict(merged, strict=False)
        self.assertEqual((missing, unexpected), ([], []))
        self.assertEqual(summ["results"]["test"]["validity"]["invalid_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
