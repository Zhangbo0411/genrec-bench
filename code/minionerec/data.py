"""MiniOneRec 的输入构造：把"用户历史 + SID 词表 + 前缀树"打包成模型能直接吃的格式。

与 TIGER 相同的统一口径（见方案文档第 4 节）：历史截断到最近 20 个商品、全库排序、
商品编号 1..N 与码本逐项对齐。区别在于 MiniOneRec 把语义 ID 当成"语言模型词表里的新 token"，
所以这里负责：

1. 把 773 个 `<a_x>` / `<b_y>` / `<c_z>` / `<d_r>` 加进 Qwen 词表（每个都是单个 token）；
2. 生成对话格式的输入（Qwen2.5 的 ChatML 模板）：system 说明任务，user 给历史，assistant 给 SID；
3. 训练时只对 assistant 回复里的 SID token 算损失（prompt 部分置 -100）；
4. 评测时构造同样的 prompt，交给约束束搜索生成。
"""
from __future__ import annotations

import json
import os

import numpy as np

SYS_PROMPT = "You are a recommendation assistant. Based on the user's purchase history, predict the next item."


def load_sid(semid_dir):
    """返回 (sid_ids (N+1, Lmax)，token 列表 ["<a_1>", ...]，商品编号 -> token 列表)。"""
    sid = np.load(os.path.join(semid_dir, "sid_ids.npy"))
    with open(os.path.join(semid_dir, "sid_vocab.json")) as f:
        vocab = json.load(f)                                  # token 字符串 -> 编号（1..V）
    toks = [None] * (max(vocab.values()) + 1)
    for t, i in vocab.items():
        toks[i] = t
    assert all(t is not None for t in toks[1:]), "sid_vocab 编号不连续"
    assert (sid[0] == 0).all(), "sid_ids 第 0 行必须是 padding"
    per_item = [[] for _ in range(sid.shape[0])]
    for i in range(1, sid.shape[0]):
        per_item[i] = [toks[int(t)] for t in sid[i] if t != 0]
    return sid, toks[1:], per_item


def add_sid_tokens(tok, sid_tokens):
    """把语义 ID 作为一个整体加进词表，返回 (第一个 SID token 的 id, 最后一个 SID token 的 id, 新增个数)。

    断言每个 `<a_1>` 都编码成恰好一个 token —— 否则前缀树按 token 建表的前提就不成立。
    """
    before = len(tok)
    tok.add_special_tokens({"additional_special_tokens": list(sid_tokens)})
    ids = tok.convert_tokens_to_ids(list(sid_tokens))
    assert None not in ids, "有语义 ID token 未能加入词表"
    base = len(tok) - len(sid_tokens)                     # 原有词表大小
    assert min(ids) >= base, f"语义 ID token 与原有词表冲突（min id {min(ids)} < {base}）"
    bad = [t for t, i in zip(sid_tokens, ids) if len(tok.encode(t, add_special_tokens=False)) != 1]
    assert not bad, f"{len(bad)} 个语义 ID token 不是单个 token，例如 {bad[:3]}"
    return min(ids), max(ids), len(tok) - before


def history_text(hist_tokens):
    """历史写成一段：`<a_1><b_5><c_9>, <a_3><b_8><c_12>, ...`，用逗号分隔商品。"""
    return ", ".join("".join(s) for s in hist_tokens)


def chat_ids(tok, system, user, think=False):
    """通用的 [system, user] ChatML 输入（不含 assistant 回复）。"""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                        enable_thinking=think))


def prompt_ids(tok, hist_tokens, think=False):
    """构造 [system, user(历史)] 的 ChatML 输入，返回 input_ids 列表（不含 assistant 回复）。"""
    if hist_tokens:
        user = f"User history: {history_text(hist_tokens)}\nPlease predict the next item."
    else:
        user = "User history is empty.\nPlease predict the next item."
    return chat_ids(tok, SYS_PROMPT, user, think)


# ---------------- 语言—SID 对齐任务（MiniOneRec 的另外两个 SFT 任务）----------------
# 完整的 MiniOneRec 是三个 SFT 任务混训：
#   ① item→SID：给商品文本，输出它的语义 ID；
#   ② SID→item：给语义 ID，输出商品标题；
#   ③ user→next SID：给用户历史，预测下一个商品（上面 prompt_ids）。
# ①② 的作用是把语言模型已有的世界知识和 SID token 连起来；缺了它们，预训练权重
# 在推荐任务上没有通路（实测表现为随机初始化反而不比预训练差）。
#
# 官方 sft.py 的 ConcatDataset 实际是另一组三件套（对照上游 sft.py）：
#   SidSFTDataset       历史 SID → 目标 SID         （= 本文件的 prompt_ids，推荐任务本身）
#   SidItemFeatDataset  title2sid + sid2title       （双向，只用标题，不含描述）
#   FusionSeqRecDataset 历史 SID → 目标商品**标题**  （= seq2title，本项目原先没有）
# 所以 `item2sid`（商品全文→SID）是我们自己的变体，官方对应的是只给标题的 `title2sid`。
# 两套都保留：`item2sid,sid2item` 复现早期在 Video_Games 上的结果，
# `title2sid,sid2title,seq2title` 对齐官方。
ALIGN_PROMPTS = {
    "item2sid": "You are a recommendation assistant. Given an item's title and description, "
                "output its semantic ID.",
    "sid2item": "You are a recommendation assistant. Given an item's semantic ID, "
                "output the item's title.",
    # 下面三个与官方同义：user 段的措辞照抄官方，system 段按 Qwen 的 ChatML 写
    "title2sid": "Answer the question about item identification.",
    "sid2title": "Answer the question about item identification.",
    "seq2title": "Can you recommend the next item for the user based on their interaction history?",
}
# 目标是 SID token 序列（而非自由文本）的任务
SID_TARGET_TASKS = ("item2sid", "title2sid")
# 需要训练集的历史—目标对、而不是逐商品枚举的任务（样本数与推荐任务相同）
SEQ_TASKS = ("seq2title",)


def align_user_text(task, text):
    """对齐任务的 user 段。title2sid / sid2title / seq2title 照抄官方措辞。"""
    if task == "title2sid":
        return f"Which item has the title: {text}?"
    if task == "sid2title":
        return f'What is the title of item "{text}"?'
    if task == "seq2title":
        return (f"The user has sequentially interacted with items {text}. "
                "Can you recommend the next item for him? Tell me the title of the item")
    return f"Item: {text}"


def build_align_examples(data_dir, per_item, tasks=("item2sid", "sid2item"), max_chars=300,
                         seq_rows=None):
    """构造对齐任务的样本，返回 {任务名: [(user_text, target), ...]}。

    max_chars 截断商品文本（描述可能很长），避免序列过长；只截尾，不截头。
    seq_rows：`seq2title` 需要的 [(历史商品编号列表, 目标商品编号)]，即推荐任务的同一批样本。

    官方对重复标题的处理：`title2sid` 以标题为字典键，标题相同的商品只留最后一个；
    `sid2title` 以 SID 为键。我们按同一口径去重，使样本数与官方一致。
    """
    from semid.text import build_text, clean, load_items
    ids, items = load_items(data_dir)
    assert len(items) == len(per_item) - 1, "元数据商品数与码本不一致"
    out = {t: [] for t in tasks}
    title2sid = {}                                     # 标题 -> SID 串，后出现的覆盖先出现的（同官方）
    for k, it in enumerate(items):
        iid = k + 1                                    # 商品编号与码本、数据集一致
        sid_toks = per_item[iid]
        if not sid_toks:
            continue
        title = clean(it.get("title"))
        if "item2sid" in out:
            text = build_text(it)[:max_chars]
            if text:
                out["item2sid"].append((text, sid_toks))
        if "sid2item" in out and title:
            out["sid2item"].append(("".join(sid_toks), title))
        if "sid2title" in out and title:
            out["sid2title"].append(("".join(sid_toks), title))
        if "title2sid" in out and title:
            title2sid[title] = sid_toks
    if "title2sid" in out:
        out["title2sid"] = [(t, s) for t, s in title2sid.items()]
    if "seq2title" in out:
        if seq_rows is None:
            raise ValueError("seq2title 需要传入 seq_rows（推荐任务的历史—目标对）")
        titles = [""] + [clean(it.get("title")) for it in items]
        for hist, tgt in seq_rows:
            if titles[tgt]:
                out["seq2title"].append((history_text([per_item[i] for i in hist]), titles[tgt]))
    return out


def align_prompt_ids(tok, task, user_text, think=False):
    return chat_ids(tok, ALIGN_PROMPTS[task], align_user_text(task, user_text), think)


def text_target_ids(tok, text):
    """文本类回复（SID→item 的标题）：正文 token + 结束符。"""
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    return tok.encode(text, add_special_tokens=False) + [eos]


def target_ids(tok, sid_tokens_item):
    """assistant 回复：SID + 结束符。结束符用 `<|im_end|>`（Qwen 的对话结束），返回 (ids, eos_id)。"""
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    ids = tok.convert_tokens_to_ids(list(sid_tokens_item)) + [eos]
    return ids, eos


def build_examples(train_seqs, per_item, max_len):
    """每个 train 位置 i（1 <= i < len(seq)）一条样本：历史 = 最近 max_len 个商品，目标 = seq[i]。"""
    hist, tgt = [], []
    for uid, seq in train_seqs.items():
        for i in range(1, len(seq)):
            hist.append(seq[max(0, i - max_len):i])
            tgt.append(seq[i])
    return hist, tgt


def left_pad(rows, pad_id):
    """左侧补齐（生成式模型的标准做法：最后一个位置总是真实 token）。"""
    L = max(len(r) for r in rows)
    ids = np.full((len(rows), L), pad_id, dtype=np.int64)
    mask = np.zeros((len(rows), L), dtype=np.int64)
    for j, r in enumerate(rows):
        ids[j, L - len(r):] = r
        mask[j, L - len(r):] = 1
    return ids, mask
