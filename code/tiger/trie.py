"""语义 ID 前缀树，以及前缀树约束的束搜索。

为什么要前缀树：TIGER 自回归生成 token，若不加约束会生成不存在的 SID 组合。
前缀树把每一步的候选限制在"能拼成目录里某个商品"的 token 上，生成时无效 ID 率应为 0。

表结构（按语义 ID 的深度分层，全部是稠密表，便于在卡上做 gather）：
  第 d 层有 n_d 个前缀节点，每个节点一行，宽度 W_d = 1 + 该层最大子节点数：
    第 0 列 = EOS（仅当前缀本身是一个完整 SID 时有效，否则填 padding token 0，
             概率在搜索时被 pad_bias 压到 -1e9）
    第 1.. 列 = 子 token，nxt 给子节点在第 d+1 层的行号，-1 表示无效
  item[d][r] = 该前缀对应的商品编号（非终止节点为 0）

我们的码本是 3 层 ×256 加极少数后缀位，因此最大宽度 257，总表约 30 MB（int64），
比通用字典树少一个数量级，也不需要在 Python 里逐 beam 循环。
"""
from __future__ import annotations

import numpy as np
import torch

NEG = -1e9


class SidTrie:
    def __init__(self, sid_ids, bos: int, eos: int, device="cpu"):
        sid_ids = np.asarray(sid_ids)
        assert sid_ids.ndim == 2, "sid_ids 应为二维"
        assert sid_ids[0].sum() == 0, "第 0 行必须是 padding"
        self.bos, self.eos, self.device = bos, eos, device
        self.n_items = sid_ids.shape[0] - 1

        items = {}
        for i in range(1, sid_ids.shape[0]):
            toks = [int(t) for t in sid_ids[i] if t != 0]
            if toks:
                items[i] = toks
        assert len({tuple(v) for v in items.values()}) == len(items), "语义 ID 必须唯一"
        self.Lmax = max(len(v) for v in items.values())

        # 各深度的前缀集合与行号
        self.prefix_list, self.prefix_row = [], []
        pre = [set() for _ in range(self.Lmax + 1)]
        pre[0].add(())
        item_at = {}
        for it, s in items.items():
            for d in range(1, len(s) + 1):
                pre[d].add(tuple(s[:d]))
            item_at[tuple(s)] = it
        for d in range(self.Lmax + 1):
            plist = sorted(pre[d])
            self.prefix_list.append(plist)
            self.prefix_row.append({p: r for r, p in enumerate(plist)})

        kids = {}
        for s in items.values():
            for d in range(len(s)):                       # 前缀 s[:d] 的子 token 是 s[d]
                kids.setdefault(tuple(s[:d]), set()).add(s[d])

        self.tables = []           # 每层 (tok, nxt, item) 三张卡上张量
        self.n_nodes = []
        for d in range(self.Lmax + 1):
            plist = self.prefix_list[d]
            W = 1 + max((len(kids.get(p, ())) for p in plist), default=0)
            tok = np.zeros((len(plist), W), dtype=np.int64)
            nxt = np.full((len(plist), W), -1, dtype=np.int64)
            itm = np.zeros(len(plist), dtype=np.int64)
            for r, p in enumerate(plist):
                if p in item_at:
                    tok[r, 0] = eos                       # 第 0 列：终止符
                    itm[r] = item_at[p]
                for j, t in enumerate(sorted(kids.get(p, ()))):
                    tok[r, j + 1] = t
                    nxt[r, j + 1] = self.prefix_row[d + 1][p + (t,)]
            self.tables.append((torch.from_numpy(tok).to(device),
                                torch.from_numpy(nxt).to(device),
                                torch.from_numpy(itm).to(device)))
            self.n_nodes.append(len(plist))

    def stats(self):
        return {
            "n_items": self.n_items,
            "max_sid_len": self.Lmax,
            "nodes_per_depth": self.n_nodes,
            "max_width": int(max(t[0].shape[1] for t in self.tables)),
            "table_bytes": int(sum(t[0].numel() * t[0].element_size()
                                   + t[1].numel() * t[1].element_size()
                                   + t[2].numel() * t[2].element_size() for t in self.tables)),
        }


def _rep(x, n):
    """等价于 x.repeat_interleave(n, 0)，用 expand+reshape 实现（只用最基础的算子）。"""
    return x.unsqueeze(1).expand(x.shape[0], n, *x.shape[1:]).reshape(x.shape[0] * n, *x.shape[1:])


def _gather_tables(tables, node):
    tok, nxt, itm = tables
    idx = node.reshape(-1)
    return tok[idx], nxt[idx], itm[idx]


@torch.no_grad()
def beam_search(model, src, src_mask, trie: SidTrie, beam: int, kmax: int):
    """一批样本的前缀树约束束搜索。

    src (B, L) int64，src_mask (B, 1, 1, L) float32（padding 处为 NEG）。
    每一步：对每个样本的 beam × 子节点 全部候选统一取分数最高的 beam 条继续扩展；
    走到"完整 SID"的前缀时，把"前缀 + EOS"作为一个完成的候选商品收下（不占 beam 名额）。
    最后把所有完成候选按总对数概率排序取前 kmax。凑不满时用 0 补齐（评测器记为无效）。
    返回 (topk (B, kmax) int64, stats)。
    """
    dev = src.device
    B = src.shape[0]
    beam = max(int(beam), 1)
    mem = model.encode(src, src_mask)

    done_it, done_sc = [], []
    # ---- 第 0 步：根节点，每个样本 1 条路径 ----
    tok, nxt, itm = _gather_tables(trie.tables[0], torch.zeros(B, dtype=torch.long, device=dev))
    dec = torch.full((B, 1), trie.bos, dtype=torch.long, device=dev)
    lp = torch.log_softmax(model.step_logits(dec, mem, src_mask) / model.temp, dim=-1) + model.pad_bias
    cand = lp.gather(1, tok)                               # (B, W0)；tok=0 处为 pad_bias=NEG
    done_it.append(itm.view(B, 1))
    done_sc.append(cand[:, :1])
    W = tok.shape[1]
    if W - 1 < beam:
        # 根的子节点少于束宽（只在小码本上出现）：补无效列，保证束宽固定为 beam，后续层才能扩满
        pad = beam - (W - 1)
        cand = torch.cat([cand, torch.full((B, pad), 2 * NEG, device=dev, dtype=cand.dtype)], dim=1)
        tok = torch.cat([tok, torch.zeros(B, pad, dtype=tok.dtype, device=dev)], dim=1)
        nxt = torch.cat([nxt, torch.full((B, pad), -1, dtype=nxt.dtype, device=dev)], dim=1)
    nb = beam
    score, sel = cand[:, 1:].topk(nb, dim=1)               # (B, nb)
    sel = sel + 1
    node = nxt.gather(1, sel)                               # -1 表示无效路径
    score = score + node.clamp(max=0).to(score.dtype) * (-NEG)   # node=-1 的无效路径加 NEG；不产生 bool 张量
    dec = torch.cat([_rep(dec, nb), tok.gather(1, sel).view(B * nb, 1)], dim=1)
    node = node.clamp(min=0).view(B * nb)
    score = score.view(B * nb, 1)

    mem_b = _rep(mem, nb)                                  # 每个样本复制 nb 份（样本 b 的 beam 在 b*nb..b*nb+nb-1）
    mask_b = _rep(src_mask, nb)
    for d in range(1, trie.Lmax + 1):
        tok, nxt, itm = _gather_tables(trie.tables[d], node)    # (B*nb, W)
        logits = model.step_logits(dec, mem_b, mask_b)
        lp = torch.log_softmax(logits / model.temp, dim=-1) + model.pad_bias
        cand = score + lp.gather(1, tok)                    # (B*nb, W)
        done_it.append(itm.view(B, nb))
        done_sc.append(cand[:, 0].view(B, nb))
        W = tok.shape[1]
        if d == trie.Lmax or W == 1:
            break
        flat = cand[:, 1:].reshape(B, nb * (W - 1))
        score, sel = flat.topk(nb, dim=1)                  # (B, nb)，同一样本内跨 beam 统一排序
        parent = sel // (W - 1)                            # 来自哪条 beam
        col = sel % (W - 1) + 1                            # 第几个子节点
        row = (torch.arange(B, device=dev).unsqueeze(1) * nb + parent).view(-1)
        col = col.view(-1, 1)
        node = nxt[row].gather(1, col).view(-1)
        score = score.view(-1, 1) + node.clamp(max=0).to(score.dtype).view(-1, 1) * (-NEG)
        dec = torch.cat([dec[row], tok[row].gather(1, col)], dim=1)
        node = node.clamp(min=0)

    it = torch.cat(done_it, dim=1).cpu().numpy()
    sc = torch.cat(done_sc, dim=1).float().cpu().numpy()
    valid = (it > 0) & (sc > NEG / 2)                       # 去掉非终止节点和无效路径
    sc = np.where(valid, sc, -np.inf)
    order = np.argsort(-sc, axis=1, kind="stable")[:, :kmax]
    top = np.take_along_axis(np.where(valid, it, 0), order, axis=1)
    if top.shape[1] < kmax:
        top = np.pad(top, ((0, 0), (0, kmax - top.shape[1])))
    fill = valid.sum(1)
    stats = {"fill_mean": float(fill.mean()), "fill_min": int(fill.min()),
             "short": int((fill < kmax).sum())}
    return top.astype(np.int64), stats
