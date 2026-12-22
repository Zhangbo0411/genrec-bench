"""MiniOneRec 的模型与约束解码。

骨干是 Qwen2.5-0.5B（因果语言模型），语义 ID 作为新 token 加进词表，输入/输出嵌入共享。
训练是全参数监督微调（SFT），只在 assistant 回复的 SID token 上算交叉熵。

解码是前缀树约束的束搜索。prompt 一次前向得到首步分布，之后每步只喂 1 个 token、用 KV cache
增量前向。beam 的展开与重排都作用在 cache 上：复制用 expand+reshape，重排用 index_select(0)。
设备路径上不产生 bool 张量；cache 同时兼容 DynamicCache 与旧的 tuple 形式（见 tests）。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9


# ---------------------------------------------------------------- KV cache 适配
def _cache_len(cache):
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    return int(cache[0][0].shape[-2])


def _cache_rep(cache, n):
    """每条序列复制 n 份（beam 展开），样本 b 的 beam 落在 b*n..b*n+n-1。"""
    if hasattr(cache, "batch_repeat_interleave"):
        cache.batch_repeat_interleave(n)
        return cache
    return tuple(tuple(x.repeat_interleave(n, dim=0) for x in layer) for layer in cache)


def _cache_select(cache, idx):
    """按 batch 维取 idx 指定的序列，用于 beam 重排。idx 已是卡上的 LongTensor。

    注意维度：keys/values 的形状是 (batch, heads, seq, head_dim)，beam 重排要动的是第 0 维
    （batch）；写成 -2 会切到序列维，等于把每条 beam 的历史打乱，分数还在同一量级但全部失真。
    """
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            for name in ("keys", "values"):
                x = getattr(layer, name, None)
                if x is not None:
                    setattr(layer, name, x.index_select(0, idx))
        return cache
    return tuple(tuple(x.index_select(0, idx) for x in layer) for layer in cache)


class MiniOneRec(nn.Module):
    def __init__(self, model_dir, dtype=torch.float32, grad_ckpt=False, init="pretrained"):
        super().__init__()
        from transformers import AutoConfig, AutoModelForCausalLM
        if init == "pretrained":
            lm = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
        else:
            lm = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_dir))
            # 注意：Qwen 的 config 里 torch_dtype=bfloat16，from_config 会照它建模型，
            # 而 from_pretrained(dtype=...) 走的是显式 dtype。不统一的话随机初始化那一路
            # 会变成 bf16，检查点尺寸和数值行为都跟别的实验不一致（实测最终评测与最佳轮对不上）。
            lm = lm.to(dtype)
        if grad_ckpt:
            lm.gradient_checkpointing_enable()
        self.lm = lm
        self.dtype_ = dtype
        self._grad_ckpt = bool(grad_ckpt)
        self.peft = None            # 挂了 LoRA 时指向 peft 的 PeftModel，否则为 None

    def resize(self, vocab_size):
        self.lm.resize_token_embeddings(vocab_size)

    def attach_lora(self, rank=8, alpha=16, dropout=0.0, targets=("q_proj", "v_proj"),
                    sid_lo=None, train_sid=True):
        """在骨干的指定投影上挂 LoRA（peft），其余参数全部冻结。

        一个容易踩的坑：`get_peft_model` 是**原地注入**——它把目标 Linear 换成
        `LoraLinear`（内含 `base_layer` + `lora_A`/`lora_B`），返回的 `PeftModel` 只是外壳。
        所以这里让 `self.lm` 继续指向原始的 Qwen2ForCausalLM：所有前向、`.model.layers`、
        `get_output_embeddings()` 的用法一字不改，且计算自动经过 LoRA 层。
        若把 `self.lm` 换成 PeftModel，`self.lm.model` 会解析成 CausalLM 而不是 Qwen2Model，
        `backbone` 和取层的代码会全部失效。
        另有一件事必须做对：SID token 是新增进词表的，它们的嵌入行是**随机初始化**的。
        只训 LoRA、把整张嵌入表冻住，新 token 就永远没有表示——实测 rank 8 + lr 3e-4 时
        四个 epoch 的 loss 只从 5.25 掉到 3.69（全参数版第 2 轮就 0.64），test R@10 0.0033，
        等于随机。所以这里默认把嵌入表的新增 SID 行也解冻（train_sid=True），
        并用钩子把原词表行的梯度清零——与 `freeze("sid")` 的写法一致。
        注意权重衰减会绕过梯度直接改参数，嵌入表必须落在 weight_decay=0 的参数组，
        见 train.py 的 param_groups()。

        返回值是写进日志的说明字典（实际可训练参数由 n_params(True) 统计，
        其中嵌入表只有 SID 行真正受训，见 sid_param）。
        """
        if self.peft is not None:
            raise RuntimeError("LoRA 已经挂载过，不能重复挂载")
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                         target_modules=list(targets), task_type="CAUSAL_LM")
        self.peft = get_peft_model(self.lm, cfg)
        if self._grad_ckpt:
            # 梯度检查点会丢掉输入的 requires_grad，而 LoRA 冻结了基座，
            # 不给输入挂上 requires_grad 的话反向会报 "none of the inputs have requires_grad=True"
            self.lm.enable_input_require_grads()
        lora_names = [n for n, _ in self.lm.named_parameters() if "lora_" in n]
        n_a = sum(1 for n in lora_names if "lora_A" in n)
        n_b = sum(1 for n in lora_names if "lora_B" in n)
        info = {"mode": "lora", "rank": rank, "alpha": alpha, "dropout": dropout,
                "targets": list(targets), "lora_A": n_a, "lora_B": n_b,
                "lora_params": int(sum(p.numel() for n, p in self.lm.named_parameters()
                                       if "lora_" in n and p.requires_grad))}

        info["train_sid"] = bool(train_sid and sid_lo is not None)
        if not info["train_sid"]:
            info["sid_rows"] = 0
            info["sid_param"] = 0
            info["trainable_params"] = self.n_params(True)
            return info

        # get_peft_model 已经把全部非 LoRA 参数冻结了，这里必须在它之后解冻嵌入表
        emb = self.lm.get_input_embeddings().weight
        out = self.lm.get_output_embeddings().weight
        tied = emb.data_ptr() == out.data_ptr()
        lo = int(sid_lo)
        if lo > emb.shape[0]:
            raise ValueError(f"sid_lo={lo} 超出词表大小 {emb.shape[0]}")

        def zero_old(grad):
            g = grad.clone()
            g[:lo] = 0
            return g

        emb.requires_grad_(True)
        self._freeze_hooks = [emb.register_hook(zero_old)]
        if not tied:
            out.requires_grad_(True)
            self._freeze_hooks.append(out.register_hook(zero_old))
        info.update({"sid_lo": lo, "tied_embeddings": tied,
                     "sid_rows": int(emb.shape[0] - lo),
                     "sid_param": int((emb.shape[0] - lo) * emb.shape[1] * (1 if tied else 2))})
        # 嵌入表整张是 requires_grad=True（靠钩子清梯度），所以 n_params(True) 多算了原词表行，
        # 这里扣掉，才是真正受训的参数个数
        info["trainable_params"] = max(self.n_params(True) - int(lo * emb.shape[1]) * (1 if tied else 2), 0)
        return info

    def merge_lora(self, path):
        """把 LoRA 增量并入基座权重，写出普通结构的 state_dict（键名与未挂 LoRA 时一致）。

        `merge_and_unload` 会就地改写基座、移除适配器，因此只能在训练与最终评测**结束之后**调用。
        产物可以直接给 RL 阶段、或者任何普通 MiniOneRec 加载。
        """
        if self.peft is None:
            raise RuntimeError("没有挂 LoRA，merge_lora 无从谈起")
        merged = self.peft.merge_and_unload()
        if merged is not None and merged is not self.lm:
            self.lm = merged
        # 键名加上 "lm." 前缀：与 MiniOneRec 自身的 state_dict 完全一致，
        # 这样 RL 阶段和普通 MiniOneRec 都能直接 load_state_dict。
        torch.save({"lm." + k: v for k, v in self.lm.state_dict().items()}, path)
        return path

    def freeze(self, mode="none", n_last=0, sid_lo=None):
        """部分冻结：把可训练参数压到远小于全参数，用来检验「容量过剩」是不是瓶颈。

        mode：
          none      全参数训练（默认，与官方一致）
          sid       只训练新增的 SID token 嵌入行（原词表行的梯度被钩子清零）
          sid+last  在 sid 基础上再解冻最后 n_last 个 transformer 层和最终 norm

        Qwen2.5-0.5B 的 `tie_word_embeddings=True`，输入嵌入与输出头是同一个张量，
        所以只需挂一个钩子；若将来换成不共享的骨干，这里要对 lm_head 再挂一次。
        返回 (可训练参数量, 说明字典)。
        """
        if mode == "none":
            for p in self.parameters():
                p.requires_grad_(True)
            return self.n_params(True), {"mode": mode}
        if sid_lo is None:
            raise ValueError("冻结模式需要 sid_lo（新增 SID token 的起始编号）")
        for p in self.parameters():
            p.requires_grad_(False)

        emb = self.lm.get_input_embeddings().weight
        out = self.lm.get_output_embeddings().weight
        tied = emb.data_ptr() == out.data_ptr()
        lo = int(sid_lo)

        # 只让新增的 SID 行接收梯度：整张表保持 requires_grad=True，用钩子把原词表行的梯度清零。
        # 注意权重衰减会绕过梯度直接改参数（p -= lr·wd·p），使冻结行照样漂移，所以嵌入表必须
        # 放进 weight_decay=0 的参数组——见 train.py 的 param_groups()。
        def zero_old(grad):
            g = grad.clone()
            g[:lo] = 0
            return g

        emb.requires_grad_(True)
        self._freeze_hooks = [emb.register_hook(zero_old)]
        if not tied:
            out.requires_grad_(True)
            self._freeze_hooks.append(out.register_hook(zero_old))

        info = {"mode": mode, "sid_lo": lo, "tied_embeddings": tied, "n_last": 0}
        if mode == "sid+last" and n_last > 0:
            layers = self.lm.model.layers
            n_last = min(n_last, len(layers))
            for layer in layers[-n_last:]:
                for p in layer.parameters():
                    p.requires_grad_(True)
            for p in self.lm.model.norm.parameters():
                p.requires_grad_(True)
            info["n_last"] = n_last
            info["n_layers_total"] = len(layers)
        # 嵌入整张表都算「可训练」，但实际只有 SID 行有梯度，这里报真实受训的行数
        info["sid_rows"] = int(emb.shape[0] - lo)
        info["sid_param"] = int((emb.shape[0] - lo) * emb.shape[1] * (1 if tied else 2))
        n_tr = self.n_params(True) - int(lo * emb.shape[1]) * (1 if tied else 2)
        return max(n_tr, 0), info

    def n_params(self, trainable_only=False):
        ps = self.parameters() if not trainable_only else (p for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in ps)

    def backbone(self, ids, att, cache=None, pos=None):
        out = self.lm.model(input_ids=ids, attention_mask=att, past_key_values=cache,
                            position_ids=pos, use_cache=True)
        return out.last_hidden_state, out.past_key_values

    def forward(self, ids, att, pos=None):
        return self.lm(input_ids=ids, attention_mask=att, position_ids=pos).logits

    @staticmethod
    def masked_lm_loss(logits, labels):
        """因果语言模型损失：位置 t 的输出预测第 t+1 个 token，只在 labels != -100 处计入。返回 (loss, 有效 token 数)。

        labels 与 input_ids 逐位对齐（与 HF 的 labels= 约定相同），这里内部右移一位：
        logits[:, :-1] 对 labels[:, 1:]。漏掉这一步就成了「预测当前输入 token」的复制任务，
        loss 很低但生成完全无效（第一次冒烟就是这样：loss 0.80、R@20 0.001）。
        不用布尔索引（部分后端不支持），用乘法加权；不用 F.cross_entropy（空输入会报错），
        手动 log_softmax。
        """
        logits = logits[:, :-1]
        labels = labels[:, 1:]
        h = logits.reshape(-1, logits.shape[-1]).float()
        y = labels.reshape(-1)
        # 权重：label 只有两种取值——-100（不算损失）或合法 token id（>= 0）。
        # 用 (y+100).clamp(0,1) 得到 0/1，全程不产生 bool 张量（部分后端 bool 算子支持不全）；
        # 比 (y != -100) 更稳，也不用布尔索引。
        w = (y + 100).clamp(min=0, max=1).to(h.dtype)
        n_tok = float(w.sum().item())
        if n_tok == 0:
            return h.sum() * 0.0, 0.0
        logp = F.log_softmax(h, dim=-1)
        onehot = F.one_hot(y.clamp(min=0), h.shape[-1]).to(logp.dtype)
        return (-(logp * onehot).sum(-1) * w).sum() / n_tok, n_tok


def sid_mask_bias(n_vocab, sid_lo, sid_hi, device, eos_id=-1):
    """把非语义 ID 的 token 一律压到 -1e9：一步生成只允许出现 SID token（以及结束符）。

    这是"词表层"的约束（保证生成的东西至少是合法 token），"组合层"的约束由前缀树负责。
    只需建一次，之后每步复用。
    """
    bias = torch.full((n_vocab,), NEG, device=device)
    bias[sid_lo:sid_hi + 1] = 0.0
    if eos_id >= 0:
        bias[eos_id] = 0.0
    return bias


@torch.no_grad()
def beam_search(model, trie, prompt_ids, prompt_mask, beam, kmax, sid_lo, sid_hi, device,
                eos_id, prompt_chunk=8):
    """前缀树约束束搜索。

    prompt_ids (B, L) int64（左侧 padding，mask 里 padding 为 0），已移入 device 前是 numpy。
    返回 (topk (B, kmax) int64, stats)。
    """
    model.eval()
    B = prompt_ids.shape[0]
    bias = sid_mask_bias(model.lm.get_output_embeddings().weight.shape[0], sid_lo, sid_hi, device, eos_id)
    W = model.lm.get_output_embeddings().weight
    toks = [t[0].to(device) for t in trie.tables]
    nxts = [t[1].to(device) for t in trie.tables]
    itms = [t[2].to(device) for t in trie.tables]

    out = np.zeros((B, kmax), dtype=np.int64)
    fill_sum, short = 0.0, 0
    off = sid_lo - 1                     # 码本编号 1..V -> 模型词表编号 sid_lo..sid_hi
    for s0 in range(0, B, prompt_chunk):
        pid = prompt_ids[s0:s0 + prompt_chunk]
        pmk = prompt_mask[s0:s0 + prompt_chunk]
        top, st = _beam_chunk(model, toks, nxts, itms, W, bias, pid, pmk, beam, kmax, device, off, eos_id)
        out[s0:s0 + prompt_chunk] = top
        fill_sum += st["fill_mean"] * len(pid)
        short += st["short"]
    n = max(B, 1)
    return out, {"fill_mean": round(fill_sum / n, 3), "short": short, "n": B}


@torch.no_grad()
def _eos_cand(score, lp, itm_col, eos_id):
    """结束符候选的分数：只有当前缀本身是完整 SID（itm > 0）时才允许结束。

    树表的第 0 列只是占位（MiniOneRec 里 bos/eos 传 -1），不能用它取概率：
    这里直接用模型词表里真正的结束符 `<|im_end|>`，它的 index 在基础词表里，
    靠 sid_mask_bias(eos_id=...) 放行。
    不用布尔索引：用 itm.clamp(0,1) 当开关相乘。
    """
    ok = itm_col.view(-1, 1).clamp(0, 1).to(lp.dtype)
    return score + lp[:, eos_id:eos_id + 1] * ok + (1.0 - ok) * NEG


def _beam_chunk(model, toks, nxts, itms, W, bias, pid, pmk, beam, kmax, device, off, eos_id):
    pid = torch.from_numpy(np.ascontiguousarray(pid)).to(device)
    pmk = torch.from_numpy(np.ascontiguousarray(pmk)).to(device)
    B, L = pid.shape
    # 位置编号按 cumsum(mask)-1 算：左侧 padding 不占位置，真实 token 从 0 开始，
    # 与训练时一致（RoPE 只看相对距离，但两边口径统一能避免差一位的隐患）
    ppos = pmk.cumsum(1).sub(1).clamp(min=0).to(torch.long)
    h, cache = model.backbone(pid, pmk, pos=ppos)           # 一次算完整个 prompt
    cache = _cache_rep(cache, beam)
    att = pmk.unsqueeze(1).expand(B, beam, L).reshape(B * beam, L)          # (B*beam, L)
    # 左 padding 下每条的真实长度不同，位置编号从真实长度接着往下数（与训练时一致）
    pos = pmk.sum(1).to(torch.long).unsqueeze(1).expand(B, beam).reshape(-1, 1)

    done_it, done_sc = [], []

    # ---- 第 0 步：全部样本都在根节点 ----
    lp = torch.log_softmax((h[:, -1] @ W.t()).float() + bias, dim=-1)       # (B, V)
    root = torch.zeros(B, dtype=torch.long, device=device)
    tok, nxt, itm = toks[0][root], nxts[0][root], itms[0][root]             # (B, W)
    # 深度 0（根节点）在每个深度表里只有一行，但 gather 后是 (B, W) 或 (B,) 取决于表宽；统一成二维
    tok, nxt, itm = (tok.view(B, -1) if tok.dim() == 1 else tok,
                     nxt.view(B, -1) if nxt.dim() == 1 else nxt,
                     itm.view(B, -1) if itm.dim() == 1 else itm)
    if tok.shape[1] - 1 < beam:                                            # 小码本才会发生：补无效列
        pad = beam - (tok.shape[1] - 1)
        tok = torch.cat([tok, torch.zeros(B, pad, dtype=tok.dtype, device=device)], 1)
        nxt = torch.cat([nxt, torch.full((B, pad), -1, dtype=nxt.dtype, device=device)], 1)
    cand = lp.gather(1, (tok.clamp(min=0) + off).clamp(max=W.shape[0] - 1))
    done_it.append(itm[:, :1])
    done_sc.append(_eos_cand(torch.zeros(B, 1, dtype=lp.dtype, device=device), lp, itm[:, 0], eos_id))
    score, sel = cand[:, 1:].topk(beam, dim=1)                             # (B, beam)
    sel = sel + 1
    node = nxt.gather(1, sel)
    score = score + node.clamp(max=0).to(score.dtype) * (-NEG)
    dec_tok = (tok.gather(1, sel) + off).reshape(B * beam, 1)
    node = node.clamp(min=0).reshape(B * beam)
    score = score.reshape(B * beam)

    # ---- 第 1..Lmax 步 ----
    for d in range(1, trie_Lmax(toks) + 1):
        # 注意 node 是 (B*beam,)，取出来的表就是 (B*beam, W)，与 lp 的 (B*beam, V) 对齐
        tok, nxt, itm = toks[d][node], nxts[d][node], itms[d][node]         # (B*beam, W)
        # 掩码必须先扩到「已缓存 + 本次 1 个 token」的长度再前向：cache 已有 L+d-1 个 key，
        # 本次输入再加 1 个，mask 长度要是 L+d。先前向再补 mask 会让每步少覆盖一个位置。
        att = torch.cat([att, torch.ones(B * beam, 1, dtype=att.dtype, device=device)], 1)
        hh, cache = model.backbone(dec_tok, att, cache=cache, pos=pos)
        pos = pos + 1
        lp = torch.log_softmax((hh[:, -1] @ W.t()).float() + bias, dim=-1)
        cand = score.view(-1, 1) + lp.gather(1, (tok.clamp(min=0) + off).clamp(max=W.shape[0] - 1))
        done_it.append(itm.view(B, beam))
        done_sc.append(_eos_cand(score.view(-1, 1), lp, itm, eos_id).view(B, beam))
        Wd = tok.shape[1]
        if d == trie_Lmax(toks):
            break
        flat = cand[:, 1:].reshape(B, beam * (Wd - 1))
        flat_nxt = nxt[:, 1:].reshape(B, beam * (Wd - 1))
        # 只有"还能往下走"的子节点（nxt>=0）参与 beam 竞争：nxt=-1 的是叶子，
        # 它已经在上面 EOS 列结算过，再让它占 beam 名额会把别的路径挤掉。
        leaf = flat_nxt.clamp(max=0).to(flat.dtype) * (-NEG)               # -1 -> -NEG，其余 0
        score, sel = (flat + leaf).topk(beam, dim=1)                       # 跨 beam 统一排序
        score = score - leaf.gather(1, sel)                                # 去掉惩罚项，恢复真实分数
        parent = sel // (Wd - 1)
        col = (sel % (Wd - 1) + 1).reshape(-1, 1)
        row = (torch.arange(B, device=device, dtype=torch.long).unsqueeze(1) * beam + parent).reshape(-1)
        # 必须取「父 beam」那一行：分数来自 parent 的 flat 项，子节点和 token 也要来自同一行。
        # 如果按新 beam 序号取行，就会把某条 beam 的分数嫁接到另一条 beam 的 token 上。
        node = nxt[row].gather(1, col).reshape(-1)
        score = score.reshape(-1) + node.clamp(max=0).to(score.dtype) * (-NEG)
        dec_tok = (tok[row].gather(1, col) + off).reshape(-1, 1)
        node = node.clamp(min=0)
        # 关键点：无效路径（node=-1，或上游分数已被压到 NEG）必须在下一层开启前就剔除，
        # 否则它们会占住 beam 名额、并在后续层被误判成"还有效"，把真正的候选挤掉。
        score = torch.where(score < NEG / 2, torch.full_like(score, NEG), score)
        cache = _cache_select(cache, row)                                  # beam 重排
        att = att[row]
        pos = pos[row]

    it = torch.cat([x.reshape(B, -1) for x in done_it], dim=1).cpu().numpy()
    sc = torch.cat([x.reshape(B, -1).float() for x in done_sc], dim=1).cpu().numpy()
    valid = (it > 0) & (sc > NEG / 2)
    sc = np.where(valid, sc, -np.inf)
    order = np.argsort(-sc, axis=1, kind="stable")
    ordered = np.take_along_axis(np.where(valid, it, 0), order, axis=1)
    # 同一商品可能经多条 beam 到达（不同路径），按分数顺序去重
    out = np.zeros((B, kmax), dtype=np.int64)
    for b in range(B):
        seen, j = set(), 0
        for v in ordered[b]:
            if v and int(v) not in seen:
                seen.add(int(v))
                out[b, j] = v
                j += 1
                if j == kmax:
                    break
    top = out
    if top.shape[1] < kmax:
        top = np.pad(top, ((0, 0), (0, kmax - top.shape[1])))
    fill = valid.sum(1)
    return top.astype(np.int64), {"fill_mean": float(fill.mean()), "fill_min": int(fill.min()),
                                  "short": int((fill < kmax).sum())}


def trie_Lmax(tables):
    return len(tables) - 1
