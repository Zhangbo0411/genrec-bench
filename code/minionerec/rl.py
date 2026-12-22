"""MiniOneRec 的强化学习阶段：从 SFT 检查点出发，用 GRPO 继续优化推荐目标。

与官方实现（AkaliKong/MiniOneRec 的 rl.py / minionerec_trainer.py）对齐的部分：
- rollout：前缀树约束束搜索，束宽 = 组大小 G（默认 16），每个 prompt 得到 G 个互不相同的商品；
- 奖励 = 规则奖励 + 排序奖励（reward_type="ranking"）：
    规则奖励：候选等于目标得 1，否则 0；
    排序奖励：未命中的候选按束内名次 i（0 起）罚 -1/log2(i+2)，G 个名次的罚值归一化到总和为 -1；
             命中的候选得 0；组内没有任何命中时整组排序奖励全为 0；
- 优势：组内标准化 (r - mean) / (std + 1e-4)，std 为无偏估计；
- 目标：GRPO，每批 rollout 只更新一次（num_iterations = 1），所以重要性比值恒为 1、不需要裁剪；
  KL 用 k3 估计 exp(ref - logp) - (ref - logp) - 1，系数 beta = 1e-3；
  参考模型每 ref_sync_steps 步按 ref = a * 策略 + (1 - a) * ref 同步（TRL 的 sync_ref_model，默认 512 / 0.6）；
- 优化：AdamW lr 1e-5、3% 预热 + 余弦、梯度裁剪 0.3、无权重衰减；
- 数据：推荐任务 + 输出空间封闭的对齐任务（商品文本 → SID）；SID → 标题是开放输出，不进 RL（与论文一致）。

有意的差异（都记录在 results.json 的 args 里）：
- --rl_prompts 设为 0 时每轮遍历所有推荐 prompt，正值用于抽取子集；
- 组内没有命中时优势全为 0，此时这组唯一的梯度只来自 beta·KL（beta = 1e-3）。--skip_zero_adv 1
  可跳过这些组的前向/反向，也会略去其 KL 梯度。主实验设为 0，保留这些组；
- 官方束搜索带 do_sample（beam sample）；这里是确定性的约束束搜索。
"""
from __future__ import annotations

import argparse
import json
import datetime
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minionerec import data as D  # noqa: E402
from minionerec.model import MiniOneRec, beam_search  # noqa: E402
from minionerec.train import make_parser_batches, per_item_hist, pick_device, set_seed  # noqa: E402
from recbench.cost import card_hours, measure_inference  # noqa: E402
from recbench.data import load_dataset, save_item_map  # noqa: E402
from recbench.evaluator import Evaluator, format_line  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--semid_dir", required=True)
    p.add_argument("--model_dir", required=True, help="Qwen2.5-0.5B 目录（只用来建结构和分词器）")
    p.add_argument("--sft_ckpt", required=True, help="SFT 阶段的 best.pt；空字符串表示直接从预训练权重开始（仅测试用）")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="last_out", choices=["last_out", "timestamp", "official"])
    p.add_argument("--max_len", type=int, default=20)
    # GRPO
    p.add_argument("--group", type=int, default=16, help="组大小 G = rollout 束宽（官方 num_generations=16）")
    p.add_argument("--beta", type=float, default=1e-3, help="KL 系数（官方 rl.sh 为 1e-3）")
    p.add_argument("--kl_cap", type=float, default=10.0,
                   help="逐 token KL 上限（k3 估计无上界，实测单步能到 1e9）；0 = 不截断")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max_grad_norm", type=float, default=0.3)
    p.add_argument("--warmup", type=float, default=0.03)
    p.add_argument("--prompts_per_step", type=int, default=32, help="每个优化步的 prompt 数；候选数 = 该值 × G（默认 512）")
    p.add_argument("--micro_prompts", type=int, default=2, help="一次反向传播的 prompt 数（显存控制）")
    p.add_argument("--rollout_batch", type=int, default=32, help="rollout 束搜索每批 prompt 数")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--rl_prompts", type=int, default=0, help="每轮抽多少条推荐 prompt；0 = 全部训练样本")
    p.add_argument("--align_ratio", type=float, default=0.1, help="每条推荐 prompt 配多少条 文本→SID 对齐 prompt")
    p.add_argument("--align_max_chars", type=int, default=300)
    p.add_argument("--lora_rank", type=int, default=0,
                   help="RL 也走 LoRA：秩；0 = 关闭。>0 时与 --freeze_mode 互斥，"
                        "参考模型仍是完整 SFT 策略（只做前向）")
    p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--lora_targets", default="q_proj,v_proj")
    p.add_argument("--lora_train_sid", type=int, default=1, choices=[0, 1],
                   help="是否同时训练新增 SID token 的嵌入行（与 SFT 保持一致）")
    p.add_argument("--ref_sync_steps", type=int, default=512, help="参考模型同步间隔；0 = 参考模型始终是 SFT 检查点")
    p.add_argument("--ref_mixup", type=float, default=0.6)
    p.add_argument("--skip_zero_adv", type=int, default=1, help="跳过优势全为 0 的组（见模块说明）")
    p.add_argument("--reward", default="ranking", choices=["ranking", "rule"])
    # 评测与杂项
    p.add_argument("--eval_every", type=int, default=0, help="每多少个优化步在 valid 上评测；0 = 每轮结束评测")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--beam", type=int, default=0, help="评测束宽，0 = 与最大 K 对齐")
    p.add_argument("--ks", default="5,10,20")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--max_users", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=0, help="总优化步数上限（冒烟用）")
    p.add_argument("--time_budget_sec", type=float, default=0, help=">0 时训练超时即停（不含评测）")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--latency_iters", type=int, default=20)
    p.add_argument("--probe_n", type=int, default=512)
    p.add_argument("--grad_ckpt", type=int, default=0)
    p.add_argument("--freeze_mode", default="none", choices=["none", "sid", "sid+last"],
                   help="RL 阶段的部分冻结，与 SFT 同一套实现：none 全参数（官方口径）、"
                        "sid 只训练 SID 嵌入行、sid+last 再解冻最后 --freeze_last 层和最终 norm")
    p.add_argument("--freeze_last", type=int, default=12, help="sid+last 模式解冻的末尾层数")
    p.add_argument("--amp", default="bf16", choices=["none", "bf16"])
    p.add_argument("--save_last", type=int, default=0, help="1 = 结束时把参数另存为 last.pt（验收用；平时只存最佳）")
    p.add_argument("--dist_backend", default="auto", choices=["auto", "nccl", "gloo"],
                   help="多卡通信后端；auto 在加速卡上依次尝试 nccl、gloo")
    p.add_argument("--dist_timeout", type=int, default=7200,
                   help="集合通信超时（秒）。rank 0 写检查点、算指标时其他卡要等，默认 10 分钟不够")
    return p.parse_args(argv)


# ---------------------------------------------------------------- 分布式
def dist_setup(backend="auto", timeout_sec=7200):
    """torchrun 启动时初始化进程组，返回 (rank, world, 是否分布式)。单进程时 world=1、不做任何集合通信。"""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if not dist.is_available():
        return 0, 1, False
    if dist.is_initialized():                              # 调用方已经建好进程组（例如测试脚手架），直接复用
        return dist.get_rank(), dist.get_world_size(), dist.get_world_size() > 1
    if world <= 1:
        return 0, 1, False
    # auto 在 CUDA 加速卡上先试 nccl，没有加速卡时退回 gloo。
    auto = ("nccl", "gloo") if torch.cuda.is_available() else ("gloo",)
    grid = auto if backend == "auto" else (backend,)
    last = None
    for b in grid:
        try:
            dist.init_process_group(backend=b, timeout=datetime.timedelta(seconds=timeout_sec))
            if dist.get_world_size() != world:
                raise RuntimeError(f"world_size {dist.get_world_size()} != {world}")
            return dist.get_rank(), world, True
        except Exception as e:                             # noqa: BLE001
            last = f"{b}: {type(e).__name__}: {e}"
            if dist.is_initialized():                      # 初始化到一半失败时先拆掉，再试下一个后端
                dist.destroy_process_group()
    raise RuntimeError(f"分布式初始化失败（{last}）")


def fill_missing_grads(params):
    """本卡没有样本的参数补 0 梯度，保证各 rank 发起的 all_reduce 形状与次数完全一致。"""
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)


def all_reduce_grads(params, bucket_numel=50_000_000):
    """把各 rank 的梯度求和。每步的损失按全局候选数归一化，所以求和的梯度 = 单卡的精确等价。

    每个 rank 必须发起「完全相同」的集合通信序列，否则会互相等死（watchdog 超时）。所以：
    - 本卡这一步没有可训练样本（梯度为 None）时也要参与，用 0 补位；
    - 按固定顺序分桶（每桶约 5000 万个数、200 MB），避免一次拼出 2 GB 的大缓冲区。
    """
    if not dist.is_initialized():
        return
    fill_missing_grads(params)
    bucket = []
    size = 0
    for p in params + [None]:
        if p is not None:
            bucket.append(p)
            size += p.numel()
        if bucket and (p is None or size >= bucket_numel):
            buf = torch.cat([q.grad.reshape(-1) for q in bucket])
            dist.all_reduce(buf)
            off = 0
            for q in bucket:
                n = q.numel()
                q.grad.copy_(buf[off:off + n].view_as(q.grad))
                off += n
            bucket, size = [], 0


def gather_rows(arr, n_total, device):
    """把各 rank 按连续分片算出的结果（二维 int64 数组）收齐到每个 rank，恢复原始顺序。"""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return arr
    world = dist.get_world_size()
    per = -(-n_total // world)
    t = torch.full((per, arr.shape[1]), -1, dtype=torch.long, device=device)
    if len(arr):
        t[:len(arr)] = torch.from_numpy(np.ascontiguousarray(arr)).to(device)
    outs = [torch.empty_like(t) for _ in range(world)]
    dist.all_gather(outs, t)
    return torch.cat(outs, 0)[:n_total].cpu().numpy()


def shard_range(n, rank, world):
    per = -(-n // world)
    return min(rank * per, n), min((rank + 1) * per, n)


def bcast_params(params):
    if not dist.is_initialized():
        return
    for p in params:
        dist.broadcast(p.data, 0)


# ---------------------------------------------------------------- 奖励与优势
def rank_penalties(G):
    """官方 ndcg_rule_reward 的罚值表：第 i 名（0 起）罚 -1/log2(i+2)，归一化到总和为 -1。"""
    raw = [-1.0 / math.log2(i + 2) for i in range(G)]
    s = sum(raw)
    return np.array([-r / s for r in raw])


def group_rewards(cands, target, G, kind="ranking"):
    """一组候选（按模型概率从高到低，0 = 无效/空位）的奖励，返回 (rewards, valid_mask)。

    cands: (G,) int；target: int。无效候选的奖励记 0，且不参与组内均值/方差。
    """
    cands = np.asarray(cands)[:G]
    valid = (cands > 0).astype(np.float64)
    hit = (cands == target).astype(np.float64) * valid
    r = hit.copy()                                           # 规则奖励
    if kind == "ranking" and hit.sum() > 0:
        pen = rank_penalties(G)[:len(cands)]
        r = r + (1.0 - hit) * pen * valid                     # 命中的候选得 0，未命中按名次罚
    return r * valid, valid


def group_advantages(r, valid, eps=1e-4):
    """组内标准化。只在有效候选上算均值与无偏标准差；有效候选少于 2 个时优势全 0。"""
    n = valid.sum()
    if n < 2:
        return np.zeros_like(r)
    mu = (r * valid).sum() / n
    sd = math.sqrt(((r - mu) ** 2 * valid).sum() / (n - 1))
    return (r - mu) / (sd + eps) * valid


# ---------------------------------------------------------------- 逐 token 对数概率
def build_pc(prompts, comps, pad_id):
    """[左 padding + prompt][completion + 右 padding]，返回 numpy (ids, att, comp_ids, comp_mask, P)。"""
    P = max(len(p) for p in prompts)
    C = max(len(c) for c in comps)
    n = len(prompts)
    ids = np.full((n, P + C), pad_id, dtype=np.int64)
    att = np.zeros((n, P + C), dtype=np.int64)
    cid = np.zeros((n, C), dtype=np.int64)
    cmk = np.zeros((n, C), dtype=np.float32)
    for i, (p, c) in enumerate(zip(prompts, comps)):
        ids[i, P - len(p):P] = p
        att[i, P - len(p):P] = 1
        ids[i, P:P + len(c)] = c
        att[i, P:P + len(c)] = 1
        cid[i, :len(c)] = c
        cmk[i, :len(c)] = 1.0
    return ids, att, cid, cmk, P


def completion_logps(model, ids, att, cid, P):
    """completion 每个位置的 log p(token | 之前所有 token)，形状 (n, C)。

    只对 completion 位置算输出层（15 万词表），省显存；位置编号与束搜索一致（cumsum(mask) - 1）。
    """
    pos = att.cumsum(1).sub(1).clamp(min=0)
    h = model.lm.model(input_ids=ids, attention_mask=att, position_ids=pos).last_hidden_state
    C = cid.shape[1]
    hc = h[:, P - 1:P - 1 + C]                                 # 位置 t 的输出预测第 t+1 个 token
    logits = model.lm.get_output_embeddings()(hc).float()
    return F.log_softmax(logits, dim=-1).gather(-1, cid.unsqueeze(-1)).squeeze(-1)


def grpo_loss(logp, ref_logp, adv, cmask, beta, denom, kl_cap=10.0):
    """官方 compute_loss（非 dapo/gspo 分支）：每条序列在 token 上取平均，再对整批求和 / denom。

    num_iterations = 1 时 old_logp = logp.detach()，比值 exp(logp - logp.detach()) 数值恒为 1，
    但梯度等于 ∇logp，即标准的策略梯度。

    kl_cap：k3 估计 exp(d) - d - 1 没有上界。实测（36,460 步）单步 KL 最大到 1.7e9，
    乘 β=1e-3 后损失 1e6，一步梯度就把权重推坏，随后越推越坏。这里把逐 token 的 KL 截到
    kl_cap，截断处梯度为 0，离群候选不再主导整步。kl_cap <= 0 表示不截断（保持官方原样）。
    返回 (loss, 平均 KL, 触发截断的 token 比例)。
    """
    ratio = torch.exp(logp - logp.detach())
    d = ref_logp - logp
    kl = torch.exp(d) - d - 1.0
    capped = (kl > kl_cap).to(kl.dtype) if kl_cap > 0 else torch.zeros_like(kl)
    if kl_cap > 0:
        kl = kl.clamp(max=kl_cap)
    tok = -(ratio * adv.unsqueeze(1) - beta * kl)
    n_tok = cmask.sum(1).clamp(min=1.0)
    seq = (tok * cmask).sum(1) / n_tok
    seq_kl = (kl * cmask).sum(1) / n_tok
    frac = (capped * cmask).sum() / cmask.sum().clamp(min=1.0)
    return seq.sum() / denom, seq_kl.detach().mean(), frac.detach()


@torch.no_grad()
def sync_ref(ref, policy, alpha):
    """TRL SyncRefModelCallback：ref = alpha * policy + (1 - alpha) * ref。

    必须**按参数名**配对，不能 zip。挂了 LoRA 的策略比参考模型多出 lora_A/lora_B，
    两个模型的参数个数不同，zip 会从某一层起整体错位，把形状不同的张量配到一起。
    部分设备上这种情况不会抛 Python 的形状错误，而是内核级 ASSERT-FAIL
    （实测在 step 512 第一次同步时崩，日志只有 add_tensor.cpp:272 一行）。
    """
    rmap = dict(ref.named_parameters())
    for name, pp in policy.named_parameters():
        pr = rmap.get(name)
        if pr is None:
            raise RuntimeError(f"sync_ref：参考模型缺少参数 {name}")
        if tuple(pr.shape) != tuple(pp.shape):
            raise RuntimeError(f"sync_ref：{name} 形状不一致 {tuple(pr.shape)} vs {tuple(pp.shape)}")
        pr.data.mul_(1.0 - alpha).add_(pp.data.to(pr.dtype), alpha=alpha)


# ---------------------------------------------------------------- 主流程
def main(argv=None):
    wall_t0 = time.time()
    args = parse_args(argv)
    from transformers import AutoTokenizer
    set_seed(args.seed)
    rank, world, is_dist = dist_setup(args.dist_backend, args.dist_timeout)
    if is_dist and torch.cuda.is_available():
        local = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = pick_device(args.device)
    is_main = rank == 0
    if is_main:
        os.makedirs(args.out, exist_ok=True)
    total_gpus = world
    logf = open(os.path.join(args.out, "log.jsonl"), "a") if is_main else None

    def emit(rec):
        """只有 rank 0 写日志（多卡时其余 rank 的输出会与它交错）。"""
        if not is_main:
            return
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logf.flush()

    env = {"torch": torch.__version__, "device": str(device),
           "rank": rank, "world_size": world, "distributed": is_dist}
    if device.type == "cuda":
        env["device_name"] = torch.cuda.get_device_name(device)
        env["device_count"] = torch.cuda.device_count()
    emit({"event": "start", "stage": "rl", "args": vars(args), "env": env})
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=(args.amp == "bf16" and device.type == "cuda"))

    # ---------------- 数据、码本、词表 ----------------
    ds = load_dataset(args.data_dir, args.split, args.max_users)
    if is_main:                                        # 只有 rank 0 写输出目录，其余 rank 只读数据
        save_item_map(ds, os.path.join(args.out, "item2id.json"))
    ks = tuple(int(k) for k in args.ks.split(","))
    ev = Evaluator(ds, ks=ks)
    sel_metric = "ndcg@10" if 10 in ks else f"ndcg@{max(ks)}"
    sid, sid_tokens, per_item = D.load_sid(args.semid_dir)
    if sid.shape[0] - 1 != ds.n_items:
        raise RuntimeError(f"码本商品数 {sid.shape[0] - 1} 与数据集 {ds.n_items} 不一致")
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    sid_lo, sid_hi, _ = D.add_sid_tokens(tok, sid_tokens)
    pad_id = tok.pad_token_id
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    comp_ids = [None] + [D.target_ids(tok, per_item[i])[0] for i in range(1, len(per_item))]   # 商品 → SID + eos

    from tiger.trie import SidTrie
    trie = SidTrie(sid, bos=-1, eos=-1, device=device)

    # ---------------- 策略与参考模型 ----------------
    def build():
        m = MiniOneRec(args.model_dir, dtype=torch.float32, grad_ckpt=bool(args.grad_ckpt))
        m.resize(len(tok))
        if args.sft_ckpt:
            m.load_state_dict(torch.load(args.sft_ckpt, map_location="cpu", weights_only=True))
        return m.to(device)

    model = build()
    bcast_params(list(model.parameters()))            # 各 rank 从同一检查点出发（显式同步，防止加载顺序差异）
    # 部分冻结：必须在建好参数之后、ref 之前。ref 要保留完整可训练形状（它只做前向，不受影响），
    # 但优化器只收 requires_grad 的叶子，所以冻结后 opt 自动变小。
    if args.lora_rank > 0:
        # RL 也沿用 SFT 的可训练集合：适配器 + 新增 SID 行的嵌入。
        # 注意 sft_ckpt 必须是合并后的普通结构（即 LoRA 运行的 best_merged.pt），
        # 换成 peft 结构的 best.pt 会因为多了 base_layer 键而加载失败。
        if args.freeze_mode != "none":
            raise SystemExit("--lora_rank 与 --freeze_mode 不能同时使用")
        freeze_info = model.attach_lora(args.lora_rank, args.lora_alpha, args.lora_dropout,
                                        [t for t in args.lora_targets.split(",") if t],
                                        sid_lo=sid_lo, train_sid=bool(args.lora_train_sid))
        n_trainable = freeze_info["trainable_params"]
        # 适配器初始化用全局 RNG，各 rank 必须显式对齐，否则第一步梯度就不是同一个模型
        bcast_params(list(model.parameters()))
    else:
        n_trainable, freeze_info = model.freeze(args.freeze_mode, args.freeze_last, sid_lo)
    ref = build() if args.beta > 0 else None
    if ref is not None and args.lora_rank > 0:
        # 参考模型必须与策略结构一致（同样挂适配器），否则 sync_ref 无从配对。
        # 适配器零初始化 ⇒ 它的「有效策略」仍等于 SFT 检查点，KL 起点不受影响。
        ref.attach_lora(args.lora_rank, args.lora_alpha, args.lora_dropout,
                        [t for t in args.lora_targets.split(",") if t],
                        sid_lo=sid_lo, train_sid=bool(args.lora_train_sid))
    if ref is not None:
        bcast_params(list(ref.parameters()))
        ref.eval()
        for p_ in ref.parameters():
            p_.requires_grad_(False)
    n_params = model.n_params()
    emit({"event": "model", "params": n_params, "sft_ckpt": args.sft_ckpt, "ref_model": ref is not None,
          "sid_token_range": [sid_lo, sid_hi], "eos_id": eos_id,
          "trainable_params": n_trainable,
          "trainable_frac": round(n_trainable / n_params, 4), "freeze": freeze_info})

    # ---------------- RL prompt 池 ----------------
    hist, tgt = D.build_examples(ds.train_seqs, per_item, args.max_len)
    rec_pool = [(D.prompt_ids(tok, per_item_hist(h, per_item, args.max_len)), int(t)) for h, t in zip(hist, tgt)]
    align_pool = []
    if args.align_ratio > 0:
        pairs = D.build_align_examples(args.data_dir, per_item, ("item2sid",), args.align_max_chars)
        sid2item = {tuple(per_item[i]): i for i in range(1, len(per_item)) if per_item[i]}
        for text, st in pairs["item2sid"]:
            align_pool.append((D.align_prompt_ids(tok, "item2sid", text), sid2item[tuple(st)]))
    n_rec = len(rec_pool) if args.rl_prompts <= 0 else min(args.rl_prompts, len(rec_pool))
    n_al = int(round(args.align_ratio * n_rec)) if align_pool else 0
    steps_per_epoch = int(math.ceil((n_rec + n_al) / args.prompts_per_step))
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    per_rank = args.prompts_per_step // world
    if per_rank * world != args.prompts_per_step:
        raise SystemExit(f"--prompts_per_step={args.prompts_per_step} 不能被卡数 {world} 整除")
    emit({"event": "rl_data", "rec_pool": len(rec_pool), "align_pool": len(align_pool),
          "rec_per_epoch": n_rec, "align_per_epoch": n_al, "steps_per_epoch": steps_per_epoch,
          "total_steps": total_steps, "prompts_per_step": args.prompts_per_step,
          "prompts_per_rank": per_rank, "global_candidates_per_step": args.prompts_per_step * args.group})

    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad],
                            lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    warm = max(1, int(args.warmup * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total_steps)))))

    beam_eval = args.beam or ev.ks[-1]

    def predict(hist_lists, beam):
        p_ids, p_mask = make_parser_batches(hist_lists, per_item, tok, args.max_len, pad_id)
        return beam_search(model, trie, p_ids, p_mask, beam=beam, kmax=beam, sid_lo=sid_lo, sid_hi=sid_hi,
                           device=device, eos_id=eos_id, prompt_chunk=args.eval_batch)

    def predict_all(hist_lists, beam):
        """全部 rank 一起推理：各算连续的一段，再 all_gather 拼回原顺序。单卡时就是 predict。

        所有 rank 都必须调用它（里面有集合通信）；返回的 top 在每个 rank 上都完整。
        """
        model.eval()
        n = len(hist_lists)
        a, b = shard_range(n, rank, world)
        if b > a:
            top, bst = predict(hist_lists[a:b], beam)
        else:
            top, bst = np.zeros((0, beam), dtype=np.int64), {"fill_mean": 0.0, "short": 0, "n": 0}
        if not is_dist:
            return top, bst
        top = gather_rows(top, n, device)
        st = torch.tensor([bst["fill_mean"] * (b - a), bst["short"], b - a], dtype=torch.float64, device=device)
        dist.all_reduce(st)
        st = st.tolist()
        return top, {"fill_mean": round(st[0] / max(st[2], 1), 3), "short": int(st[1]), "n": int(st[2])}

    def evaluate_valid():
        """所有 rank 分片推理，指标只在 rank 0 算（决策也只由 rank 0 做，再广播）。"""
        t = time.time()
        top, bst = predict_all(ds.valid.histories, beam_eval)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if not is_main:
            return None, bst, time.time() - t
        res = ev.evaluate(ds.valid, top)
        return res, bst, time.time() - t

    def save(path):
        if not is_main:
            return
        if device.type == "cuda":
            torch.cuda.synchronize()
        torch.save(model.state_dict(), path)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # ---------------- 第 0 步：SFT 检查点的 valid（基线，也用于核对检查点加载）----------------
    res0, bst0, sec0 = evaluate_valid()
    if is_main:
        emit({"event": "epoch", "epoch": 0, "step": 0, "cum_train_sec": 0.0, "valid": res0["overall"],
              "valid_line": format_line(res0, ev.ks), "beam": bst0, "eval_sec": round(sec0, 1)})
    best, best_step, bad = (res0["overall"][sel_metric] if is_main else -1.0), 0, 0
    best_path = args.sft_ckpt or None
    ckpt = os.path.join(args.out, "best.pt")
    if not best_path:
        save(ckpt)
        best_path = ckpt
    # LoRA 时第 0 步的策略与 SFT 等价（lora_B 初始为零），但参数张量的结构不同：
    # sft_ckpt 是合并后的普通结构，不能直接塞进挂了适配器的模型。这里存一份带适配器的
    # 起点快照，best_step 仍为 0 时回退到它，语义与全参数路径的 "回退到 SFT" 完全一致。
    init_path = None
    if model.peft is not None:
        init_path = os.path.join(args.out, "init.pt")
        save(init_path)

    # ---------------- 训练 ----------------
    rng = np.random.default_rng(args.seed)
    step, train_sec, roll_sec, upd_sec = 0, 0.0, 0.0, 0.0
    agg = {"kl": [], "loss": [], "cap": []}
    stop = False
    n_eval = 0
    for ep in range(1, args.epochs + 1):
        ri = rng.choice(len(rec_pool), size=n_rec, replace=False)
        ai = rng.choice(len(align_pool), size=n_al, replace=n_al > len(align_pool)) if n_al else np.zeros(0, int)
        order = [("rec", int(i)) for i in ri] + [("align", int(i)) for i in ai]
        rng.shuffle(order)
        for s0 in range(0, len(order), args.prompts_per_step):
            t_step = time.time()
            # 全局 batch 按卡切分：每张卡只处理自己那段，梯度 all_reduce 后等价于单卡整批
            batch = order[s0 + rank * per_rank: s0 + (rank + 1) * per_rank]
            prompts = [rec_pool[i][0] if k == "rec" else align_pool[i][0] for k, i in batch]
            targets = [rec_pool[i][1] if k == "rec" else align_pool[i][1] for k, i in batch]

            # ---- rollout：约束束搜索得到每个 prompt 的 G 个不同候选 ----
            t0 = time.time()
            groups = []
            for r0 in range(0, len(prompts), args.rollout_batch):
                pid, pmk = D.left_pad(prompts[r0:r0 + args.rollout_batch], pad_id)
                top, _ = beam_search(model, trie, pid, pmk, beam=args.group, kmax=args.group, sid_lo=sid_lo,
                                     sid_hi=sid_hi, device=device, eos_id=eos_id, prompt_chunk=args.rollout_batch)
                groups.extend(top.tolist())
            if device.type == "cuda":
                torch.cuda.synchronize()
            roll_sec += time.time() - t0

            # ---- 奖励与优势 ----
            work = []                       # (prompt, 候选列表, 优势列表)
            st = {"reward": 0.0, "hit": 0.0, "useful": 0.0, "rank_sum": 0.0, "n": 0, "n_hit": 0}
            for p, cands, t in zip(prompts, groups, targets):
                r, v = group_rewards(cands, t, args.group, args.reward)
                a = group_advantages(r, v)
                hit = float((np.asarray(cands) == t).any())
                st["reward"] += float((r * v).sum() / max(v.sum(), 1))
                st["hit"] += hit
                st["n"] += 1
                if hit:
                    st["n_hit"] += 1
                    st["rank_sum"] += int(np.argmax(np.asarray(cands) == t))
                useful = float(np.abs(a).sum() > 0)
                st["useful"] += useful
                if useful or not args.skip_zero_adv:
                    keep = [j for j in range(len(cands)) if v[j] > 0]
                    work.append((p, [cands[j] for j in keep], [float(a[j]) for j in keep]))

            # ---- 更新：按 micro_prompts 分块反向，损失按整批候选数归一化 ----
            t1 = time.time()
            model.train()
            denom = float(args.prompts_per_step * args.group)      # 全局候选数（不是本卡的）
            step_loss, step_kl, step_cap = 0.0, [], []
            for m0 in range(0, len(work), args.micro_prompts):
                chunk = work[m0:m0 + args.micro_prompts]
                ps, cs, advs = [], [], []
                for p, cands, a in chunk:
                    for c, aa in zip(cands, a):
                        ps.append(p)
                        cs.append(comp_ids[c])
                        advs.append(aa)
                ids, att, cid, cmk, P = build_pc(ps, cs, pad_id)
                ids_t = torch.from_numpy(ids).to(device)
                att_t = torch.from_numpy(att).to(device)
                cid_t = torch.from_numpy(cid).to(device)
                cmk_t = torch.from_numpy(cmk).to(device)
                adv_t = torch.tensor(advs, dtype=torch.float32, device=device)
                with torch.autocast(**amp):
                    if ref is not None:
                        with torch.no_grad():
                            ref_lp = completion_logps(ref, ids_t, att_t, cid_t, P)
                    lp = completion_logps(model, ids_t, att_t, cid_t, P)
                    if ref is None:
                        ref_lp = lp.detach()
                    loss, kl, capfrac = grpo_loss(lp, ref_lp, adv_t, cmk_t, args.beta, denom, args.kl_cap)
                loss.backward()
                step_loss += float(loss.item())
                step_kl.append(float(kl.item()))
                step_cap.append(float(capfrac.item()))
            # 集合通信必须无条件执行：本卡可能一个可训练样本都没有（4 个 prompt 全没命中时就跳过
            # 了 work），但其他 rank 在等它。所有参数都参与 all_reduce（没梯度的补 0），再用跨 rank
            # 汇总出的「全批是否有样本」决定要不要更新，这样每个 rank 的决定也一致。
            params_t = [p_ for p_ in model.parameters() if p_.requires_grad]
            all_reduce_grads(params_t)
            flag = torch.tensor([float(len(work))], dtype=torch.float64, device=device)
            if is_dist:
                dist.all_reduce(flag)
            if float(flag.item()) > 0:
                torch.nn.utils.clip_grad_norm_(params_t, args.max_grad_norm)
                opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if ref is not None and args.ref_sync_steps and step % args.ref_sync_steps == 0:
                sync_ref(ref, model, args.ref_mixup)
            if device.type == "cuda":
                torch.cuda.synchronize()
            upd_sec += time.time() - t1
            train_sec += time.time() - t_step
            # loss/kl 也要跨 rank 汇总才能报出全局值（loss 已按全局候选数归一化，求和即全局）
            lk = torch.tensor([step_loss, float(np.sum(step_kl)), float(len(step_kl)),
                               float(np.sum(step_cap)), float(len(step_cap))],
                              dtype=torch.float64, device=device)
            if is_dist:
                dist.all_reduce(lk)
            agg["loss"].append(float(lk[0].item()))
            if float(lk[2].item()) > 0:
                agg["kl"].append(float(lk[1].item()) / float(lk[2].item()))
            if float(lk[4].item()) > 0:
                agg["cap"].append(float(lk[3].item()) / float(lk[4].item()))

            # 本步统计量跨 rank 求和（只为了把数字打对；训练本身不依赖它）
            stats = torch.tensor([st["reward"], st["hit"], st["useful"], st["rank_sum"], st["n"], st["n_hit"]],
                                 dtype=torch.float64, device=device)
            if is_dist:
                dist.all_reduce(stats)
            stats = stats.tolist()
            n_tot, n_hit_tot = max(stats[4], 1.0), stats[5]
            if step % args.log_every == 0 or step == total_steps:
                emit({"event": "rl_step", "epoch": ep, "step": step, "lr": round(sched.get_last_lr()[0], 10),
                      "reward": round(stats[0] / n_tot, 4),
                      "hit_at_G": round(n_hit_tot / n_tot, 4),
                      "hit_rank_mean": round(stats[3] / n_hit_tot, 2) if n_hit_tot else None,
                      "useful_groups": round(stats[2] / n_tot, 4),
                      "kl": round(float(np.mean(agg["kl"])), 6), "loss": round(float(np.mean(agg["loss"])), 6),
                      "kl_cap_frac": round(float(np.mean(agg["cap"])) if agg["cap"] else 0.0, 5),
                      "rollout_sec": round(roll_sec, 1), "update_sec": round(upd_sec, 1),
                      "cum_train_sec": round(train_sec, 1),
                      "prompts_per_sec": round(step * args.prompts_per_step / max(train_sec, 1e-9), 2)})
                agg = {k: [] for k in agg}

            epoch_end = s0 + args.prompts_per_step >= len(order)
            due = ((args.eval_every and step % args.eval_every == 0) or step == total_steps
                   or (args.eval_every == 0 and epoch_end))
            if args.time_budget_sec and train_sec >= args.time_budget_sec:
                due, stop = True, True
            if args.max_steps and step >= args.max_steps:
                due, stop = True, True
            if due:
                n_eval += 1
                res, bst, sec = evaluate_valid()
                flag = torch.zeros(2, dtype=torch.float64, device=device)
                if is_main:
                    score = res["overall"][sel_metric]
                    rec = {"event": "epoch", "epoch": n_eval, "step": step, "rl_epoch": ep,
                           "cum_train_sec": round(train_sec, 1), "valid": res["overall"],
                           "valid_line": format_line(res, ev.ks), "beam": bst, "eval_sec": round(sec, 1)}
                    if score > best:
                        best, best_step, bad = score, step, 0
                        save(ckpt)
                        best_path = ckpt
                    else:
                        bad += 1
                    rec["best_step"] = best_step
                    emit(rec)
                    if bad >= args.patience:
                        stop = True
                    flag[0] = 1.0 if stop else 0.0
                    flag[1] = float(best_step)
                if is_dist:                     # 早停与最佳步必须各 rank 一致，否则集合通信会错配
                    dist.broadcast(flag, 0)
                    best_step = int(flag[1].item())
                    if int(flag[0].item()):
                        stop = True
            if stop or step >= total_steps:
                break
        if stop or step >= total_steps:
            break

    # ---------------- 最终评测（最佳检查点，可能就是 SFT 本身）----------------
    if args.save_last:
        save(os.path.join(args.out, "last.pt"))
    if is_dist:
        dist.barrier()                     # 等 rank 0 把 ckpt 写盘完成后，各 rank 再一起读
    final_ckpt = ckpt if best_step > 0 else (init_path or args.sft_ckpt)
    model.load_state_dict(torch.load(final_ckpt, map_location=device, weights_only=True))
    results = {}
    for name, samples in (("valid", ds.valid), ("test", ds.test)):
        t4 = time.time()
        top, bst = predict_all(samples.histories, beam_eval)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t4
        if not is_main:
            continue
        res = ev.evaluate(samples, top)
        res.update(infer_sec=sec, infer_ms_per_sample=1000 * sec / max(len(samples), 1), beam=bst)
        results[name] = res
        if name == "test":
            np.save(os.path.join(args.out, "test_topk.npy"), top)
        emit({"event": f"final_{name}", "line": format_line(res, ev.ks), "beam": bst, "best_step": best_step})

    sync = torch.cuda.synchronize if device.type == "cuda" else None
    if is_main:                            # 吞吐探测只做一次（也是整卡推理，多卡重复测没有意义）
        infer = measure_inference(lambda hs: predict(hs, beam_eval)[0], ds.test.histories[:args.probe_n],
                                  sync=sync, batch_sizes=(1, args.eval_batch), n_iter=args.latency_iters,
                                  batch_size=args.eval_batch)
    else:
        infer = {}
    if is_dist:
        dist.barrier()                     # 其余卡在这里等 rank 0 测完，不抢 GPU、也不进集合通信
    sft_cost = {}
    if args.sft_ckpt:
        sp = os.path.join(os.path.dirname(args.sft_ckpt), "results.json")
        if os.path.exists(sp):
            sft_cost = json.load(open(sp)).get("cost", {})
    wall_sec = time.time() - wall_t0
    n_cards = total_gpus
    cost = {
        "n_cards": n_cards, "params": n_params, "param_bytes": n_params * 4,
        "trainable_params": n_trainable, "freeze": freeze_info,
        "train_sec": round(train_sec, 1), "rollout_sec": round(roll_sec, 1), "update_sec": round(upd_sec, 1),
        "wall_sec": round(wall_sec, 1), "train_card_hours": card_hours(train_sec, n_cards),
        "wall_card_hours": card_hours(wall_sec, n_cards),
        "sft_train_sec": sft_cost.get("train_sec"), "sft_train_card_hours": sft_cost.get("train_card_hours"),
        "total_train_card_hours": (round(sft_cost["train_card_hours"] + card_hours(train_sec, n_cards), 5)
                                   if "train_card_hours" in sft_cost else None),
        "best_epoch": best_step, "best_step": best_step, "steps_run": step, **infer,
    }
    if device.type == "cuda":
        cost["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    summary = {"model": "MiniOneRec-RL", "args": vars(args), "env": env, "data": ds.stats(),
               "pop_groups": ev.pop_info, "sft_valid": res0["overall"] if res0 else None,
               "cost": cost, "results": results}
    if is_main:                            # results.json 只由 rank 0 写，避免多进程同时覆盖同一文件
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    emit({"event": "done", "best_step": best_step, "cost": cost})
    if is_dist:
        dist.destroy_process_group()
    return summary


if __name__ == "__main__":
    main()
