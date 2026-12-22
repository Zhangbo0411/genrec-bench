"""MiniOneRec 训练与评测入口：Qwen2.5-0.5B 全参数 SFT + 前缀树约束束搜索。

本地 CPU 冒烟（0.5B 在 CPU 上很慢，只用于跑通流程）：
  python -m minionerec.train --data_dir ../data --split official --max_len 10 --semid_dir ../artifacts/semid_official \
      --model_dir $QWEN_DIR --out /tmp/mor_smoke --max_users 60 \
      --epochs 1 --batch_size 2 --device cpu --latency_iters 1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minionerec import data as D  # noqa: E402
from minionerec.model import MiniOneRec, beam_search  # noqa: E402
from recbench.cost import card_hours, measure_inference  # noqa: E402
from recbench.data import load_dataset, save_item_map  # noqa: E402
from recbench.evaluator import Evaluator, format_line  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--semid_dir", required=True)
    p.add_argument("--model_dir", required=True, help="Qwen2.5-0.5B 目录")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="last_out", choices=["last_out", "timestamp", "official"])
    p.add_argument("--max_len", type=int, default=20, help="历史截断的商品数")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1, help="梯度累积；等效批 = batch_size × grad_accum × 卡数")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=2, help="valid NDCG@10 连续多少次评测不升就停")
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--eval_batch", type=int, default=64, help="束搜索每批样本数；解码器实际批量 = 该值 × 束宽")
    p.add_argument("--beam", type=int, default=0, help="束宽，0 表示与最大 K 对齐")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--max_users", type=int, default=None, help="仅用于冒烟")
    p.add_argument("--max_steps", type=int, default=0, help="每轮最多多少步（冒烟用）")
    p.add_argument("--ks", default="5,10,20")
    p.add_argument("--latency_iters", type=int, default=20)
    p.add_argument("--probe_n", type=int, default=512, help="成本测量用的样本数（本地冒烟可调小）")
    p.add_argument("--grad_ckpt", type=int, default=0,
                   help="梯度检查点：省显存但每步多一次前向；实测 batch 32 关闭时 35 GB、快 1.2 倍")
    p.add_argument("--init", default="pretrained", choices=["pretrained", "random"],
                   help="random 用于消融：同尺寸随机初始化（衡量语言知识的贡献）")
    p.add_argument("--amp", default="bf16", choices=["none", "bf16"], help="加速卡上建议 bf16")
    p.add_argument("--align_tasks", default="item2sid,sid2item",
                   help="语言—SID 对齐任务，逗号分隔；空字符串表示只做推荐任务（W/O ALIGN 消融）。"
                        "官方口径为 title2sid,sid2title,seq2title")
    p.add_argument("--align_ratio", type=float, default=0.2,
                   help="每个推荐样本配多少条对齐样本；0 表示关闭对齐；"
                        "负数表示整池全用、不抽样（官方 ConcatDataset 口径）")
    p.add_argument("--align_max_chars", type=int, default=300, help="对齐任务里商品文本的截断长度")
    p.add_argument("--freeze_mode", default="none", choices=["none", "sid", "sid+last"],
                   help="部分冻结（容量消融）：none 全参数（官方口径）；sid 只训 SID 嵌入；"
                        "sid+last 再解冻最后 --freeze_last 层")
    p.add_argument("--freeze_last", type=int, default=4, help="sid+last 模式解冻的末尾层数")
    p.add_argument("--lora_rank", type=int, default=0,
                   help="LoRA 秩；0 = 关闭（全参数 SFT，官方口径）。>0 时用 peft 挂 LoRA，冻结基座")
    p.add_argument("--lora_alpha", type=float, default=16.0, help="LoRA 缩放系数 alpha，实际增量为 alpha/r")
    p.add_argument("--lora_dropout", type=float, default=0.0, help="LoRA 分支上的 dropout")
    p.add_argument("--lora_targets", default="q_proj,v_proj",
                   help="挂 LoRA 的投影名，逗号分隔（与 peft 的 target_modules 同义）")
    p.add_argument("--lora_train_sid", type=int, default=1, choices=[0, 1],
                   help="LoRA 时是否同时训练新增 SID token 的嵌入行（默认 1）。"
                        "新增 token 的嵌入是随机初始化的，冻住就永远没有表示——实测 R@10 掉到随机水平")
    p.add_argument("--init_ckpt", default="",
                   help="从已有检查点继续训练（验证学习率退火、热重启等）；空 = 按 --init 从头开始")
    return p.parse_args(argv)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("要求使用加速卡但 torch.cuda 不可用：加速器可能退回了 CPU，停止运行")
    return torch.device(name)


def make_parser_batches(hist_lists, per_item, tok, max_len, pad_id):
    """把历史列表转换成 (prompt_ids, prompt_mask, 目标 token 列表)。"""
    rows = []
    for h in hist_lists:
        rows.append(D.prompt_ids(tok, per_item_hist(h, per_item, max_len)))
    ids, mask = D.left_pad(rows, pad_id)
    return ids, mask


def param_groups(model, weight_decay):
    """参数分组：嵌入表不施加权重衰减。

    解耦权重衰减按 p -= lr·wd·p 直接改参数，与梯度无关。部分冻结时原词表行的梯度已被钩子清零，
    但只要 wd > 0 它们仍会漂移（实测 lr 1e-3、wd 0.01 时每步约 2e-6），冻结就形同虚设。
    嵌入和 norm 本来也不该做衰减，这里一并排除。
    """
    emb = {id(model.lm.get_input_embeddings().weight), id(model.lm.get_output_embeddings().weight)}
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (no_decay if (id(p) in emb or p.ndim < 2) else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def load_init_ckpt(model, path):
    """从已有检查点继续训练（学习率退火、热重启、续训都靠它）。

    必须在 model.resize() 之后调用：检查点里存的是扩充后的词表嵌入，形状要一致。
    严格比对键名，缺项或多出项都直接退出——静默 strict=False 会让部分参数悄悄留在随机
    初始值上，训出来的曲线看着正常，但比较的已经不是同一个起点了。
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"检查点与模型结构不匹配：缺少 {len(missing)} 项、多出 {len(unexpected)} 项"
                         f"（例：{(missing + unexpected)[:1]}）")
    return len(state)


def per_item_hist(hist, per_item, max_len):
    hs = hist[-max_len:] if max_len else hist
    return [per_item[i] for i in hs]


def main(argv=None):
    wall_t0 = time.time()
    args = parse_args(argv)
    from transformers import AutoTokenizer
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    device = pick_device(args.device)
    logf = open(os.path.join(args.out, "log.jsonl"), "a")

    def emit(rec):
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logf.flush()

    env = {"torch": torch.__version__, "device": str(device)}
    try:
        import transformers
        env["transformers"] = transformers.__version__
    except Exception:
        pass
    if device.type == "cuda":
        env["device_name"] = torch.cuda.get_device_name(0)
        env["device_count"] = torch.cuda.device_count()
    emit({"event": "start", "args": vars(args), "env": env})

    # ---------------- 数据与码本 ----------------
    t0 = time.time()
    ds = load_dataset(args.data_dir, args.split, args.max_users)
    save_item_map(ds, os.path.join(args.out, "item2id.json"))
    ks = tuple(int(k) for k in args.ks.split(","))
    ev = Evaluator(ds, ks=ks)
    sel_metric = "ndcg@10" if 10 in ks else f"ndcg@{max(ks)}"
    sid, sid_tokens, per_item = D.load_sid(args.semid_dir)
    if sid.shape[0] - 1 != ds.n_items:
        raise RuntimeError(f"码本商品数 {sid.shape[0] - 1} 与数据集 {ds.n_items} 不一致")
    emit({"event": "data", "stats": ds.stats(), "pop_groups": ev.pop_info,
          "sid_tokens": len(sid_tokens), "max_sid_len": sid.shape[1], "sec": round(time.time() - t0, 1)})

    # ---------------- 词表与模型 ----------------
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    base_vocab = len(tok)
    sid_lo, sid_hi, n_added = D.add_sid_tokens(tok, sid_tokens)
    pad_id = tok.pad_token_id
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    model = MiniOneRec(args.model_dir, dtype=torch.float32, grad_ckpt=bool(args.grad_ckpt), init=args.init)
    model.resize(len(tok))
    if args.init_ckpt:
        load_init_ckpt(model, args.init_ckpt)
    model.to(device)
    n_base_params = model.n_params()
    if args.lora_rank > 0:
        if args.freeze_mode != "none":
            raise SystemExit("--lora_rank 与 --freeze_mode 不能同时使用：两者都是控制容量的手段，"
                             "叠在一起可训练集合会互相覆盖")
        freeze_info = model.attach_lora(args.lora_rank, args.lora_alpha, args.lora_dropout,
                                        [t for t in args.lora_targets.split(",") if t],
                                        sid_lo=sid_lo, train_sid=bool(args.lora_train_sid))
        freeze_info["base_params"] = n_base_params
        n_params = model.n_params()                        # 基座 + 适配器
        n_train_params = freeze_info["trainable_params"]   # lora_A/B + 新增 SID 嵌入行
    else:
        n_params = n_base_params
        n_train_params, freeze_info = model.freeze(args.freeze_mode, args.freeze_last, sid_lo)
    lm_params = sum(p.numel() for p in model.lm.parameters())
    emit({"event": "model", "params": n_params, "param_bytes": n_params * 4,
          "trainable_params": n_train_params, "trainable_frac": round(n_train_params / n_params, 6),
          "freeze": freeze_info,
          "vocab_base": base_vocab, "vocab": len(tok), "sid_added": n_added,
          "sid_token_range": [sid_lo, sid_hi], "pad_id": pad_id, "eos_id": eos_id,
          "init": args.init, "init_ckpt": args.init_ckpt, "grad_ckpt": bool(args.grad_ckpt)})

    # 前缀树：TIGER 的实现直接复用（同一份码本、同一套表）
    from tiger.trie import SidTrie
    trie = SidTrie(sid, bos=-1, eos=-1, device=device)     # bos/eos 在 MiniOneRec 里由对话模板承担，不参与
    emit({"event": "trie", **trie.stats()})

    # ---------------- 训练样本 ----------------
    hist, tgt = D.build_examples(ds.train_seqs, per_item, args.max_len)
    emit({"event": "train_data", "n_examples": len(hist),
          "hist_mean": round(float(np.mean([len(h) for h in hist])), 2)})
    if not hist:
        raise RuntimeError("训练样本为空")

    # prompt 与目标 token 只依赖历史，先全部算好（分词在 CPU 上做，不占卡）
    t1 = time.time()
    prompts = [D.prompt_ids(tok, per_item_hist(h, per_item, args.max_len)) for h in hist]
    targets = [D.target_ids(tok, per_item[t])[0] for t in tgt]
    plen = np.array([len(x) for x in prompts])
    tlen = np.array([len(x) for x in targets])

    # ---------------- 语言—SID 对齐任务（①②，可选）----------------
    # 这三个任务一起训练才是完整的 MiniOneRec；--align_tasks "" 即 W/O ALIGN 消融。
    align_tasks = [t for t in args.align_tasks.split(",") if t]
    a_prompt, a_target, a_plen, a_tlen, a_task = [], [], [], [], []
    if align_tasks and args.align_ratio != 0:
        ta = time.time()
        seq_rows = list(zip(hist, tgt)) if any(t in D.SEQ_TASKS for t in align_tasks) else None
        pairs = D.build_align_examples(args.data_dir, per_item, align_tasks, args.align_max_chars,
                                       seq_rows=seq_rows)
        for task, rows in pairs.items():
            for user_text, tgt_tok in rows:
                a_prompt.append(D.align_prompt_ids(tok, task, user_text))
                a_target.append(D.target_ids(tok, tgt_tok)[0] if task in D.SID_TARGET_TASKS
                                else D.text_target_ids(tok, tgt_tok))
                a_task.append(task)
        a_plen = np.array([len(x) for x in a_prompt])
        a_tlen = np.array([len(x) for x in a_target])
        emit({"event": "align_data", "tasks": {t: a_task.count(t) for t in align_tasks},
              "n": len(a_prompt), "ratio": args.align_ratio,
              "prompt_mean": round(float(a_plen.mean()), 1) if len(a_plen) else 0,
              "target_mean": round(float(a_tlen.mean()), 2) if len(a_tlen) else 0,
              "sec": round(time.time() - ta, 1)})
    n_align = len(a_prompt)

    # 输入 = prompt + 目标（右移一位）；label = -100 填充 + 目标。推荐与对齐样本共用同一宽度
    lens = plen + tlen
    width = int(max(lens.max() if len(lens) else 0,
                    (a_plen + a_tlen).max() if n_align else 0))
    seqs = np.zeros((len(prompts), width), dtype=np.int64)
    labels = np.full((len(prompts), width), -100, dtype=np.int64)
    for i in range(len(prompts)):
        seqs[i, :plen[i] + tlen[i]] = prompts[i] + targets[i]
        labels[i, plen[i]:plen[i] + tlen[i]] = targets[i]
    seqs_a = np.zeros((n_align, width), dtype=np.int64)
    labels_a = np.full((n_align, width), -100, dtype=np.int64)
    for i in range(n_align):
        seqs_a[i, :a_plen[i] + a_tlen[i]] = a_prompt[i] + a_target[i]
        labels_a[i, a_plen[i]:a_plen[i] + a_tlen[i]] = a_target[i]
    lens = np.concatenate([plen + tlen, a_plen + a_tlen]) if n_align else plen + tlen
    emit({"event": "tokenized", "seq_mean": round(float(lens.mean()), 1), "seq_max": width,
          "target_mean": round(float(tlen.mean()), 2), "sec": round(time.time() - t1, 1),
          "pad_ratio": round(float(1 - lens.sum() / (len(seqs) + n_align) / width), 4)})

    # 每轮参与训练的对齐样本数：
    #   ratio > 0  按比例从对齐池里抽（池子不够时有放回）；
    #   ratio < 0  整池全用，不抽样——官方 sft.py 用 ConcatDataset 把三个任务直接拼起来，
    #              每轮每条对齐样本各出现一次，等价于此。
    # 比例口径下至少 1 条：小数据集上 ratio×样本数 可能被截成 0，等于静默关掉了对齐。
    if not (n_align and args.align_ratio != 0):
        n_align_ep = 0
    elif args.align_ratio < 0:
        n_align_ep = n_align
    else:
        n_align_ep = max(1, int(args.align_ratio * len(seqs)))

    opt = torch.optim.AdamW(param_groups(model, args.weight_decay),
                            lr=args.lr, betas=(0.9, 0.95))
    total_steps = int(np.ceil((len(seqs) + n_align_ep) / (args.batch_size * args.grad_accum))) * args.epochs
    warmup = max(10, int(0.03 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.05, 0.5 * (1 + np.cos(np.pi * min(1.0, s / max(1, total_steps))))))

    def lr_now():
        return opt.param_groups[0]["lr"]

    def predict(hist_lists, beam):
        p_ids, p_mask = make_parser_batches(hist_lists, per_item, tok, args.max_len, pad_id)
        top, st = beam_search(model, trie, p_ids, p_mask, beam=beam, kmax=beam, sid_lo=sid_lo, sid_hi=sid_hi,
                              device=device, eos_id=eos_id, prompt_chunk=args.eval_batch)
        return top, st

    # ---------------- 训练 ----------------
    best, best_ep, bad, best_cum_sec = -1.0, -1, 0, 0.0
    ckpt = os.path.join(args.out, "best.pt")
    train_sec = 0.0
    beam = args.beam or ev.ks[-1]
    gstep = 0
    ep = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t2 = time.time()
        perm = np.random.permutation(len(seqs))
        n_rec = len(seqs)
        if n_align_ep:
            # 对齐样本按比例抽取（池子不够时按放回抽样），与推荐样本一起打散
            ai = (np.random.randint(0, n_align, size=n_align_ep) if n_align_ep > n_align
                  else np.random.choice(n_align, size=n_align_ep, replace=False))
            perm = np.concatenate([perm, n_rec + ai]).astype(np.int64)
            np.random.shuffle(perm)
        tot, cnt = 0.0, 0.0
        nb = 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            is_rec = idx < n_rec
            xb_np = np.zeros((len(idx), width), dtype=np.int64)
            yb_np = np.full((len(idx), width), -100, dtype=np.int64)
            xb_np[is_rec] = seqs[idx[is_rec]]
            yb_np[is_rec] = labels[idx[is_rec]]
            if not is_rec.all():
                ai2 = idx[~is_rec] - n_rec
                xb_np[~is_rec] = seqs_a[ai2]
                yb_np[~is_rec] = labels_a[ai2]
            xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
            yb = torch.from_numpy(yb_np).to(device, non_blocking=True)
            att = (xb != pad_id).to(torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(args.amp == "bf16" and device.type == "cuda")):
                logits = model(xb, att)
                loss, n_tok = model.masked_lm_loss(logits.float(), yb)
                loss = loss / args.grad_accum
            loss.backward()
            tot += float(loss.item()) * n_tok * args.grad_accum
            cnt += n_tok
            nb += 1
            if nb % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
            if args.max_steps and nb >= args.max_steps:
                break
        if nb % args.grad_accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            gstep += 1
        del xb, yb, logits, loss
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_sec = time.time() - t2
        train_sec += ep_sec
        rec = {"event": "epoch", "epoch": ep, "loss": tot / max(cnt, 1), "lr": round(lr_now(), 8),
               "steps": nb, "gsteps": gstep, "sec": round(ep_sec, 1),
               "n_align": int(n_align_ep), "align_tasks": ",".join(align_tasks),
               "tok_per_s": round(cnt / max(ep_sec, 1e-9)), "cum_train_sec": round(train_sec, 1)}
        if not np.isfinite(tot):
            raise RuntimeError(f"epoch {ep} 损失非有限值")

        if ep % args.eval_every == 0:
            t3 = time.time()
            topk, bst = predict(ds.valid.histories, beam)
            if device.type == "cuda":
                torch.cuda.synchronize()
            res = ev.evaluate(ds.valid, topk)
            score = res["overall"][sel_metric]
            rec.update(valid=res["overall"], beam=bst, eval_sec=round(time.time() - t3, 1),
                       valid_line=format_line(res, ev.ks))
            if score > best:
                best, best_ep, bad = score, ep, 0
                best_cum_sec = train_sec
                # 存盘前同步：设备上的 D2H 拷贝若是异步的，可能在后续训练改了参数之后才落地，
                # 结果检查点里混进后来轮次的权重（实测出现过最终评测对不上最佳轮）。
                if device.type == "cuda":
                    torch.cuda.synchronize()
                torch.save(model.state_dict(), ckpt)
                if device.type == "cuda":
                    torch.cuda.synchronize()
            else:
                bad += 1
        emit(rec)
        if bad >= args.patience:
            break

    # ---------------- 最终评测 ----------------
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    results = {}
    for name, samples in (("valid", ds.valid), ("test", ds.test)):
        t4 = time.time()
        topk, bst = predict(samples.histories, beam)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t4
        res = ev.evaluate(samples, topk)
        res.update(infer_sec=sec, infer_ms_per_sample=1000 * sec / max(len(samples), 1), beam=bst)
        results[name] = res
        if name == "test":
            np.save(os.path.join(args.out, "test_topk.npy"), topk)
        emit({"event": f"final_{name}", "line": format_line(res, ev.ks), "beam": bst})

    # ---------------- LoRA 合并 ----------------
    # best.pt 里存的是 peft 注入后的结构（base_layer + lora_A/B），只有同一个 LoRA 配置的模型能加载。
    # 这里另存一份把增量并入基座、键名恢复普通的检查点，RL 阶段和任何普通 MiniOneRec 直接用这份。
    if model.peft is not None:
        merged_path = model.merge_lora(os.path.join(args.out, "best_merged.pt"))
        emit({"event": "lora_merged", "path": merged_path,
              "bytes": os.path.getsize(merged_path), "params": model.n_params()})

    # ---------------- 成本 ----------------
    sync = torch.cuda.synchronize if device.type == "cuda" else None
    probe = ds.test.histories[:args.probe_n]
    infer = measure_inference(lambda hs: predict(hs, beam)[0], probe, sync=sync,
                              batch_sizes=(1, args.eval_batch), n_iter=args.latency_iters,
                              batch_size=args.eval_batch)
    n_cards = 1
    wall_sec = time.time() - wall_t0
    cost = {
        "n_cards": n_cards, "params": n_params, "param_bytes": n_params * 4,
        "lm_params": lm_params,
        "trainable_params": n_train_params, "freeze": freeze_info,
        "codebook_bytes": int(sid.nbytes), "trie_bytes": trie.stats()["table_bytes"],
        "train_sec": round(train_sec, 1), "wall_sec": round(wall_sec, 1),
        "train_card_hours": card_hours(train_sec, n_cards), "wall_card_hours": card_hours(wall_sec, n_cards),
        "best_epoch": best_ep, "epochs_run": ep, "best_epoch_cum_train_sec": round(best_cum_sec, 1),
        "train_target_tokens": int(lens.sum()), **infer,
    }
    if device.type == "cuda":
        cost["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    summary = {"model": "MiniOneRec", "args": vars(args), "env": env, "data": ds.stats(),
               "pop_groups": ev.pop_info,
               "semid": {"dir": args.semid_dir, "tokens": len(sid_tokens), "max_sid_len": int(sid.shape[1]),
                         "trie": trie.stats(), "vocab": len(tok), "sid_range": [sid_lo, sid_hi]},
               "align": {"tasks": align_tasks, "ratio": args.align_ratio, "pool": n_align,
                         "per_epoch": int(n_align_ep), "max_chars": args.align_max_chars},
               "cost": cost, "results": results}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    emit({"event": "done", "best_epoch": best_ep, "cost": cost})
    return summary


if __name__ == "__main__":
    main()
