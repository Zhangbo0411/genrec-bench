"""TIGER 训练与评测入口：语义 ID 序列生成 + 前缀树约束束搜索。

本地 CPU 冒烟：
  python -m tiger.train --data_dir ../data --split official --max_len 10 --semid_dir ../artifacts/semid_official \
      --out /tmp/tiger_smoke --max_users 800 --epochs 2 --device cpu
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
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recbench.cost import card_hours, measure_inference  # noqa: E402
from recbench.data import load_dataset, save_item_map  # noqa: E402
from recbench.evaluator import Evaluator, format_line  # noqa: E402
from tiger.data import TrainExamples, encode_history, item_token_lists, load_sid, pad_src  # noqa: E402
from tiger.model import TIGER  # noqa: E402
from tiger.trie import SidTrie, beam_search  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True, help="含 official/ 或 5core/ 的数据根目录")
    p.add_argument("--semid_dir", required=True, help="码本产物目录（sid_ids.npy / sid_vocab.json）")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="last_out", choices=["last_out", "timestamp", "official"])
    p.add_argument("--max_len", type=int, default=20, help="历史截断的商品数")
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=10, help="valid NDCG@10 连续多少轮不升就停")
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--eval_batch", type=int, default=128, help="束搜索每批样本数（乘束宽是解码器批量）")
    p.add_argument("--beam", type=int, default=0, help="束宽，0 表示与最大 K 对齐")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--max_users", type=int, default=None, help="仅用于冒烟测试")
    p.add_argument("--ks", default="5,10,20")
    p.add_argument("--latency_iters", type=int, default=50, help="batch=1 延迟测量次数（束搜索较慢，默认少一些）")
    p.add_argument("--time_budget_sec", type=float, default=0.0, help=">0 时训练最多跑这么久（冒烟用）")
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


@torch.no_grad()
def predict_topk(model, histories, trie, item_tokens, max_len, bos, kmax, device, batch):
    """返回 (topk (N, kmax) 商品编号, 束搜索统计)。"""
    model.eval()
    out = np.zeros((len(histories), kmax), dtype=np.int64)
    fill_sum, short, n = 0.0, 0, 0
    for i in range(0, len(histories), batch):
        rows = [encode_history(h, item_tokens, max_len, bos) for h in histories[i:i + batch]]
        L = max(len(r) for r in rows)
        if L > model.max_src_len:
            raise RuntimeError(f"编码器输入长度 {L} 超过 max_src_len {model.max_src_len}")
        src, mask = pad_src(rows)
        src = torch.from_numpy(src).to(device)
        mask = torch.from_numpy(mask).to(device)
        top, st = beam_search(model, src, mask, trie, beam=kmax, kmax=kmax)
        out[i:i + batch] = top
        fill_sum += st["fill_mean"] * len(rows)
        short += st["short"]
        n += len(rows)
    return out, {"beam_fill_mean": round(fill_sum / max(n, 1), 3), "beam_short": short, "n": n}


def make_batches(idx, lens, batch_size, bucket=8):
    """长度分桶：把 batch_size*bucket 条样本按输入长度排序后再切批，减少 padding 浪费。"""
    for s in range(0, len(idx), batch_size * bucket):
        chunk = idx[s:s + batch_size * bucket]
        chunk = chunk[np.argsort(lens[chunk], kind="stable")]
        for b in range(0, len(chunk), batch_size):
            yield chunk[b:b + batch_size]


def main(argv=None):
    wall_t0 = time.time()
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    device = pick_device(args.device)
    log = open(os.path.join(args.out, "log.jsonl"), "a")

    def emit(rec):
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()

    env = {"torch": torch.__version__, "device": str(device)}
    if device.type == "cuda":
        env["device_name"] = torch.cuda.get_device_name(0)
        env["device_count"] = torch.cuda.device_count()
    emit({"event": "start", "args": vars(args), "env": env})

    # ---------------- 数据 ----------------
    t0 = time.time()
    ds = load_dataset(args.data_dir, args.split, args.max_users)
    save_item_map(ds, os.path.join(args.out, "item2id.json"))
    ks = tuple(int(k) for k in args.ks.split(","))
    ev = Evaluator(ds, ks=ks)
    sel_metric = "ndcg@10" if 10 in ks else f"ndcg@{max(ks)}"
    emit({"event": "data", "stats": ds.stats(), "pop_groups": ev.pop_info, "sec": round(time.time() - t0, 1)})

    # ---------------- 码本 ----------------
    sid, specials, n_tokens = load_sid(args.semid_dir)
    bos, eos = specials["bos"], specials["eos"]
    n_cb_items = sid.shape[0] - 1
    if n_cb_items != ds.n_items:
        raise RuntimeError(f"码本商品数 {n_cb_items} 与数据集 {ds.n_items} 不一致：商品编号必须逐项对齐")
    item_tokens = item_token_lists(sid)
    max_sid_len = sid.shape[1]
    max_src_len = 1 + args.max_len * max_sid_len
    trie = SidTrie(sid, bos, eos, device=device)
    emit({"event": "semid", "n_tokens": n_tokens, "max_sid_len": max_sid_len,
          "max_src_len": max_src_len, "trie": trie.stats()})

    # ---------------- 样本 ----------------
    ex = TrainExamples(ds.train_seqs, item_tokens, args.max_len, bos)
    lens = ex.lengths()
    emit({"event": "train_data", "n_examples": len(ex), "src_len_mean": round(float(lens.mean()), 1),
          "src_len_max": int(lens.max())})
    if len(ex) == 0:
        raise RuntimeError("训练样本为空：--max_users 太小或训练序列过短")

    model = TIGER(n_tokens, args.d_model, args.n_heads, args.n_layers, args.dropout,
                  max_src_len=max_src_len, max_tgt_len=max_sid_len + 1).to(device)
    n_params = model.n_params()
    beam = args.beam or ev.ks[-1]
    emit({"event": "model", "params": n_params, "param_bytes": n_params * 4, "beam": beam})
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    # ---------------- 训练 ----------------
    best, best_ep, bad, best_cum_sec = -1.0, -1, 0, 0.0
    ckpt = os.path.join(args.out, "best.pt")
    train_sec = 0.0
    ep = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t1 = time.time()
        idx = np.random.permutation(len(ex))
        tot, cnt = 0.0, 0
        for batch in make_batches(idx, lens, args.batch_size):
            src_np, mask_np, din_np, dout_np = ex.batch(batch, eos)
            src = torch.from_numpy(src_np).to(device, non_blocking=True)
            mask = torch.from_numpy(mask_np).to(device, non_blocking=True)
            din = torch.from_numpy(din_np).to(device, non_blocking=True)
            dout = torch.from_numpy(dout_np).to(device, non_blocking=True)
            n_tok = int((dout_np != 0).sum())               # 有效 token 数在 CPU 上算
            logits = model(src, din, mask)
            loss = F.cross_entropy(logits.reshape(-1, n_tokens), dout.reshape(-1), ignore_index=0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * n_tok
            cnt += n_tok
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_sec = time.time() - t1
        train_sec += ep_sec
        if not np.isfinite(tot):
            raise RuntimeError(f"epoch {ep} 损失非有限值：{tot}")
        rec = {"event": "epoch", "epoch": ep, "loss": tot / max(cnt, 1), "lr": sched.get_last_lr()[0],
               "sec": round(ep_sec, 1), "cum_train_sec": round(train_sec, 1)}

        if ep % args.eval_every == 0:
            topk, bst = predict_topk(model, ds.valid.histories, trie, item_tokens, args.max_len, bos,
                                     beam, device, args.eval_batch)
            res = ev.evaluate(ds.valid, topk)
            score = res["overall"][sel_metric]
            rec.update(valid=res["overall"], beam=bst, valid_line=format_line(res, ev.ks))
            if score > best:
                best, best_ep, bad = score, ep, 0
                best_cum_sec = train_sec
                torch.save(model.state_dict(), ckpt)
            else:
                bad += 1
        emit(rec)
        if bad >= args.patience:
            break
        if args.time_budget_sec and time.time() - wall_t0 > args.time_budget_sec:
            emit({"event": "time_budget_stop", "epoch": ep})
            break

    # ---------------- 最终评测 ----------------
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    results = {}
    for name, samples in (("valid", ds.valid), ("test", ds.test)):
        t2 = time.time()
        topk, bst = predict_topk(model, samples.histories, trie, item_tokens, args.max_len, bos,
                                 beam, device, args.eval_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t2
        res = ev.evaluate(samples, topk)
        res["infer_sec"] = sec
        res["infer_ms_per_sample"] = 1000 * sec / max(len(samples), 1)
        res["beam"] = bst
        results[name] = res
        if name == "test":
            np.save(os.path.join(args.out, "test_topk.npy"), topk)
        emit({"event": f"final_{name}", "line": format_line(res, ev.ks), "beam": bst})

    # ---------------- 成本 ----------------
    sync = torch.cuda.synchronize if device.type == "cuda" else None
    infer = measure_inference(
        lambda hs: predict_topk(model, hs, trie, item_tokens, args.max_len, bos, beam, device, len(hs))[0],
        ds.test.histories, sync=sync, n_iter=args.latency_iters)
    n_cards = 1
    wall_sec = time.time() - wall_t0
    cost = {
        "n_cards": n_cards,
        "params": n_params,
        "param_bytes": n_params * 4,
        "codebook_bytes": int(sid.nbytes),
        "trie_bytes": trie.stats()["table_bytes"],
        "train_sec": round(train_sec, 1),
        "wall_sec": round(wall_sec, 1),
        "train_card_hours": card_hours(train_sec, n_cards),
        "wall_card_hours": card_hours(wall_sec, n_cards),
        "best_epoch": best_ep,
        "epochs_run": ep,
        "best_epoch_cum_train_sec": round(best_cum_sec, 1),
        **infer,
    }
    if device.type == "cuda":
        cost["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    summary = {"model": "TIGER", "args": vars(args), "env": env, "data": ds.stats(),
               "pop_groups": ev.pop_info, "semid": {"dir": args.semid_dir, "n_tokens": n_tokens,
                                                    "max_sid_len": max_sid_len, "trie": trie.stats()},
               "cost": cost, "results": results}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    emit({"event": "done", "best_epoch": best_ep, "cost": cost})
    return summary


if __name__ == "__main__":
    main()
