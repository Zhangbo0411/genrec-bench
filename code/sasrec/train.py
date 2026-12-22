"""SASRec 训练与评测入口。

本地 CPU 冒烟：
  python -m sasrec.train --data_dir ../data --split official --max_len 10 --out /tmp/sasrec_smoke --max_users 3000 --epochs 2 --device cpu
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
from sasrec.model import NEG, SASRec, build_train_chunks, build_train_windows, pad_left  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True, help="含 official/ 或 5core/ 的数据根目录")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="last_out", choices=["last_out", "timestamp", "official"])
    p.add_argument("--max_len", type=int, default=20)
    p.add_argument("--train_context", choices=["chunks", "windows"], default="chunks",
                   help="chunks 复现原实验，windows 为每个目标单独构造最近 max_len 个商品")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--n_heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=10, help="valid NDCG@10 连续多少轮不升就停")
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--eval_batch", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--max_users", type=int, default=None, help="仅用于冒烟测试")
    p.add_argument("--mask_history", action="store_true", help="评测时屏蔽历史商品（附表口径）")
    p.add_argument("--ks", default="5,10,20", help="评测截断，逗号分隔；早停固定看 valid 上最大 K 之前的 NDCG@10（若无则用最大 K）")
    p.add_argument("--latency_iters", type=int, default=200, help="batch=1 延迟测量次数")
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
def predict_topk(model, histories, max_len, k, device, batch, mask_history=False):
    model.eval()
    k = min(k, model.n_items)
    seqs = pad_left(histories, max_len)
    out = np.zeros((len(seqs), k), dtype=np.int64)
    for i in range(0, len(seqs), batch):
        x = torch.from_numpy(seqs[i:i + batch]).to(device)
        s = model.scores(model.user_vec(x))
        if mask_history:
            for j, h in enumerate(histories[i:i + batch]):
                if h:
                    s[j, torch.tensor(h, device=device)] = NEG
        out[i:i + batch] = s.topk(k, dim=1).indices.cpu().numpy()
    return out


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

    t0 = time.time()
    ds = load_dataset(args.data_dir, args.split, args.max_users)
    save_item_map(ds, os.path.join(args.out, "item2id.json"))
    ks = tuple(int(k) for k in args.ks.split(","))
    ev = Evaluator(ds, ks=ks)
    sel_metric = "ndcg@10" if 10 in ks else f"ndcg@{max(ks)}"
    emit({"event": "data", "stats": ds.stats(), "pop_groups": ev.pop_info, "sec": round(time.time() - t0, 1)})

    windows = args.train_context == "windows"
    builder = build_train_windows if windows else build_train_chunks
    X, Y = builder(ds.train_seqs, args.max_len)
    n_targets = int(np.count_nonzero(Y))
    model = SASRec(ds.n_items, args.dim, args.n_layers, args.n_heads, args.dropout, args.max_len).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    emit({"event": "model", "params": n_params, "train_chunks": len(X), "train_targets": n_targets})
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    Xt = torch.from_numpy(X)
    Yt = torch.from_numpy(Y)
    best, best_ep, bad, best_cum_sec = -1.0, -1, 0, 0.0
    ckpt = os.path.join(args.out, "best.pt")
    train_sec = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t1 = time.time()
        perm = torch.randperm(len(Xt))
        tot, cnt = 0.0, 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            yb = Yt[idx]
            n_tok = int((yb != 0).sum())                    # 有效目标数在 CPU 上算
            x = Xt[idx].to(device, non_blocking=True)
            y = yb.to(device, non_blocking=True)
            # 目标为 0（padding 位置）用 ignore_index 跳过，不在设备上做 bool 索引（设备兼容）
            logits = model.scores(model.user_vec(x) if windows else model.hidden(x))
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1), ignore_index=0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * n_tok
            cnt += n_tok
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_sec = time.time() - t1
        train_sec += ep_sec
        if not np.isfinite(tot):
            raise RuntimeError(f"epoch {ep} 损失非有限值：{tot}")
        rec = {"event": "epoch", "epoch": ep, "loss": tot / max(cnt, 1), "sec": round(ep_sec, 1),
               "cum_train_sec": round(train_sec, 1)}          # 用于事后计算"达标卡时"

        if ep % args.eval_every == 0:
            topk = predict_topk(model, ds.valid.histories, args.max_len, ev.ks[-1], device, args.eval_batch,
                                args.mask_history)
            res = ev.evaluate(ds.valid, topk)
            score = res["overall"][sel_metric]
            rec.update(valid=res["overall"], valid_line=format_line(res, ev.ks))
            if score > best:
                best, best_ep, bad = score, ep, 0
                best_cum_sec = train_sec
                torch.save(model.state_dict(), ckpt)
            else:
                bad += 1
        emit(rec)
        if bad >= args.patience:
            break

    # ---------------- 最终评测 ----------------
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    results = {}
    for name, samples in (("valid", ds.valid), ("test", ds.test)):
        t2 = time.time()
        topk = predict_topk(model, samples.histories, args.max_len, ev.ks[-1], device, args.eval_batch,
                            args.mask_history)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t2
        res = ev.evaluate(samples, topk)
        res["infer_sec"] = sec
        res["infer_ms_per_sample"] = 1000 * sec / max(len(samples), 1)
        results[name] = res
        if name == "test":
            np.save(os.path.join(args.out, "test_topk.npy"), topk)
        emit({"event": f"final_{name}", "line": format_line(res, ev.ks)})

    # ---------------- 成本 ----------------
    sync = torch.cuda.synchronize if device.type == "cuda" else None
    infer = measure_inference(
        lambda hs: predict_topk(model, hs, args.max_len, ev.ks[-1], device, len(hs), args.mask_history),
        ds.test.histories, sync=sync, n_iter=args.latency_iters)
    n_cards = 1                                          # 单卡实现；多卡版本需改为 world_size
    wall_sec = time.time() - wall_t0
    cost = {
        "n_cards": n_cards,
        "params": n_params,
        "param_bytes": n_params * 4,
        "item_table_bytes": model.item_emb.weight.numel() * model.item_emb.weight.element_size(),
        "train_sec": round(train_sec, 1),
        "wall_sec": round(wall_sec, 1),                  # 进程内全流程：读数据+训练+评测+测延迟
        "train_card_hours": card_hours(train_sec, n_cards),
        "wall_card_hours": card_hours(wall_sec, n_cards),
        "best_epoch": best_ep,
        "epochs_run": ep,
        "best_epoch_cum_train_sec": round(best_cum_sec, 1),
        **infer,
    }
    if device.type == "cuda":
        cost["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    summary = {"model": "SASRec", "args": vars(args), "env": env, "data": ds.stats(),
               "pop_groups": ev.pop_info, "cost": cost, "results": results}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    emit({"event": "done", "best_epoch": best_ep, "cost": cost})
    return summary


if __name__ == "__main__":
    main()
