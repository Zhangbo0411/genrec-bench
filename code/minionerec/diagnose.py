"""诊断：把同一个检查点分别放在「训练集 prompt」和「验证/测试集」上评测。

用途：判断某个 SFT 检查点是否在训练分布上过度拟合。RL 的奖励只算在训练历史的 prompt 上，
如果模型在训练 prompt 上的命中率远高于验证集，那么 RL 的梯度就会把模型往「记住训练集」的方向推，
表现为训练集指标涨、验证集指标跌。

训练集样本的构造与 RL 完全一致：`build_examples(ds.train_seqs, ...)` 产生 (历史, 下一个商品)，
历史截断到 --max_len，左右 padding 与评测相同。

用法（本地冒烟）：
  python -m minionerec.diagnose --data_dir DATA --semid_dir SEMID --model_dir QWEN \\
      --ckpts a=runs/mor_lo_s42/best.pt b=runs/mor3_lo_s42/best.pt --out runs/diag
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from recbench.cost import card_hours  # noqa: E402
from recbench.data import EvalSamples, load_dataset  # noqa: E402
from recbench.evaluator import Evaluator  # noqa: E402

from minionerec import data as D  # noqa: E402
from minionerec.model import MiniOneRec, beam_search  # noqa: E402
from minionerec.train import make_parser_batches, per_item_hist, pick_device, set_seed  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="训练集 vs 验证集 过拟合诊断")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--semid_dir", required=True)
    p.add_argument("--model_dir", required=True, help="Qwen 目录，只用来建结构和分词器")
    p.add_argument("--ckpts", nargs="+", required=True, help="名字=路径，可给多个")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="last_out", choices=["last_out", "timestamp", "official"])
    p.add_argument("--n_train", type=int, default=5000, help="抽多少条训练 prompt；0 = 全部")
    p.add_argument("--n_eval", type=int, default=5000, help="valid/test 各抽多少条；0 = 全部")
    p.add_argument("--max_len", type=int, default=20, help="必须与训练时一致")
    p.add_argument("--beam", type=int, default=20)
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--ks", default="5,10,20")
    p.add_argument("--latency_iters", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def pick_indices(n, k, rng):
    """抽 k 条（k=0 或 >= n 时全取），返回升序下标，保证各检查点用同一批样本。"""
    if k <= 0 or k >= n:
        return np.arange(n)
    return np.sort(rng.choice(n, size=k, replace=False))


def run_metrics(top, targets, ev):
    n = len(targets)
    # users 给成一一对应，让 evaluate 里的「按用户等权」分支也有定义（这里每条样本一个用户）
    res = ev.evaluate(EvalSamples(users=list(range(n)), histories=[[]] * n, targets=list(targets),
                                  user_is_cold=[False] * n), np.asarray(top))
    out = {k: res["overall"][k] for k in res["overall"] if k != "n"}
    out["n"] = res["overall"]["n"]
    out["validity"] = res["validity"]
    return out


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    from transformers import AutoTokenizer

    ds = load_dataset(args.data_dir, args.split, None)
    sid, sid_tokens, per_item = D.load_sid(args.semid_dir)
    if sid.shape[0] - 1 != ds.n_items:
        raise SystemExit(f"码本商品数 {sid.shape[0] - 1} 与数据集 {ds.n_items} 不一致")
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    sid_lo, sid_hi, _ = D.add_sid_tokens(tok, sid_tokens)
    pad_id = tok.pad_token_id
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    from tiger.trie import SidTrie
    trie = SidTrie(sid, bos=-1, eos=-1, device=device)

    # ---- 训练集 prompt（与 RL 的 rec_pool 同源）----
    hist, tgt = D.build_examples(ds.train_seqs, per_item, args.max_len)
    ti = pick_indices(len(hist), args.n_train, rng)
    train_hist = [hist[i] for i in ti]
    train_tgt = np.asarray([tgt[i] for i in ti], dtype=np.int64)
    vi = pick_indices(len(ds.valid), args.n_eval, rng)
    valid_hist = [ds.valid.histories[i] for i in vi]
    valid_tgt = np.asarray(ds.valid.targets)[vi]
    si = pick_indices(len(ds.test), args.n_eval, rng)
    test_hist = [ds.test.histories[i] for i in si]
    test_tgt = np.asarray(ds.test.targets)[si]

    ks = tuple(int(k) for k in args.ks.split(","))
    ev = Evaluator(ds, ks=ks)
    beam = args.beam or ks[-1]

    def predict(hists):
        p_ids, p_mask = make_parser_batches(hists, per_item, tok, args.max_len, pad_id)
        top, bst = beam_search(model, trie, p_ids, p_mask, beam=beam, kmax=beam, sid_lo=sid_lo, sid_hi=sid_hi,
                               device=device, eos_id=eos_id, prompt_chunk=args.eval_batch)
        return top, bst

    model = MiniOneRec(args.model_dir, dtype=torch.float32)
    model.resize(len(tok))
    model.to(device)
    model.eval()
    logf = open(os.path.join(args.out, "log.jsonl"), "a")

    def emit(rec):
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logf.flush()

    emit({"event": "start", "args": vars(args), "device": str(device),
          "data": {"n_train_pool": len(hist), "n_train_used": len(train_hist),
                   "n_valid_used": len(valid_hist), "n_test_used": len(test_hist)}})

    rows = []
    t_all = time.time()
    for spec in args.ckpts:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--ckpts 需要 名字=路径，收到 {spec}")
        t0 = time.time()
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        item = {"ckpt": name, "path": path}
        for part, hs, ts in (("train", train_hist, train_tgt), ("valid", valid_hist, valid_tgt),
                             ("test", test_hist, test_tgt)):
            t1 = time.time()
            top, bst = predict(hs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            m = run_metrics(top, ts, ev)
            m["sec"] = round(time.time() - t1, 1)
            m["beam"] = bst
            item[part] = m
            emit({"event": "part", "ckpt": name, "part": part, **{k: m[k] for k in m if k.startswith(("recall", "ndcg", "n"))}})
        item["sec"] = round(time.time() - t0, 1)
        rows.append(item)

    # ---- 汇总：训练集与验证集的差值 ----
    summary = {"args": vars(args), "device": str(device), "ks": list(ks), "rows": rows,
               "wall_sec": round(time.time() - t_all, 1)}
    if device.type == "cuda":
        summary["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        summary["card_hours"] = card_hours(summary["wall_sec"], torch.cuda.device_count() or 1)
    k = ks[-1]                                  # 用最大的 K 作展示口径
    print("\n%-14s %-8s %9s %9s" % ("检查点", "数据", f"R@{k}", f"N@{k}"), flush=True)
    for r in rows:
        for part in ("train", "valid", "test"):
            m = r[part]
            print("%-14s %-8s %9.5f %9.5f" % (r["ckpt"], part, m[f"recall@{k}"], m[f"ndcg@{k}"]), flush=True)
        gap = r["train"][f"recall@{k}"] - r["valid"][f"recall@{k}"]
        print("%-14s %-8s %+9.5f  （训练集 − 验证集，R@%d）\n" % (r["ckpt"], "差值", gap, k), flush=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    emit({"event": "done", "wall_sec": summary["wall_sec"]})
    return summary


if __name__ == "__main__":
    main()
