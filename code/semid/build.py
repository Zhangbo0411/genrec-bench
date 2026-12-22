"""码本构建入口：文本 → 嵌入 → 预处理 → RQ-VAE → 语义 ID → 质量评估。

产物（<out>/）：
  texts.json        每件商品的拼接文本
  item2id.json      与 SASRec 完全一致的商品编号（1..N）
  emb_raw.npy       (N, D) 文本编码器输出或官方嵌入
  emb_prep.npy      (N, 256) PCA 后
  pca.npz           均值 / 投影矩阵 / 缩放系数
  codebooks.npz     (L, K, e_dim)
  codes_raw.npy     (N, L) 每层码（已消冲突）
  index.json        商品编号 → ["<a_9>","<b_31>","<c_200>"]（冲突商品带后缀）
  sid_ids.npy       (N, L+1) 整数化语义 ID，0 为 padding
  sid_vocab.json    token → 整数编号
  metrics.json      验收指标
  log.jsonl         全过程日志

用法（本机冒烟）：
  python -m semid.build --data_dir ../data --out /tmp/semid_smoke --limit 500 --epochs 300 --device cpu
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recbench.data import load_dataset, official_index_path  # noqa: E402
from semid import metrics as M  # noqa: E402
from semid.encoder import encode_texts  # noqa: E402
from semid.index import build_index, to_id_list  # noqa: E402
from semid.prep import anisotropy, prep  # noqa: E402
from semid.rqvae import train_rqvae  # noqa: E402
from semid.text import build_text, load_items  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--emb_model", help="指定文本编码器。默认在 official 模式使用上游嵌入")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--emb_batch", type=int, default=32)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--device", default="auto")
    p.add_argument("--pca_dim", type=int, default=256)
    p.add_argument("--whiten", type=int, default=0)
    p.add_argument("--K", type=int, default=256)
    p.add_argument("--L", type=int, default=3)
    p.add_argument("--e_dim", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--eval_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--limit", type=int, default=0, help="只编码/训练前 N 个商品，仅用于冒烟")
    p.add_argument("--suffix_all", type=int, default=0, help="给所有商品加后缀（定长语义 ID）")
    p.add_argument("--npy_only", type=int, default=0, help="复用已有 emb_raw.npy，只重跑 RQ-VAE 及之后")
    p.add_argument("--export_from", default="best_collision", choices=["best_collision", "best_recon"],
                   help="导出哪个检查点最优的码本；best_recon 重建误差更小，best_collision 冲突更少")
    return p.parse_args(argv)


def write_sid_artifacts(codes, asins, out_dir, suffix_all=False):
    """把每层码写成按商品编号对齐的语义 ID 产物。
    codes 第 r 行 = 商品编号 r+1 = asins[r]；对外产物统一用 1..N 编号，0 只表示 padding。"""
    index0, stats = build_index(codes, suffix_all=suffix_all)          # 0 起的行号
    by_id = {r + 1: index0[r] for r in range(len(index0))}
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump({str(k): v for k, v in by_id.items()}, f, ensure_ascii=False)
    with open(os.path.join(out_dir, "index_asin.json"), "w") as f:
        json.dump({asins[r]: index0[r] for r in range(len(index0))}, f, ensure_ascii=False)

    # token 词表：1..V，0 留给 padding
    vocab = {}
    for r in range(len(index0)):
        for t in index0[r]:
            vocab.setdefault(t, len(vocab) + 1)
    max_len = max(len(v) for v in index0.values())
    sid = np.zeros((len(index0) + 1, max_len), dtype=np.int64)         # 第 0 行 = padding
    for r in range(len(index0)):
        for j, t in enumerate(index0[r]):
            sid[r + 1, j] = vocab[t]
    # 校验：第 0 行全为 padding；其余行是左对齐的有效 token，长度与该商品的语义 ID 长度一致
    assert (sid[0] == 0).all(), "padding 行不为 0"
    lengths = np.array([len(index0[r]) for r in range(len(index0))])
    assert (np.count_nonzero(sid[1:], axis=1) == lengths).all(), "语义 ID 编码与长度不一致"
    assert (sid[1:] > 0).any(axis=1).all(), "存在空语义 ID"
    np.save(os.path.join(out_dir, "sid_ids.npy"), sid)
    with open(os.path.join(out_dir, "sid_vocab.json"), "w") as f:
        json.dump(vocab, f, ensure_ascii=False)
    stats.update(vocab_size=len(vocab), max_sid_len=int(sid.shape[1]), id_offset=1)
    return by_id, stats


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "log.jsonl")

    def log(rec):
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    t0 = time.time()
    log({"event": "start", "args": vars(args)})

    # ---------- 1. 文本 ----------
    ids, items = load_items(args.data_dir)
    if args.limit:
        ids, items = ids[:args.limit], items[:args.limit]
    n = len(ids)
    texts = [build_text(it) for it in items]
    empty = sum(1 for t in texts if not t)
    with open(os.path.join(args.out, "texts.json"), "w") as f:
        json.dump(texts, f, ensure_ascii=False)
    log({"event": "text", "n": len(texts), "empty": empty,
         "mean_chars": round(float(np.mean([len(t) for t in texts])), 1), "sec": round(time.time() - t0, 1)})

    # 冲突合并后多个官方编号可能指向同一行。
    index_dir = Path(official_index_path(args.data_dir))
    official = index_dir.is_dir()
    ds = load_dataset(args.data_dir, "official" if official else "last_out")
    item2id = {k: v for k, v in ds.item2id.items() if v <= n}
    if [item2id[k] for k in ids] != list(range(1, n + 1)):
        raise ValueError("元数据与数据集商品编号不一致")
    with open(os.path.join(args.out, "item2id.json"), "w") as f:
        json.dump(item2id, f)

    # ---------- 2. 嵌入 ----------
    raw_path = os.path.join(args.out, "emb_raw.npy")
    if args.npy_only:
        emb = np.load(raw_path)
        log({"event": "embed_reused", "shape": list(emb.shape)})
    elif official and not args.emb_model:
        files = list(index_dir.glob("*.emb-qwen-td.npy"))
        if len(files) != 1:
            raise ValueError("请先运行 python scripts/prepare_data.py --with-embeddings，或指定 --emb_model")
        matrix = np.load(files[0], mmap_mode="r")
        if matrix.ndim != 2 or matrix.shape[0] != len(ds.item2id):
            raise ValueError("官方嵌入的行数与合并前商品数不符")
        emb = matrix[np.asarray(ids, dtype=int)].astype(np.float32)
        np.save(raw_path, emb)
        log({"event": "embed_official", "shape": list(emb.shape)})
    else:
        emb = encode_texts(texts, args.emb_model or "Qwen/Qwen3-Embedding-0.6B", device=args.device, max_len=args.max_len,
                           batch_size=args.emb_batch, dtype=args.dtype, log=log)
        np.save(raw_path, emb)
        log({"event": "embed_done", "shape": list(emb.shape), "sec": round(time.time() - t0, 1)})

    if emb.ndim != 2 or len(emb) != n:
        raise ValueError("嵌入形状与商品数不符")

    # ---------- 3. 预处理 ----------
    prepared, pca = prep(emb, pca_dim=args.pca_dim, whiten=bool(args.whiten))
    np.save(os.path.join(args.out, "emb_prep.npy"), prepared)
    np.savez(os.path.join(args.out, "pca.npz"), **pca)
    log({"event": "prep", "shape": list(prepared.shape),
         "explained_variance": round(pca["explained_variance"], 4),
         "cos_raw": round(anisotropy(emb), 4), "cos_prep": round(anisotropy(prepared), 4)})

    # ---------- 4. RQ-VAE ----------
    model, codes, rm, ckpt = train_rqvae(
        prepared, args.out, K=args.K, L=args.L, e_dim=args.e_dim, epochs=args.epochs,
        batch_size=args.batch_size, eval_every=args.eval_every, seed=args.seed,
        device=args.device, log=log, export_from=args.export_from)
    np.save(os.path.join(args.out, "codes_raw.npy"), codes)
    np.savez(os.path.join(args.out, "codebooks.npz"), codebook=model.codebook.detach().cpu().numpy())
    import torch
    torch.save(model.state_dict(), os.path.join(args.out, "rqvae.pt"))

    # ---------- 5. 语义 ID ----------
    # codes 的第 r 行对应商品编号 r+1（recbench 编号从 1 开始，0 为 padding）。
    # 对外产物一律按商品编号对齐，避免下游差一位：
    #   index.json    键 = 商品编号（"1".."N"）
    #   index_asin.json 键 = parent_asin
    #   sid_ids.npy   第 0 行为 padding（全 0），第 i 行 = 商品编号 i 的语义 ID
    index, istats = write_sid_artifacts(codes, ids, args.out,
                                        suffix_all=bool(args.suffix_all))
    log({"event": "index", **istats})

    # ---------- 6. 质量评估 ----------
    # 元数据里的 categories 是列表（元数据格式如此），直接取用
    cats = [it.get("categories") or [] for it in items]
    titles = [it.get("title") or "" for it in items]
    rep = M.report(codes, cats, titles)
    rep["build"] = {"n_items": n, "K": args.K, "L": args.L, "pca_dim": args.pca_dim,
                    "rqvae": rm, "decode": istats}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log({"event": "metrics", "collision_before_suffix": rep["collision_rate_before_suffix"],
         "unique_full_sid": rep["unique_full_sid"], "usage": [x["used_codes"] for x in rep["level"]],
         "perplexity": [round(x["perplexity"], 1) for x in rep["level"]]})
    log({"event": "done", "sec": round(time.time() - t0, 1)})
    return rep


if __name__ == "__main__":
    main()
