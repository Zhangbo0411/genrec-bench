"""用固定的文本编码器把商品文本编码成向量。

编码器冻结，不参与任何训练；TIGER 和 MiniOneRec 共用同一份输出。
Qwen3-Embedding-0.6B 的用法：左侧 padding、取最后一个 token（文档句无需指令前缀）、L2 归一化。
"""
from __future__ import annotations

import sys
import time

import numpy as np


def encode_texts(texts, model_path, device="auto", max_len=512, batch_size=32,
                 dtype="float32", limit=0, log=print):
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    if limit:
        texts = texts[:limit]

    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left", trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, torch_dtype=torch_dtype, trust_remote_code=True,
                                      attn_implementation="eager")
    model = model.to(dev).eval()

    enc = tok(list(texts), max_length=max_len, truncation=True, add_special_tokens=True)["input_ids"]
    lens = np.array([len(x) for x in enc])
    log({"event": "tokenize", "n": len(texts), "mean_tokens": round(float(lens.mean()), 1),
         "max_tokens": int(lens.max()), "truncated_ratio": round(float((lens >= max_len).mean()), 4)})

    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    order = np.argsort(-lens)                       # 长度排序，减少 padding
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            batch = tok.pad({"input_ids": [enc[i] for i in idx]}, return_tensors="pt")
            batch = {k: v.to(dev) for k, v in batch.items()}
            h = model(**batch).last_hidden_state
            e = h[:, -1].float()                    # left padding：最后一个位置就是最后一个真实 token
            e = torch.nn.functional.normalize(e, dim=-1)
            out[idx] = e.cpu().numpy()
            done = s + len(idx)
            if (s // batch_size) % 20 == 0:
                el = time.time() - t0
                log({"event": "encode", "done": done, "total": len(order), "sec": round(el, 1),
                     "item_per_sec": round(done / max(el, 1e-9), 1),
                     "eta_min": round(el / done * (len(order) - done) / 60, 1) if done else None})
    bad = ~np.isfinite(out).all(1)
    if bad.any():
        raise RuntimeError(f"{int(bad.sum())} 个嵌入为 NaN/Inf，改用 float32 重试")
    return out
