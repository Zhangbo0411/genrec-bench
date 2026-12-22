"""将元数据中的非空标题、品牌、类别、特征和描述拼接成商品文本。"""
from __future__ import annotations

import html
import json
import os
import re

from recbench.data import _read, all_path, dataset_name

TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")

FIELDS = [("Title", "title"), ("Brand", "store"), ("Categories", "categories"),
          ("Features", "features"), ("Description", "description")]


def clean(s) -> str:
    if s is None:
        return ""
    if isinstance(s, list):
        s = " ".join(str(x) for x in s)
    s = html.unescape(str(s))
    s = TAG.sub(" ", s)
    return SPACE.sub(" ", s).strip()


def build_text(item: dict) -> str:
    parts = []
    for label, key in FIELDS:
        v = clean(item.get(key))
        if v:
            parts.append(f"{label}: {v}")
    return "\n".join(parts)


def load_items(data_dir: str) -> tuple[list[str], list[dict]]:
    """返回 (商品键列表, 元数据列表)，顺序与 recbench 的商品编号一致（编号 1..N）。

    两种数据目录：
    - 有 official/index：官方 MiniOneRec 数据，元数据来自官方 item.json，顺序按冲突处理后的新编号；
    - 否则：5core + raw/meta_<品类>.jsonl，顺序按 parent_asin 字典序。
    """
    from recbench.data import official_index_path
    if os.path.isdir(official_index_path(data_dir)):
        from recbench.official import official_items
        return official_items(data_dir)
    ids = sorted({r[1] for r in _read(all_path(data_dir))})
    meta = {}
    # 元数据文件名跟着品类走：raw/meta_<品类>.jsonl
    meta_path = os.path.join(data_dir, "raw", f"meta_{dataset_name(data_dir)}.jsonl")
    with open(meta_path) as f:
        for line in f:
            m = json.loads(line)
            meta[m["parent_asin"]] = m          # 同 parent_asin 只保留最后一条
    return ids, [meta.get(i, {}) for i in ids]


def build_all(data_dir: str):
    ids, items = load_items(data_dir)
    texts = [build_text(it) for it in items]
    empty = sum(1 for t in texts if not t)
    return ids, texts, empty
