"""所有模型共用的数据加载与样本构造。

主实验使用 official 模式。按上游给定的训练、验证、测试切分读取历史和目标，
处理语义 ID 冲突后统一编号为 1..N，0 留给 padding。
last_out 和 timestamp 模式用于另行准备的 5-core 数据。
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

SPLIT_FILES = {
    "last_out": "5core/last_out_{dataset}.{part}.csv",
    "timestamp": "5core/timestamp_{dataset}.{part}.csv",
}
ALL_FILE = "5core/rating_only_{dataset}.csv"
# 官方 MiniOneRec 附带数据：official/{part}/ 下每个目录各一份 CSV，文件名含品类与时间窗
OFFICIAL_DIR = "official"
# 只有一个品类目录时（本地测试的子集、单品类实验）用它兜底，不必显式指定
DEFAULT_DATASET = "Video_Games"
SPLITS = ("last_out", "timestamp", "official")


def dataset_name(data_dir):
    """品类名从目录里唯一那份 rating_only_*.csv 反推。

    换品类只需要把文件放进 data_dir，调用方不用改参数；目录里有多份时要求显式给定，
    避免静默读错数据（读错品类不会报错，只会让整张结果表对不上）。
    """
    import glob
    hits = sorted(glob.glob(os.path.join(data_dir, "5core/rating_only_*.csv")))
    if len(hits) == 1:
        return os.path.basename(hits[0])[len("rating_only_"):-len(".csv")]
    if not hits:
        return DEFAULT_DATASET
    raise RuntimeError(f"{data_dir}/5core 下有 {len(hits)} 份 rating_only_*.csv，无法判断品类：{hits}")


def split_path(data_dir, split, part):
    return os.path.join(data_dir, SPLIT_FILES[split].format(dataset=dataset_name(data_dir), part=part))


def all_path(data_dir):
    return os.path.join(data_dir, ALL_FILE.format(dataset=dataset_name(data_dir)))


def official_paths(data_dir):
    """official/{train,valid,test}/ 下各取唯一一份 CSV，返回 {part: 路径}。

    目录里有多份时直接报错：官方每种口径只产一份，多份说明混进了别的数据集。
    """
    import glob
    out = {}
    for part in ("train", "valid", "test"):
        hits = sorted(glob.glob(os.path.join(data_dir, OFFICIAL_DIR, part, "*.csv")))
        if len(hits) != 1:
            raise RuntimeError(f"{data_dir}/{OFFICIAL_DIR}/{part} 下应有且仅有一份 csv，实际 {len(hits)} 份：{hits}")
        out[part] = hits[0]
    return out


def official_index_path(data_dir):
    """官方语义 ID 索引目录（index.json / item.json / emb-*.npy）。"""
    return os.path.join(data_dir, OFFICIAL_DIR, "index")


def _read(path):
    """返回 [(user, item, rating, ts)]，保持文件原始顺序。"""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append((r["user_id"], r["parent_asin"], float(r["rating"]), int(r["timestamp"])))
    return rows


def _read_official(path):
    """读官方宽表，返回 [(user, [history_item_id], target_item_id)]，保持文件原始顺序。

    官方一行就是一个训练/评测样本：history 已按时间排好并截断到 10，item_id 是 0 起的整数编号。
    表里没有评分和时间戳，顺序即时间顺序（官方按 target 时间戳全局排序后切的 80/10/10）。
    """
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            hist = [int(x) for x in r["history_item_id"].strip("[]").split(",") if x.strip()]
            rows.append((r["user_id"], hist, int(r["item_id"])))
    return rows


def _check_contiguous(ids, tag):
    """官方编号必须是 0..N-1 连续，否则 +1 平移会让编号错位。"""
    n = len(ids)
    if ids != set(range(n)):
        missing = sorted(set(range(n)) - ids)[:5]
        raise RuntimeError(f"{tag} 的商品编号不是 0..{n - 1} 连续，缺 {missing}")


def load_official(data_dir: str, max_users: int | None = None) -> Dataset:
    """按官方 MiniOneRec 口径读数据，不做任何重排。

    - 商品编号：官方 0 起的编号先经过 SID 冲突处理（见 `recbench.official`）——
      冲突组内标题相同的重复上架合并成一个代表商品——再把代表商品按官方编号升序编成 1..N，
      0 留给 padding。码本导出用的是同一个映射，所以数据和码本必然逐项对齐；
      没有 official/index 时（本地测试的小数据）不合并，直接整体 +1；
    - train 序列由该用户 train 各行拼接还原（首行的 history + 各行的 target），
      并校验后一行的 history 确实是前文的后缀，不连续就直接报错（在合并前的官方编号上校验）；
    - valid/test 每条记录就是一个评测样本，history 用官方给的那一段（已截到 10）。
    """
    parts = {p: _read_official(path) for p, path in official_paths(data_dir).items()}

    ids = set()
    for rows in parts.values():
        for _, hist, tgt in rows:
            ids.add(tgt)
            ids.update(hist)
    _check_contiguous(ids, data_dir)

    if os.path.isdir(official_index_path(data_dir)):
        from recbench.official import load_resolved
        index, _, canon, dense, _, _ = load_resolved(data_dir)
        if set(index) != ids:
            raise RuntimeError(f"官方码本商品数 {len(index)} 与交互数据 {len(ids)} 不一致")
        remap = {i: dense[canon[i]] for i in ids}
    else:
        remap = {i: i + 1 for i in ids}
    n_items = len(set(remap.values()))
    item2id = {str(i): remap[i] for i in sorted(ids)}        # 官方编号 -> 我们的编号（合并的指向同一个）
    m = remap.__getitem__

    user2id = {}
    for p in ("train", "valid", "test"):
        for u, _, _ in parts[p]:
            if u not in user2id:
                user2id[u] = len(user2id)
    if max_users is not None:
        keep = set(list(user2id)[:max_users])
        user2id = {u: i for i, u in enumerate(k for k in user2id if k in keep)}
        parts = {p: [r for r in rows if r[0] in keep] for p, rows in parts.items()}

    # 还原每个用户的完整 train 序列；连续性在官方编号上校验，合并前后不影响判断
    raw_seqs = {}
    for u, hist, tgt in parts["train"]:
        uid = user2id[u]
        if uid not in raw_seqs:
            raw_seqs[uid] = list(hist)
        elif hist and raw_seqs[uid][-len(hist):] != hist:
            raise RuntimeError(f"用户 {u} 的 train 历史不连续，无法还原序列")
        raw_seqs[uid].append(tgt)
    train_seqs = {uid: [m(i) for i in s] for uid, s in raw_seqs.items()}

    cnt = np.zeros(n_items + 1, dtype=np.int64)
    for s in train_seqs.values():
        np.add.at(cnt, s, 1)
    train_items = cnt > 0

    valid, test = EvalSamples(), EvalSamples()
    for part, store in (("valid", valid), ("test", test)):
        for u, hist, tgt in parts[part]:
            uid = user2id[u]
            _append(store, uid, [m(i) for i in hist], m(tgt), train_items,
                    cold=uid not in train_seqs)

    return Dataset("official", n_items, item2id, user2id, train_seqs, valid, test, cnt, train_items)


@dataclass
class EvalSamples:
    """一组评测样本。history 为不含 padding 的商品编号列表。"""
    users: list = field(default_factory=list)        # 用户编号
    histories: list = field(default_factory=list)    # list[list[int]]
    targets: list = field(default_factory=list)      # int
    # 时间切分专用标记
    target_is_new: list = field(default_factory=list)   # 目标商品在 train 中未出现
    user_is_cold: list = field(default_factory=list)    # 该用户在 train 中无任何交互

    def __len__(self):
        return len(self.targets)


@dataclass
class Dataset:
    split: str
    n_items: int                     # 不含 padding；编号范围 1..n_items
    item2id: dict
    user2id: dict
    train_seqs: dict                 # user_id(int) -> list[int]，按时间
    valid: EvalSamples
    test: EvalSamples
    item_train_count: np.ndarray     # [n_items+1]，训练集热度，用于分层
    train_items: np.ndarray          # bool [n_items+1]，是否在训练集中出现

    def stats(self):
        return {
            "split": self.split,
            "n_items": self.n_items,
            "n_users": len(self.user2id),
            "n_train_users": len(self.train_seqs),
            "n_train_inter": int(sum(len(s) for s in self.train_seqs.values())),
            "n_valid": len(self.valid),
            "n_test": len(self.test),
            "test_new_item_ratio": float(np.mean(self.test.target_is_new)) if len(self.test) else 0.0,
            "test_cold_user_ratio": float(np.mean(self.test.user_is_cold)) if len(self.test) else 0.0,
        }


def build_item_map(data_dir):
    items = sorted({r[1] for r in _read(all_path(data_dir))})
    return {a: i + 1 for i, a in enumerate(items)}


def load_dataset(data_dir: str, split: str = "last_out", max_users: int | None = None) -> Dataset:
    """读取官方切分。

    max_users：只用于本地冒烟测试，按 train 文件中首次出现的顺序截取前 N 个用户。
    """
    assert split in SPLITS, split
    if split == "official":
        return load_official(data_dir, max_users)
    item2id = build_item_map(data_dir)
    parts = {p: _read(split_path(data_dir, split, p)) for p in ("train", "valid", "test")}

    # 用户编号：按三份文件首次出现的顺序
    user2id = {}
    for p in ("train", "valid", "test"):
        for u, *_ in parts[p]:
            if u not in user2id:
                user2id[u] = len(user2id)
    if max_users is not None:
        keep = set(list(user2id)[:max_users])
        user2id = {u: i for i, u in enumerate(k for k in user2id if k in keep)}
        parts = {p: [r for r in rows if r[0] in keep] for p, rows in parts.items()}

    train_seqs = defaultdict(list)
    for u, a, _, _ in parts["train"]:
        train_seqs[user2id[u]].append(item2id[a])
    train_seqs = dict(train_seqs)

    n_items = len(item2id)
    cnt = np.zeros(n_items + 1, dtype=np.int64)
    for s in train_seqs.values():
        np.add.at(cnt, s, 1)
    train_items = cnt > 0

    valid, test = EvalSamples(), EvalSamples()
    if split == "last_out":
        v_map = {user2id[u]: item2id[a] for u, a, _, _ in parts["valid"]}
        t_map = {user2id[u]: item2id[a] for u, a, _, _ in parts["test"]}
        for uid in sorted(train_seqs):
            h = train_seqs[uid]
            if uid in v_map:
                _append(valid, uid, list(h), v_map[uid], train_items, cold=False)
            if uid in t_map:
                _append(test, uid, list(h) + [v_map[uid]], t_map[uid], train_items, cold=False)
    else:
        # 时间切分：按官方文件顺序拼接各段，逐条生成样本
        hist = {uid: list(s) for uid, s in train_seqs.items()}
        for part, store in (("valid", valid), ("test", test)):
            for u, a, _, _ in parts[part]:
                uid = user2id[u]
                h = hist.setdefault(uid, [])
                _append(store, uid, list(h), item2id[a], train_items, cold=uid not in train_seqs)
                h.append(item2id[a])

    return Dataset(split, n_items, item2id, user2id, train_seqs, valid, test, cnt, train_items)


def _append(store: EvalSamples, uid, hist, target, train_items, cold):
    store.users.append(uid)
    store.histories.append(hist)
    store.targets.append(target)
    store.target_is_new.append(not bool(train_items[target]))
    store.user_is_cold.append(bool(cold))


def save_item_map(ds: Dataset, path: str):
    with open(path, "w") as f:
        json.dump(ds.item2id, f)
