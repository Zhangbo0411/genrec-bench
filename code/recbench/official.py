"""官方 MiniOneRec 数据的 SID 冲突处理与码本转换。

官方 `index.json` 里有 15 组商品共用同一个 (a, b, c) 语义 ID。规则（2026-12-10 定）：

1. **只在 SID 冲突组内部**处理，不做全局按标题去重——全局去重会把 27 件标题是抓取残渣
   `Industrial & Scientific" />` 的不同商品并成一件，也会误并标题相同、规格不同的线材；
2. 组内**标题完全相同**的视为同一商品（重复上架），合并成一个，保留官方编号最小的那件；
3. 合并后组内仍有多个不同商品时，按代表商品的官方编号升序追加 `<d_0>`、`<d_1>`……；
   只有这些商品多一个 token，其余商品保持官方 3 层 SID 不变。

数据加载（`recbench.data.load_official`）和码本导出（本文件的 `write_codebook`）都调用
同一个 `resolve_collisions`，所以两边的商品编号必然一致：合并后剩下的代表商品按官方编号
升序重新编成 1..N（0 留给 padding）。

用法（导出码本）：
  python -m recbench.official --data_dir ../data \
      --out ../artifacts/semid_official
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

LETTERS = "abcdefgh"
TOKEN = re.compile(r"^<([a-h])_(\d+)>$")


def _one(index_dir, pattern):
    hits = sorted(glob.glob(os.path.join(index_dir, pattern)))
    if len(hits) != 1:
        raise RuntimeError(f"{index_dir} 下应有且仅有一份 {pattern}，实际 {len(hits)} 份：{hits}")
    return hits[0]


def read_official_index(index_dir):
    """读官方 index.json / item.json，返回 ({官方编号: [token]}, {官方编号: 元数据})。

    两份文件的键必须完全一致，且每个 SID 层数相同、token 合法——否则后面的冲突判断没有意义。
    """
    with open(_one(index_dir, "*.index.json")) as f:
        index = {int(k): list(v) for k, v in json.load(f).items()}
    with open(_one(index_dir, "*.item.json")) as f:
        items = {int(k): v for k, v in json.load(f).items()}
    if set(index) != set(items):
        diff = sorted(set(index) ^ set(items))[:5]
        raise RuntimeError(f"index.json 与 item.json 的商品编号不一致，例：{diff}")
    lens = {len(v) for v in index.values()}
    if len(lens) != 1:
        raise RuntimeError(f"官方 SID 层数不统一：{sorted(lens)}")
    L = lens.pop()
    for i, toks in index.items():
        for lvl, t in enumerate(toks):
            m = TOKEN.match(t)
            if not m or m.group(1) != LETTERS[lvl]:
                raise RuntimeError(f"商品 {i} 第 {lvl + 1} 层 token 不合法：{t}")
    return index, items, L


def resolve_collisions(index, items):
    """按上面的规则处理冲突。

    返回:
      canon:  {官方编号: 代表商品的官方编号}，未合并的商品指向自己
      dense:  {代表商品官方编号: 新编号 1..N}
      sid:    {代表商品官方编号: [token...]}，冲突组的不同商品多一个 <d_k>
      report: 统计与明细，写进码本目录便于核对
    """
    L = len(next(iter(index.values())))
    suffix_letter = LETTERS[L]
    groups = defaultdict(list)
    for i in sorted(index):
        groups[tuple(index[i])].append(i)

    canon, sid = {}, {}
    merged, suffixed = [], []
    for key, members in groups.items():
        by_title = {}
        for i in members:                                   # members 已按官方编号升序
            by_title.setdefault(items[i].get("title", ""), []).append(i)
        reps = []
        for ids in by_title.values():
            rep = min(ids)
            for i in ids:
                canon[i] = rep
            reps.append(rep)
            if len(ids) > 1:
                merged.append(ids)
        reps.sort()
        if len(reps) == 1:
            sid[reps[0]] = list(key)
        else:
            for r, rep in enumerate(reps):
                sid[rep] = list(key) + [f"<{suffix_letter}_{r}>"]
            suffixed.append(reps)

    if len({tuple(v) for v in sid.values()}) != len(sid):
        raise RuntimeError("处理后语义 ID 仍不唯一")
    dense = {rep: k + 1 for k, rep in enumerate(sorted(sid))}

    def _same(ids, field):
        return len({json.dumps(items[i].get(field), sort_keys=True) for i in ids}) == 1

    report = {
        "n_items_official": len(index),
        "n_items": len(dense),
        "levels": L,
        "collision_groups": sum(1 for m in groups.values() if len(m) > 1),
        "merged_groups": len(merged),
        "merged_items_removed": sum(len(g) - 1 for g in merged),
        "suffixed_groups": len(suffixed),
        "suffixed_items": sum(len(g) for g in suffixed),
        "max_suffix_group": max((len(g) for g in suffixed), default=0),
        "sid_len_dist": {str(k): v for k, v in sorted(Counter(len(v) for v in sid.values()).items())},
        "merged": [{"official_ids": g, "title": items[g[0]].get("title", ""),
                    # 标题相同但描述/品牌不同的合并要人工复核，规则本身只看标题
                    "same_description": _same(g, "description"), "same_brand": _same(g, "brand")}
                   for g in merged],
        "suffixed": [{"official_ids": g, "sid": ["".join(sid[i]) for i in g],
                      "titles": [items[i].get("title", "") for i in g]} for g in suffixed],
    }
    return canon, dense, sid, report


def load_resolved(data_dir):
    """数据加载和码本导出共用的入口。"""
    from recbench.data import official_index_path
    index, items, _ = read_official_index(official_index_path(data_dir))
    canon, dense, sid, report = resolve_collisions(index, items)
    return index, items, canon, dense, sid, report


def _token_key(t):
    m = TOKEN.match(t)
    return LETTERS.index(m.group(1)), int(m.group(2))


def _clean_list_repr(s):
    """官方 item.json 的 description 是 Python 列表的字符串形式（"['...', '...']"），还原成文本。"""
    if isinstance(s, str) and s.startswith("[") and s.endswith("]"):
        try:
            v = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return s
        if isinstance(v, list):
            return " ".join(str(x) for x in v if str(x).strip())
    return s


def official_items(data_dir):
    """按新编号 1..N 的顺序返回 (代表商品官方编号字符串列表, 元数据列表)。

    字段名对齐 semid.text 的口径：官方的 brand 填进 store，description 去掉列表外壳。
    """
    _, items, _, dense, _, _ = load_resolved(data_dir)
    reps = sorted(dense, key=dense.get)
    out = []
    for r in reps:
        it = dict(items[r])
        it["store"] = it.get("brand", "")
        it["description"] = _clean_list_repr(it.get("description", ""))
        out.append(it)
    return [str(r) for r in reps], out


def write_codebook(data_dir, out_dir):
    """把官方码本导出成本项目的码本产物（与 semid.build 的契约相同）。

    sid_ids.npy      (N+1, Lmax)，第 0 行 padding，第 i 行 = 新编号 i 的 SID（右 padding）
    sid_vocab.json   token -> 1..V，只含实际用到的 token（与官方 SFT 加词表的口径一致）
    index.json       新编号 -> token 列表
    item_map.json    官方编号 -> 新编号（被合并的商品指向代表商品的新编号）
    report.json      冲突处理明细
    """
    index, items, canon, dense, sid, report = load_resolved(data_dir)
    os.makedirs(out_dir, exist_ok=True)

    used = sorted({t for v in sid.values() for t in v}, key=_token_key)
    vocab = {t: k + 1 for k, t in enumerate(used)}
    lmax = max(len(v) for v in sid.values())
    arr = np.zeros((len(dense) + 1, lmax), dtype=np.int64)
    by_new = {}
    for rep, nid in dense.items():
        by_new[nid] = sid[rep]
        for j, t in enumerate(sid[rep]):
            arr[nid, j] = vocab[t]

    # ---- 逐条校验：每个官方商品都能从产物里还原出"官方 a/b/c + 可选后缀" ----
    inv = {v: t for t, v in vocab.items()}
    item_map = {}
    for i, toks in index.items():
        nid = dense[canon[i]]
        item_map[str(i)] = nid
        got = [inv[int(x)] for x in arr[nid] if x != 0]
        if got[:len(toks)] != toks:
            raise RuntimeError(f"官方商品 {i} 的前 {len(toks)} 层与官方不一致：{got} vs {toks}")
        if len(got) not in (len(toks), len(toks) + 1):
            raise RuntimeError(f"官方商品 {i} 的 SID 长度异常：{got}")
    assert (arr[0] == 0).all(), "padding 行不为 0"
    assert len({tuple(r) for r in arr[1:].tolist()}) == len(dense), "导出的 SID 不唯一"

    np.save(os.path.join(out_dir, "sid_ids.npy"), arr)
    with open(os.path.join(out_dir, "sid_vocab.json"), "w") as f:
        json.dump(vocab, f, ensure_ascii=False)
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump({str(k): by_new[k] for k in sorted(by_new)}, f, ensure_ascii=False)
    with open(os.path.join(out_dir, "item_map.json"), "w") as f:
        json.dump(item_map, f)
    per_level = Counter(TOKEN.match(t).group(1) for t in used)
    report.update(vocab_size=len(vocab), max_sid_len=lmax,
                  tokens_per_level={k: per_level[k] for k in sorted(per_level)},
                  source="official/index")
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="把官方 MiniOneRec 码本导出成本项目的码本产物")
    p.add_argument("--data_dir", required=True, help="含 official/ 的数据目录")
    p.add_argument("--out", required=True, help="码本产物目录")
    args = p.parse_args(argv)
    rep = write_codebook(args.data_dir, args.out)
    brief = {k: v for k, v in rep.items() if k not in ("merged", "suffixed")}
    print(json.dumps(brief, ensure_ascii=False, indent=1))
    return rep


if __name__ == "__main__":
    main()
