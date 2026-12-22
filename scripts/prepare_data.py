"""Fetch missing files from MiniOneRec, verify the pinned inputs and build the SID index."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from recbench.official import write_codebook


def ensure_file(path, url, expected, offline):
    if path.exists():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"{path} 校验失败，已保留原文件。请检查数据版本。")
    elif offline:
        raise FileNotFoundError(f"缺少 {path}，去掉 --offline 可从上游下载。")
    else:
        print(f"下载 {path.name}", flush=True)
        with urlopen(url, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"{path.name} 下载内容与清单不符，未写入。")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/semid_official")
    parser.add_argument("--offline", action="store_true", help="仅校验已有文件并生成码本")
    parser.add_argument("--with-embeddings", action="store_true", help="额外下载独立 RQ-VAE 实验用向量")
    args = parser.parse_args()
    source = json.loads((ROOT / "configs/official.json").read_text())
    base = f"https://raw.githubusercontent.com/AkaliKong/MiniOneRec/{source['revision']}/data/Amazon"
    try:
        for name, expected in source["sha256"].items():
            if name.endswith(".npy") and not args.with_embeddings:
                continue
            ensure_file(args.data_dir / "official" / name, f"{base}/{name}", expected, args.offline)
        report = write_codebook(args.data_dir, args.out)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"校验通过，{report['n_items']} 件商品，{report['vocab_size']} 个 SID token，输出到 {args.out}")


if __name__ == "__main__":
    main()
