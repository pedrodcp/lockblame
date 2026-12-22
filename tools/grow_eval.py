"""Make a bigger eval set from banking77 messages the adapter was not trained on.

    python tools/grow_eval.py ~/src/iac-lp/mlops --extra 40 --out eval_big.jsonl

Needs pyarrow.
"""
import argparse
import json
import random
import re
import sys
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

# the same dataset commit as iac-lp's make_data.py
REV = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
URL = "https://huggingface.co/datasets/PolyAI/banking77/resolve/{rev}/{path}"


def fetch(path):
    with urllib.request.urlopen(URL.format(rev=REV, path=path)) as r:
        return r.read()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def train_split():
    card = fetch("README.md").decode()
    names = {int(i): n for i, n in re.findall(r"'(\d+)': (\S+)", card)}
    with tempfile.NamedTemporaryFile(suffix=".parquet") as tmp:
        tmp.write(fetch("data/train-00000-of-00001.parquet"))
        tmp.flush()
        table = pq.read_table(tmp.name)
    rows = defaultdict(list)
    for text, label in zip(table.column("text").to_pylist(), table.column("label").to_pylist()):
        # same cleanup as make_data.py, so used messages are recognised
        rows[names[label]].append(" ".join(text.split()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mlops", type=Path, help="the iac-lp mlops/ folder")
    ap.add_argument("--extra", type=int, default=40, help="new messages per intent")
    ap.add_argument("--out", type=Path, default=Path("eval_big.jsonl"))
    ap.add_argument("--seed", type=int, default=78)
    args = ap.parse_args()

    eval_rows = read_jsonl(args.mlops / "eval.jsonl")
    intents = sorted({r["label"] for r in eval_rows})
    used = set()
    for name in ("train.jsonl", "eval.jsonl", "traffic_normal.jsonl", "traffic_shifted.jsonl"):
        used |= {r["text"] for r in read_jsonl(args.mlops / name)}

    train = train_split()
    free = {label: sorted(set(train[label]) - used) for label in intents}
    for label in intents:
        print(f"{label:40} {len(free[label]):4} unused train messages")

    short = [label for label in intents if len(free[label]) < args.extra]
    if short:
        sys.exit(f"not enough unused messages for --extra {args.extra}: {', '.join(short)}")

    rnd = random.Random(args.seed)
    new_rows = []
    for label in intents:
        new_rows += [{"text": t, "label": label} for t in rnd.sample(free[label], args.extra)]
    rnd.shuffle(new_rows)

    # old rows first, in the same order
    with open(args.out, "w") as f:
        for r in eval_rows + new_rows:
            f.write(json.dumps(r) + "\n")
    print(f"{args.out}: {len(eval_rows)} old + {len(new_rows)} new = {len(eval_rows) + len(new_rows)} rows")


if __name__ == "__main__":
    main()
