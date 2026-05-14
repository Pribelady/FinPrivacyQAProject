# -*- coding: utf-8 -*-
import argparse
import json
import os
import random


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = list(read_jsonl(args.input_path))
    random.seed(args.seed)
    random.shuffle(rows)

    n = len(rows)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)

    train = rows[:n_train]
    val = rows[n_train:n_train + n_val]
    test = rows[n_train + n_val:]

    write_jsonl(os.path.join(args.output_dir, "finprivacyqa_train.jsonl"), train)
    write_jsonl(os.path.join(args.output_dir, "finprivacyqa_val.jsonl"), val)
    write_jsonl(os.path.join(args.output_dir, "finprivacyqa_test.jsonl"), test)

    print(f"total={n}, train={len(train)}, val={len(val)}, test={len(test)}")


if __name__ == "__main__":
    main()
