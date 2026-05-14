# -*- coding: utf-8 -*-
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    with open(args.input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.n:
                break
            obj = json.loads(line)
            print("=" * 80)
            print("ID:", obj.get("id"))
            print("TASK:", obj.get("task_type"))
            print("ENTITIES:", json.dumps(obj.get("entities", {}), ensure_ascii=False))
            print("QUESTION:\n", obj.get("question"))
            print("ANSWER:\n", obj.get("answer"))


if __name__ == "__main__":
    main()
