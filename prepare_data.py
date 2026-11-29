"""Generate the three reproducible trace datasets. Python standard library only."""

import argparse
import json
import random
from pathlib import Path


SYSTEM = (
    "记录按时间顺序列出同一次工具调用的所有尝试。请只返回一个 JSON 对象。"
    "outcome 取 ok（首次成功）、recovered（先失败后成功）、failed（最终失败）。"
    "attempts 是尝试总次数，使用整数。"
)
SPLITS = {
    "train": (240, ["search", "fetch", "lookup", "read"], 41),
    "valid": (36, ["lookup_order", "get_event"], 42),
    "test": (60, ["read_metric", "list_docs"], 43),
}


def make_rows(split):
    size, tools, seed = SPLITS[split]
    rng = random.Random(seed)
    rows = []
    seen = set()
    while len(rows) < size:
        index = len(rows)
        outcome = ("ok", "recovered", "failed")[index % 3]
        if outcome == "ok":
            attempts = 1
        elif outcome == "recovered":
            attempts = rng.randint(2, 4)
        else:
            attempts = rng.randint(1, 4)
        tool = rng.choice(tools)
        events = []
        for attempt in range(1, attempts + 1):
            success = attempt == attempts and outcome != "failed"
            status = "success" if success else rng.choice(["timeout", "unavailable"])
            latency = rng.randint(4, 990)
            if index % 2:
                events.append(f"tool={tool} status={status} latency_ms={latency}")
            else:
                events.append(f"{tool} | {latency} ms | {status}")
        trace = "\n".join(events)
        if trace in seen:
            continue
        seen.add(trace)
        answer = {"outcome": outcome, "attempts": attempts}
        rows.append({"messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": trace},
            {"role": "assistant", "content": json.dumps(answer)},
        ]})
    rng.shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        rows = make_rows(split)
        path = args.output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as output:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=output)
        print(f"{split:5} {len(rows):3}  {path}")
        if split == "train":
            example = rows[0]["messages"]
    print("\n第一条训练样本")
    for message in example:
        print(f"[{message['role']}]\n{message['content']}")


if __name__ == "__main__":
    main()
