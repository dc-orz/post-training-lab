"""Compare SFT and DPO on matched retry traces for diagnosis or final evaluation."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from evaluate import evaluate_rows
from prepare_data import SPLITS, SYSTEM


def make_cases(seed=903, min_attempts=4):
    rng = random.Random(seed)
    cases = []
    for tool in SPLITS["train"][1]:
        for compact in (True, False):
            for outcome in ("failed", "recovered"):
                failures = [rng.choice(("timeout", "unavailable")) for _ in range(6)]
                final = "success" if outcome == "recovered" else rng.choice(("timeout", "unavailable"))
                events = []
                for status in [*failures, final]:
                    latency = rng.randint(4, 990)
                    if compact:
                        events.append(f"{tool} | {latency} ms | {status}")
                    else:
                        events.append(f"tool={tool} status={status} latency_ms={latency}")
                # Keep the last event fixed and insert one earlier failure at a time.
                for attempts in range(min_attempts, 8):
                    trace = "\n".join([*events[:attempts - 1], events[-1]])
                    status = "ok" if attempts == 1 and final == "success" else outcome
                    expected = {"outcome": status, "attempts": attempts}
                    cases.append({"messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": trace},
                        {"role": "assistant", "content": json.dumps(expected)},
                    ]})
    rng.shuffle(cases)
    return cases


def summarize(sft, dpo):
    groups = {n: Counter() for n in sorted({r["expected"]["attempts"] for r in sft})}
    predictions_on_four = {"SFT": Counter(), "DPO": Counter()}
    for before, after in zip(sft, dpo, strict=True):
        if before["input"] != after["input"] or before["expected"] != after["expected"]:
            raise ValueError("Mismatched evaluation records.")
        n = before["expected"]["attempts"]
        old, new = before["metrics"]["correct"], after["metrics"]["correct"]
        groups[n].update(total=1, sft=int(old), dpo=int(new),
                         gained=int(new and not old), lost=int(old and not new))
        if n == 4:
            for name, row in (("SFT", before), ("DPO", after)):
                count = str(json.loads(row["output"])["attempts"]) if row["metrics"]["schema"] else "格式不合规"
                predictions_on_four[name][count] += 1
    print("\n实际次数 | SFT 严格通过 | DPO 严格通过 | 错→对 | 对→错")
    for n, g in groups.items():
        print(f"{n} | {g['sft']}/{g['total']} | {g['dpo']}/{g['total']} | {g['gained']} | {g['lost']}")
    for name, counts in predictions_on_four.items():
        print(f"真值为 4 时，{name} 输出的次数分布：{dict(sorted(counts.items()))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-adapter", type=Path,
                      help="Evaluate another adapter against the saved holdout inputs and SFT predictions.")
    mode.add_argument("--final", action="store_true",
                      help="Evaluate the selected DPO+SFT adapter and original SFT on fresh 1–7 attempt cases.")
    args = parser.parse_args()
    out = Path("runs/dpo-holdout")
    if args.compare_adapter is not None:
        rows = [json.loads(line) for line in (out / "inputs.jsonl").read_text().splitlines()]
        sft = [json.loads(line) for line in (out / "sft.jsonl").read_text().splitlines()]
        path = out / "comparisons" / args.compare_adapter.name / "dpo.jsonl"
        evaluate_rows(rows, "models/qwen-base-native-eos", str(args.compare_adapter), path)
        predictions = [json.loads(line) for line in path.read_text().splitlines()]
        summarize(sft, predictions)
        return
    if args.final:
        out = Path("runs/dpo-final")
        rows = make_cases(seed=20261129, min_attempts=1)
        dpo_adapter = "adapters/dpo-balanced-four-sft"
    else:
        rows = make_cases()
        dpo_adapter = "adapters/dpo-pilot"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "inputs.jsonl").open("w", encoding="utf-8") as output:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=output)
    results = {}
    for name, adapter in (("SFT", "adapters/sft-native-eos"), ("DPO", dpo_adapter)):
        print(f"\n{name} ({adapter}) · {len(rows)} 道留出题", flush=True)
        path = out / f"{name.lower()}.jsonl"
        evaluate_rows(rows, "models/qwen-base-native-eos", adapter, path)
        results[name] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    summarize(results["SFT"], results["DPO"])


if __name__ == "__main__":
    main()
