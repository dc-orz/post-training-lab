"""Pair a verified reference answer with one sampled mistake on each all-wrong prompt."""

import argparse
import json
from pathlib import Path

from evaluate import score


def four_attempt_pair(long_pair):
    """Shorten a retry trace to four events and reverse its answer preference."""
    prompt = long_pair["prompt"]
    events = prompt[-1]["content"].splitlines()
    chosen = json.loads(long_pair["chosen"][0]["content"])
    rejected = json.loads(long_pair["rejected"][0]["content"])
    if len(events) <= 4 or chosen["attempts"] != len(events) or rejected != {**chosen, "attempts": 4}:
        raise ValueError("Expected a long trace whose only rejected field is attempts=4.")
    # The first three failures and the original terminal event preserve the outcome.
    shorter = {**prompt[-1], "content": "\n".join([*events[:3], events[-1]])}
    return {"prompt": [*prompt[:-1], shorter],
            "chosen": long_pair["rejected"], "rejected": long_pair["chosen"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    pilot = Path("runs/preference-pilot")
    parser.add_argument("--input", type=Path, default=pilot / "candidates.jsonl")
    parser.add_argument("--output", type=Path, default=pilot / "reference-pairs.jsonl")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")

    pairs = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        expected = row["expected"]  # Known to the trace generator at construction time.
        candidates = [a["text"] for a in row["answers"]]
        scores = [score(text, expected) for text in candidates]
        if any(s["correct"] for s in scores):
            continue
        rejected = next((text for text, s in zip(candidates, scores) if s["schema"]), None)
        if rejected is not None:
            pairs.append({
                "prompt": row["prompt"],
                "chosen": [{"role": "assistant", "content": json.dumps(expected)}],
                "rejected": [{"role": "assistant", "content": rejected}],
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for pair in pairs:
            print(json.dumps(pair, ensure_ascii=False), file=output)
    print(f"标准答案 × 模型错答：{len(pairs)} 对，已保存到 {args.output}")
    if pairs:
        print(json.dumps(pairs[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
