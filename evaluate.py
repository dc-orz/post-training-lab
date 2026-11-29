"""Generate and score held-out answers with the same settings for Base and SFT."""

import argparse
import json
from collections import Counter
from pathlib import Path


def score(text, expected):
    try:
        answer = json.loads(text)
    except ValueError:
        return {"json": False, "schema": False, "correct": False}
    schema = (
        isinstance(answer, dict)
        and set(answer) == {"outcome", "attempts"}
        and answer["outcome"] in ("ok", "failed", "recovered")
        and type(answer["attempts"]) is int
        and answer["attempts"] >= 1
    )
    return {"json": True, "schema": schema, "correct": schema and answer == expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--adapter-path")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(f"data/{args.split}.jsonl").read_text().splitlines()]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        rows = rows[:args.limit]

    evaluate_rows(rows, args.model, args.adapter_path, args.output)


def evaluate_rows(rows, model_path, adapter_path, output_path):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(model_path, adapter_path=adapter_path)
    tokenizer.add_eos_token("<|im_end|>")
    sampler = make_sampler(temp=0)
    totals = Counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for index, row in enumerate(rows, 1):
            messages = row["messages"]
            prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True)
            expected = json.loads(messages[-1]["content"])
            answer = generate(model, tokenizer, prompt=prompt, sampler=sampler, max_tokens=64)
            metrics = score(answer, expected)
            totals.update(metrics)
            record = {"input": messages[-2]["content"], "expected": expected,
                      "output": answer, "metrics": metrics}
            print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
            if index <= 2:
                print(json.dumps(record, ensure_ascii=False, indent=2))
    for name in ("json", "schema", "correct"):
        print(f"{name:7} {totals[name]}/{len(rows)} ({totals[name] / len(rows):.1%})")
    print(output_path)


if __name__ == "__main__":
    main()
