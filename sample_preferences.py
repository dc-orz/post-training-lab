"""Collect model-generated preference pairs for retry counts on Apple Silicon."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from evaluate import score
from prepare_data import SYSTEM, SPLITS


def make_prompts():
    rng = random.Random(29)
    used = {
        json.loads(line)["messages"][1]["content"]
        for line in Path("data/train.jsonl").read_text().splitlines()
    }
    for attempts in range(2, 8):
        for outcome in ("failed", "recovered"):
            for compact in (True, False):
                while True:
                    tool = rng.choice(SPLITS["train"][1])
                    events = []
                    for attempt in range(1, attempts + 1):
                        success = attempt == attempts and outcome == "recovered"
                        status = "success" if success else rng.choice(["timeout", "unavailable"])
                        latency = rng.randint(4, 990)
                        if compact:
                            events.append(f"{tool} | {latency} ms | {status}")
                        else:
                            events.append(f"tool={tool} status={status} latency_ms={latency}")
                    trace = "\n".join(events)
                    if trace not in used:
                        break
                used.add(trace)
                prompt = [{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": trace}]
                yield prompt, {"outcome": outcome, "attempts": attempts}


def preference_pair(prompt, answers):
    chosen = next((a["text"] for a in answers if a["metrics"]["correct"]), None)
    rejected = next((a["text"] for a in answers
                     if a["metrics"]["schema"] and not a["metrics"]["correct"]), None)
    if chosen is None or rejected is None:
        return None
    return {
        "prompt": prompt,
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/preference-pilot"))
    args = parser.parse_args()
    from mlx import core as mx
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(29)
    model, tokenizer = load("Qwen/Qwen2.5-0.5B", adapter_path="adapters/sft-native-eos")
    tokenizer.add_eos_token("<|im_end|>")
    sampler = make_sampler(temp=0.8, top_p=0.95)
    candidates, pairs = [], []
    counts = {"2–4": Counter(), "5–7": Counter()}
    for prompt, expected in make_prompts():
        tokens = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)
        answers = []
        for _ in range(4):
            text = generate(model, tokenizer, prompt=tokens, sampler=sampler, max_tokens=64)
            answers.append({"text": text, "metrics": score(text, expected)})
        pair = preference_pair(prompt, answers)
        if pair:
            pairs.append(pair)
        candidates.append({"prompt": prompt, "expected": expected, "answers": answers})
        correct = sum(a["metrics"]["correct"] for a in answers)
        group = counts["2–4" if expected["attempts"] <= 4 else "5–7"]
        group.update(prompts=1, all_correct=int(correct == 4), all_wrong=int(correct == 0),
                     mixed=int(0 < correct < 4), pairs=int(pair is not None))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("candidates", candidates), ("pairs", pairs)):
        with (args.output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as output:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=output)
    for lengths, group in counts.items():
        print(f"{lengths} 次尝试 | {group['prompts']} 题 | 全对 {group['all_correct']} | "
              f"全错 {group['all_wrong']} | 有对有错 {group['mixed']} | 偏好对 {group['pairs']}")
    print(f"采样回答 {sum(len(row['answers']) for row in candidates)} 个，保留偏好对 {len(pairs)} 组。")
    if pairs:
        print(json.dumps(pairs[0], ensure_ascii=False, indent=2))
    print(args.output_dir)


if __name__ == "__main__":
    main()
