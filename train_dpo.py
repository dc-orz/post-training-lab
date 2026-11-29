"""Run a small sigmoid-DPO experiment starting from the native-EOS SFT adapter."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.lora import LoRALinear

from build_reference_pairs import four_attempt_pair
from evaluate import score


SFT = Path("adapters/sft-native-eos")
BASE = "models/qwen-base-native-eos"
DATA = Path("runs/preference-pilot/reference-pairs.jsonl")
BETA = 0.1
LEARNING_RATE = 0.00002


def split_pairs(rows):
    groups = defaultdict(list)
    for row in rows:
        correct = json.loads(row["chosen"][0]["content"])
        groups[correct["attempts"], correct["outcome"]].append(row)
    train, valid = [], []
    for i, group in enumerate(sorted(groups)):
        partners = sorted(groups[group], key=lambda r: r["prompt"][-1]["content"].startswith("tool="))
        if len(partners) != 2:
            raise ValueError("This pilot expects two formats for each count and outcome.")
        train.append(partners[i % 2])
        valid.append(partners[1 - i % 2])
    return train, valid


def encode_pair(tok, row):
    prompt = tok.apply_chat_template(row["prompt"], add_generation_prompt=True)
    sequences = []
    for side in ("chosen", "rejected"):
        whole = tok.apply_chat_template(row["prompt"] + row[side])
        if whole[:len(prompt)] != prompt:
            raise ValueError("The training and generation prompt must share a prefix.")
        # Score the completion, including its first native EOS, up to the generation boundary.
        end = whole.index(tok.eos_token_id, len(prompt)) + 1
        sequences.append(whole[:end])
    longest = max(map(len, sequences))
    tokens = mx.array([s + [tok.eos_token_id] * (longest - len(s)) for s in sequences])
    # In shifted targets, index len(prompt)-1 predicts the first answer token.
    positions = mx.arange(longest - 1)
    mask = (positions >= len(prompt) - 1) & (positions < mx.array([len(s)-1 for s in sequences])[:, None])
    return tokens, mask


def answer_log_probs(model, tokens, mask):
    logits = model(tokens[:, :-1]).astype(mx.float32)
    nll = nn.losses.cross_entropy(logits, tokens[:, 1:], reduction="none")
    return -(nll * mask).sum(axis=1)


def answer_gap(model, tokens, mask):
    log_probs = answer_log_probs(model, tokens, mask)
    return log_probs[0] - log_probs[1]


def dpo_loss(model, tokens, mask, reference_gap, with_sft=False):
    log_probs = answer_log_probs(model, tokens, mask)
    gap = log_probs[0] - log_probs[1]
    preference_loss = nn.softplus(-BETA * (gap - reference_gap))
    if with_sft:
        chosen_token_nll = -log_probs[0] / mask[0].sum()
        return preference_loss + chosen_token_nll
    return preference_loss


def assess(model, tokenizer, rows, encoded, refs):
    details = []
    for row, (tokens, mask), ref in zip(rows, encoded, refs):
        gap = answer_gap(model, tokens, mask).item()
        prompt = tokenizer.apply_chat_template(row["prompt"], add_generation_prompt=True)
        output = generate(model, tokenizer, prompt=prompt, max_tokens=64, sampler=make_sampler(temp=0))
        expected = json.loads(row["chosen"][0]["content"])
        details.append({"input": row["prompt"][-1]["content"], "expected": expected,
                        "rejected": row["rejected"][0]["content"], "output": output,
                        "correct": score(output, expected)["correct"], "gap": gap, "reference_gap": ref})
    return {"rank_wins": sum(d["gap"] > 0 for d in details),
            "strict_correct": sum(d["correct"] for d in details),
            "mean_gap": mean(d["gap"] for d in details), "examples": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balance-four", action="store_true",
                        help="Add a matched four-event training prompt with the preference reversed.")
    parser.add_argument("--with-sft", action="store_true",
                        help="Add the chosen answer's mean token NLL to the preference loss (weight 1).")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 2 if args.balance_four else 4
    if args.output_dir is None:
        name = "dpo-balanced-four" if args.balance_four else "dpo-pilot"
        args.output_dir = Path("adapters") / (name + "-sft" if args.with_sft else name)
    if args.epochs < 1:
        parser.error("Use at least one epoch.")
    if (args.output_dir / "adapter_config.json").exists() and not (args.output_dir / "metrics.json").exists():
        parser.error("Choose a DPO output directory separate from existing SFT adapters.")
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    train, valid = split_pairs(rows)
    if args.balance_four:
        train = train + [four_attempt_pair(row) for row in train]
    print(f"Training on {len(train)} pairs for {args.epochs} epochs ({len(train) * args.epochs} updates)")
    seed = 29
    mx.random.seed(seed)
    rng = random.Random(seed)
    model, tok = load(BASE, adapter_path=str(SFT))
    tok.add_eos_token("<|im_end|>")
    model.freeze()
    for _, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            layer.unfreeze(keys=["lora_a", "lora_b"], recurse=False, strict=True)
    params = dict(tree_flatten(model.trainable_parameters()))
    if set(params) != set(mx.load(str(SFT / "adapters.safetensors"))):
        raise ValueError("Trainable tensors must match the source SFT adapter.")

    train_inputs = [encode_pair(tok, p) for p in train]
    valid_inputs = [encode_pair(tok, p) for p in valid]
    # Fixed floats pin the reference to the initial SFT model for the whole run.
    train_refs = [answer_gap(model, *item).item() for item in train_inputs]
    valid_refs = [answer_gap(model, *item).item() for item in valid_inputs]
    before = assess(model, tok, valid, valid_inputs, valid_refs)
    print(f"Before DPO | rank {before['rank_wins']}/{len(valid)} | correct {before['strict_correct']}/{len(valid)}")
    optimizer = optim.Adam(learning_rate=LEARNING_RATE)
    loss_and_grad = nn.value_and_grad(model, dpo_loss)
    steps = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        losses = []
        for i in order:
            loss, grads = loss_and_grad(model, *train_inputs[i], train_refs[i], with_sft=args.with_sft)
            optimizer.update(model, grads)
            mx.eval(model.trainable_parameters(), optimizer.state, loss)
            losses.append(loss.item())
        steps.extend(losses)
        objective = "DPO+SFT" if args.with_sft else "DPO"
        print(f"Epoch {epoch} | mean train {objective} loss {mean(losses):.4f}")
    model.eval()
    after = assess(model, tok, valid, valid_inputs, valid_refs)
    print(f"After DPO  | rank {after['rank_wins']}/{len(valid)} | correct {after['strict_correct']}/{len(valid)}")
    report = {"beta": BETA, "learning_rate": LEARNING_RATE, "seed": seed, "epochs": args.epochs,
              "balance_four": args.balance_four, "sft_weight": int(args.with_sft),
              "train_prompts": [r["prompt"][-1]["content"] for r in train], "step_losses": steps,
              "before": before, "after": after}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((SFT / "adapter_config.json").read_text())
    config = {k: config[k] for k in ("model", "fine_tune_type", "num_layers", "lora_parameters")}
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    weights = out / "adapters.tmp.safetensors"
    mx.save_safetensors(str(weights), dict(tree_flatten(model.trainable_parameters())))
    weights.replace(out / "adapters.safetensors")
    if args.balance_four:
        (out / "train_pairs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train))
    (out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(out / "metrics.json")


if __name__ == "__main__":
    main()
