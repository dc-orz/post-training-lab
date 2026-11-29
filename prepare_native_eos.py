"""Prepare a local copy of the chat template for the answer-termination experiment."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    files = ("config.json", "generation_config.json", "model.safetensors",
             "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json")
    source = Path(snapshot_download(
        "Qwen/Qwen2.5-0.5B",
        revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
        local_files_only=True,
        allow_patterns=list(files),
    ))
    destination = Path("models/qwen-base-native-eos")
    destination.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "tokenizer_config.json").read_text())
    original = config["chat_template"]
    old = "message.content + '<|im_end|>'"
    new = "message.content + (eos_token if loop.last and message.role == 'assistant' else '<|im_end|>')"
    if original.count(old) != 1:
        raise ValueError("Unexpected template in the base model snapshot")
    template = original.replace(old, new)

    for name in files:
        item = destination / name
        if item.is_symlink() and item.samefile(source / name):
            continue
        item.symlink_to((source / name).resolve(strict=True))

    # Transformers prefers the standalone template over the one in tokenizer_config.json.
    target = destination / "chat_template.jinja"
    if target.exists() or target.is_symlink():
        if target.is_symlink() or target.read_text() != template:
            raise FileExistsError(f"Unexpected existing template: {target}")
    else:
        with target.open("x") as output:
            output.write(template)
    print(destination)


if __name__ == "__main__":
    main()
