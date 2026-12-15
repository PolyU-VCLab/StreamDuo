"""Export a StreamDuo LoRA and its original Qwen3-VL base as one checkpoint."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory


def export_checkpoint(model, processor, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.gradient_checkpointing_disable()
    merged = model.eval().merge_and_unload(safe_merge=True)
    with TemporaryDirectory(dir=output.parent, prefix=".merging-") as tmp:
        merged.save_pretrained(tmp, safe_serialization=True, max_shard_size="2GB")
        processor.save_pretrained(tmp)
        Path(tmp).rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Original base model ID or directory")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new checkpoint directory")

    from streamduo.demo import Reader

    reader = Reader(args.model, args.device, args.adapter)
    export_checkpoint(reader.model, reader.processor, args.output)


if __name__ == "__main__":
    main()
