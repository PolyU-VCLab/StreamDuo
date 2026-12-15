"""Build a training split from normalized candidates and three independent verifier answers."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from streamduo.training_data import ROUTES, candidate_row, read_records, training_file


def evidence(prediction, labels, gold):
    if prediction.get("rejected"):
        return None
    answers = [prediction[key] for key in ("H", "R", "C")]
    if any(answer not in labels for answer in answers):
        raise ValueError(f"{prediction['sample_id']}: unexpected answer label")
    return "".join("1" if answer == gold else "0" for answer in answers)


def build(sources, predictions, out):
    lookup = {}
    if predictions:
        for path in predictions:
            for record in read_records(path):
                key = record["sample_id"]
                if key in lookup:
                    raise ValueError(f"Duplicate prediction: {key}")
                lookup[key] = record
    counts, seen = Counter(), set()
    for source in sources:
        for record in read_records(training_file(source)):
            row = candidate_row(record, Path("."))
            key = row.sample_id
            if key in seen:
                raise ValueError(f"Duplicate candidate: {key}")
            seen.add(key)
            if predictions:
                if key not in lookup:
                    raise ValueError(f"Missing prediction: {key}")
                prediction = lookup.pop(key)
                bits = evidence(prediction, row.labels, record["gold_answer"])
                record.pop("frame_window", None)
                if "frame_window" in prediction:
                    record["frame_window"] = prediction["frame_window"]
            else:
                bits = record["evidence_pattern"]
                if not isinstance(bits, str) or not re.fullmatch("[01]{3}", bits):
                    raise ValueError(f"Invalid evidence pattern: {key}")
            if bits not in ROUTES:
                counts["discarded"] += 1
                continue
            record.update(evidence_pattern=bits, route=ROUTES[bits])
            counts[ROUTES[bits]] += 1
            print(json.dumps(record, ensure_ascii=False), file=out)
    if lookup or not seen:
        raise ValueError("Unmatched predictions or empty input")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predictions", type=Path, nargs="+")
    mode.add_argument("--from-patterns", action="store_true", help="Replay stored evidence bits")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".jsonl":
        parser.error("Choose a new .jsonl output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        stage = Path(directory) / "train.jsonl"
        with stage.open("x", encoding="utf-8") as out:
            counts = build(args.data, args.predictions, out)
        stage.rename(args.output)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
