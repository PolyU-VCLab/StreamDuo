"""Evaluate held-out multiple-choice video queries with benchmark-specific scoring."""
import argparse
from dataclasses import asdict
from datetime import timedelta
import os
from collections import Counter
import json
from pathlib import Path
import re
from types import SimpleNamespace

from eval.answer_parsing import extract_mcq_answer
from eval.benchmark_data import benchmark_frames, benchmark_rows, ovo_scores
from streamduo.demo import FrameWindow, Reader, collect, model_arguments
from streamduo.training_data import local_path, number, read_records


def score(answer, gold):
    match = re.fullmatch(r"(?:([A-Z])|\(([A-Z])\))\.?", answer.strip().upper())
    return bool(match and (match[1] or match[2]) == gold)


def checked_rows(rows, root):
    seen = set()
    for row in rows:
        key, group = row["sample_id"], row["group"]
        gold, cutoff = row["gold_answer"], row["at"]
        if (not all(isinstance(v, str) and v.strip() for v in (key, group, row["question"]))
                or key in seen):
            raise ValueError("Require unique IDs, groups and questions")
        if not number(cutoff) or cutoff < 0 or not isinstance(gold, str) or not re.fullmatch("[A-Z]", gold):
            raise ValueError("Expected a nonnegative cutoff and uppercase gold letter")
        seen.add(key)
        video = local_path(root, row["video_path"])
        if not video.is_file():
            raise FileNotFoundError(video)
        yield row, video
    if not seen:
        raise ValueError("Empty evaluation set")


def predict(rows, root, reader, output, benchmark=None, window=FrameWindow()):
    for row, video in checked_rows(rows, root):
        key, group = row["sample_id"], row["group"]
        gold, cutoff = row["gold_answer"], row["at"]
        observations = (benchmark_frames(video, cutoff, benchmark, window) if benchmark
                        else collect(SimpleNamespace(video=video, at=cutoff), window))
        answer = reader.answer(*observations, row["question"])["answer"]
        if benchmark:
            labels = "ABCDE" if benchmark == "ovo" else "ABCD"
            prediction = extract_mcq_answer(answer, labels)
            hit = prediction == gold
        else:
            hit = score(answer, gold)
        result = dict(sample_id=key, group=group, answer=answer, correct=hit)
        if benchmark:
            result.update(prediction=prediction, target=gold)
        print(json.dumps(result), file=output, flush=True)


def metrics(results, benchmark):
    totals, correct = Counter(), Counter()
    for result in results:
        group = result["group"]
        totals[group] += 1
        correct[group] += result["correct"]
    groups = {g: correct[g] / n for g, n in totals.items()}
    count = sum(totals.values())
    metrics = dict(count=count, accuracy=sum(correct.values()) / count, group_accuracy=groups)
    if benchmark == "ovo":
        metrics.update(ovo_scores(groups))
    else:
        metrics["macro_accuracy"] = sum(groups.values()) / len(groups)
    return metrics


def combine(parts, rows, output, benchmark):
    by_id = {}
    for part in parts:
        for result in read_records(part):
            key = result["sample_id"]
            if key in by_id:
                raise ValueError(f"Duplicate prediction: {key}")
            by_id[key] = result
    if len(rows) != len(by_id) or set(by_id) != {row["sample_id"] for row in rows}:
        raise ValueError("Predictions do not match the input IDs")
    results = [by_id[row["sample_id"]] for row in rows]
    scores = metrics(results, benchmark)
    with output.open("x", encoding="utf-8") as stream:
        for result in results:
            print(json.dumps(result), file=stream)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("ovo", "streamingbench"),
                        help="Read official JSON annotations instead of local JSONL or Parquet")
    parser.add_argument("--validate-only", action="store_true", help="Check questions and media paths without inference")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    window = FrameWindow.from_args(args, parser)
    if not args.validate_only and args.output is None:
        parser.error("Provide --output for inference")
    rows = (benchmark_rows(args.benchmark, args.data, args.video_root)
            if args.benchmark else read_records(args.data))
    if args.validate_only:
        counts = Counter(row["group"] for row, _ in checked_rows(rows, args.video_root))
        print(json.dumps(dict(count=sum(counts.values()), tasks=counts), indent=2))
        return
    if args.output.exists():
        parser.error("Choose a new output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if world > len(rows):
        parser.error("Use at most one worker per question")
    if world > 1:
        import torch
        import torch.distributed as dist

        if args.device != "cpu":
            local = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local)
            args.device = f"cuda:{local}"
        dist.init_process_group("gloo", timeout=timedelta(hours=24))
    parts = [args.output.with_name(f"{args.output.name}.part-{i}") for i in range(world)]
    try:
        with parts[rank].open("x", encoding="utf-8") as output:
            reader = Reader(args.model, args.device, args.adapter, benchmark=bool(args.benchmark))
            predict(rows[rank::world], args.video_root, reader, output, args.benchmark, window)
        if world > 1:
            dist.barrier()
        if rank == 0:
            scores = combine(parts, rows, args.output, args.benchmark)
            if window != FrameWindow():
                scores["frame_window"] = asdict(window)
            report = json.dumps(scores, indent=2)
            args.output.with_name(args.output.name + ".metrics.json").write_text(report + "\n", encoding="utf-8")
            print(report)
            for part in parts:
                part.unlink()
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
