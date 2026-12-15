"""Adapters for the benchmark releases linked in the README."""
import json
import math
from pathlib import Path
import re
from statistics import mean

from streamduo.demo import FrameWindow, split

BACKWARD = ("EPM", "ASI", "HLD")
REALTIME = ("OCR", "ACR", "ATR", "STU", "FPD", "OJR")


def ovo_rows(records):
    for record in records:
        task = record["task"]
        if task not in BACKWARD + REALTIME:
            continue
        options = record["options"]
        gt = record["gt"]
        if type(gt) is not int or not 0 <= gt < len(options):
            raise ValueError(f"Invalid option index for OVO-Bench clip {record['id']}")
        letters = "; ".join(f"{chr(65 + i)}. {text}" for i, text in enumerate(options))
        yield dict(sample_id=f"ovo:{task}:{record['id']}", group=task,
                   video_path=f"{record['id']}.mp4", at=record["realtime"],
                   question=f"{record['question']}\nOptions: {letters};\nOnly give the best option's letter directly.",
                   gold_answer=chr(65 + gt))


def streaming_rows(records, root):
    """Use the 2,498 queries shared with the released VST evaluation split."""
    entries = {entry.name for entry in root.iterdir()}
    for i, record in enumerate(records):
        video = Path(record["video_path"]).name
        match = re.fullmatch(r"(sample_\d+)_real\.mp4", video)
        if not match:
            raise ValueError(f"Unexpected StreamingBench filename: {video}")
        # Accept both the original ZIP layout and the upstream renamed videos.
        original = Path(match[1]) / "video.mp4"
        path = original if match[1] in entries and (root / original).is_file() else Path(video)
        for j, q in enumerate(record["questions"]):
            stamp = q["time_stamp"]
            if video == "sample_332_real.mp4" and stamp in {"0:05:29", "0:08:20"}:
                continue
            if video == "sample_132_real.mp4" and stamp == "00:12450":
                # The matching VST annotation gives the corrected cutoff.
                at = 765
            else:
                parts = [int(x) for x in stamp.split(":")]
                if len(parts) not in (2, 3) or any(n < 0 for n in parts) or max(parts[-2:]) >= 60:
                    raise ValueError(f"Invalid timestamp for {video}: {stamp}")
                at = sum(n * 60**power for power, n in enumerate(reversed(parts)))
            options = "\n".join(q["options"])
            yield dict(sample_id=f"streaming:{i}:{j}", group=q["task_type"],
                       video_path=str(path), at=at, gold_answer=q["answer"],
                       question=("You are an advanced video question-answering AI assistant. "
                                      "You have been provided with some frames from the video and a "
                                      "multiple-choice question. Your task is to analyze the video and "
                                      "provide the best answer.\n\n"
                                      f"Question: {q['question']}\n\nOptions:\n{options}\n\n"
                                      "Only give the best option's letter (A, B, C, or D) directly."))


def benchmark_rows(name, annotations, root):
    records = json.loads(annotations.read_text(encoding="utf-8"))
    if name == "ovo":
        rows, expected = list(ovo_rows(records)), 1468
        if {row["group"] for row in rows} != set(BACKWARD + REALTIME):
            raise ValueError("Expected all nine Backward and Real-Time tasks")
    elif name == "streamingbench":
        rows, expected = list(streaming_rows(records, root)), 2498
    else:
        raise ValueError(f"Unknown benchmark: {name}")
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} {name} questions, got {len(rows)}. Check the annotation revision.")
    return rows


def ovo_scores(groups):
    backward = mean(groups[t] for t in BACKWARD)
    realtime = mean(groups[t] for t in REALTIME)
    return dict(backward=backward, realtime=realtime, ovo_avg=(backward + realtime) / 2)


def benchmark_frames(video, cutoff, benchmark, window=FrameWindow()):
    """Split the observed prefix on the Qwen sampling grid."""
    import decord
    import torch
    from PIL import Image
    from qwen_vl_utils.vision_process import calculate_video_frame_range, smart_nframes, smart_resize
    from torchvision.transforms.functional import InterpolationMode, resize

    reader = decord.VideoReader(str(video), num_threads=2)
    fps = reader.get_avg_fps()
    request = {"fps": 1.0}
    # OVO supplies clips already trimmed to the question's enclosing second.
    if benchmark == "streamingbench":
        request.update(video_start=0., video_end=cutoff)
    start, end, total = calculate_video_frame_range(request, len(reader), fps)
    limit = math.ceil(cutoff) if benchmark == "ovo" else cutoff
    if end / fps > limit + 1e-7:
        raise ValueError(f"Incorrectly trimmed benchmark video: {video.name}")
    count = smart_nframes(request, total, fps)
    clips, recent = split(count, window)
    positions = [i for clip in clips for i in clip] + recent
    indices = torch.linspace(start, end, count).round().long()[positions].tolist()
    pixels = torch.from_numpy(reader.get_batch(indices).asnumpy()).permute(0, 3, 1, 2)

    # Match the full prefix's token budget even though we only decode selected frames.
    factor = 14 * 2
    minimum = 128 * factor**2
    maximum = min(768 * factor**2, 128000 * factor**2 * .9 * 2 / count)
    size = smart_resize(*pixels.shape[-2:], factor=factor, min_pixels=minimum,
                        max_pixels=max(maximum, int(minimum * 1.05)))
    pixels = resize(pixels, size, interpolation=InterpolationMode.BICUBIC, antialias=True)
    images = {i: Image.fromarray(frame.numpy()) for i, frame in zip(positions, pixels.permute(0, 2, 3, 1))}
    return clips, recent, images
