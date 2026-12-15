"""Read routed release rows and prepare causal OPSD video inputs."""

from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from io import BytesIO
import json
import math
from pathlib import Path
import re
import warnings

from streamduo.demo import FrameWindow, split


TRAIN_SHARD = "data/train-00000-of-00001.parquet"
ROUTES = {"101": "H", "011": "R", "111": "Both"}
POLICIES = {"timed_prefix", "full_video", "frame_ordinal_prefix"}


@dataclass(frozen=True)
class TrainingRow:
    sample_id: str
    prompt: str
    labels: tuple[str, ...]
    evidence_pattern: str
    video_path: Path
    policy: str
    cutoff: float | None
    ranges: tuple[tuple[float, float], ...]
    duration: float | None


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def local_path(root, path):
    if not isinstance(path, str) or not path.strip() or "://" in path or "\\" in path:
        raise ValueError("Expected a relative media path with forward slashes")
    relative = Path(path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("Media path must be relative to its local root")
    return root / relative


def release_row(record, video_root):
    sample_id = record["sample_id"]
    pattern = record["evidence_pattern"]
    if pattern not in ROUTES or record["route"] != ROUTES[pattern]:
        raise ValueError(f"{sample_id}: H/R/Both route disagrees with evidence_pattern")
    return candidate_row(record, video_root, pattern)


def candidate_row(record, video_root, pattern=""):
    """Validate question and timing before assigning any teacher."""
    sample_id = record["sample_id"]
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("A nonempty sample_id is required")
    policy = record["observation_policy"]
    cutoff_seconds = record.get("observation_cutoff_seconds")
    cutoff_frame = record.get("observation_cutoff_frame")
    cutoff = cutoff_frame if policy == "frame_ordinal_prefix" else cutoff_seconds
    if policy not in POLICIES:
        raise ValueError(f"{sample_id}: unknown observation policy {policy!r}")
    if policy == "full_video" and (cutoff_seconds is not None or cutoff_frame is not None):
        raise ValueError(f"{sample_id}: full-video rows do not declare a cutoff")
    if policy == "timed_prefix" and (not number(cutoff_seconds) or cutoff_seconds <= 0 or cutoff_frame is not None):
        raise ValueError(f"{sample_id}: timed rows need a positive cutoff in seconds")
    if policy == "frame_ordinal_prefix" and (type(cutoff_frame) is not int or cutoff_frame <= 0 or cutoff_seconds is not None):
        raise ValueError(f"{sample_id}: ordinal rows need a positive exclusive frame cutoff")
    duration = record.get("duration_seconds")
    if duration is not None and (not number(duration) or duration <= 0):
        raise ValueError(f"{sample_id}: invalid annotation duration")
    ranges = tuple(tuple(pair) for pair in (record.get("observation_ranges") or ()))
    if any(len(pair) != 2 for pair in ranges):
        raise ValueError(f"{sample_id}: each observation range needs two endpoints")
    last = -math.inf
    for start, end in ranges:
        if not number(start) or not number(end) or not 0 <= start < end or start < last:
            raise ValueError(f"{sample_id}: observation ranges must be ordered and disjoint")
        if policy == "frame_ordinal_prefix" and not (start == int(start) and end == int(end)):
            raise ValueError(f"{sample_id}: ordinal ranges require integer endpoints")
        last = end

    if policy == "timed_prefix" and duration is not None and cutoff > duration:
        raise ValueError(f"{sample_id}: cutoff exceeds annotation duration")
    if ranges and cutoff is not None and ranges[0][0] >= cutoff:
        raise ValueError(f"{sample_id}: no observation range before the cutoff")

    prompt = record["prompt"].replace("\\n", "\n")
    if not prompt.strip():
        raise ValueError(f"{sample_id}: original training prompt is empty")
    choices = record["choices"]
    choice_labels = [choice["label"] for choice in choices] if choices and isinstance(choices[0], dict) else []
    if record.get("answer_type") == "yes/no" or [label.lower() for label in choice_labels] == ["yes", "no"]:
        labels = ("Yes", "No")
    elif choice_labels:
        labels = tuple(choice_labels)
    else:
        options = set(re.findall(r"(?<![A-Za-z0-9])([A-Z])[.)]\s+", prompt))
        labels = tuple(chr(ord("A") + index) for index in range(len(options)))
        if set(labels) != options:
            raise ValueError(f"{sample_id}: options in the original prompt are not a contiguous A–Z sequence")
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError(f"{sample_id}: missing or duplicate answer labels")
    if record.get("gold_answer") not in labels:
        raise ValueError(f"{sample_id}: reference answer is outside the source option labels")
    return TrainingRow(sample_id, prompt, labels, pattern, local_path(video_root, record["video_path"]),
                       policy, cutoff, ranges, duration)


def read_records(path):
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as error:
            raise ValueError("Install pyarrow for Parquet or use the JSONL export") from error
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=2048):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8") as source:
            yield from (json.loads(line) for line in source if line.strip())


def training_file(path):
    """Accept the prepared StreamDuo directory or an explicit JSONL/Parquet file."""
    if path.is_dir():
        path = path / TRAIN_SHARD
    if not path.is_file():
        raise FileNotFoundError(f"Missing training data: {path}. Run ./run.sh prepare or pass a training file.")
    return path


def read_rows(path, video_root, window=FrameWindow()):
    rows = []
    expected = asdict(window)
    mismatches = 0
    for record in read_records(path):
        rows.append(release_row(record, video_root))
        if "frame_window" in record and record["frame_window"] != expected:
            mismatches += 1
    if mismatches:
        warnings.warn(f"{mismatches} rows were routed with different frame counts. "
                      "Training keeps the stored assignments. Rerun route and build to change them.")
    if not rows or len({row.sample_id for row in rows}) != len(rows):
        raise ValueError("Provide nonempty training rows with unique sample IDs")
    return rows


def video_timestamps(path):
    import av

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        times = []
        for frame in video.decode(stream):
            if frame.time is None:
                raise ValueError(f"Missing presentation timestamp: {path}")
            times.append(frame.time)
        if not times or any(a > b for a, b in zip(times, times[1:])):
            raise ValueError(f"Missing or nonmonotonic video frames: {path}")
        length = times[-1] - times[0] + float((frame.duration or 0) * frame.time_base)
        if stream.duration is not None:
            length = max(length, float(stream.duration * stream.time_base))
        return [time - times[0] for time in times], max(length, math.nextafter(times[-1] - times[0], math.inf))


def timed_indices(times, cutoff, ranges, window=FrameWindow()):
    """Select the last observed frame per integer second within each allowed interval."""
    sampled, observed = [], []
    for start, end in ranges or ((0, cutoff),):
        end = min(end, cutoff)
        if end <= start:
            continue
        first = bisect_left(times, start)
        last = bisect_left(times, end, lo=first)
        observed.extend(range(first, last))
        for second in range(math.ceil(start), math.ceil(end)):
            index = bisect_right(times, second, lo=first, hi=last) - 1
            if index >= first and (not sampled or sampled[-1] != index):
                sampled.append(index)
    # Keep at least one historical observation when a short prefix has enough native frames.
    minimum = window.recent_frames + 1
    if len(sampled) < minimum <= len(observed):
        return [observed[round(i * (len(observed) - 1) / (minimum - 1))] for i in range(minimum)]
    return sampled or observed


def video_images(row, window=FrameWindow()):
    import av
    from PIL import Image

    if row.video_path.is_dir():
        files = [file for file in row.video_path.iterdir() if file.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if row.policy == "frame_ordinal_prefix":
            indexed = sorted((int(file.stem), file) for file in files)
            if any(index != pos for pos, (index, _) in enumerate(indexed)):
                raise ValueError(f"{row.sample_id}: frame ordinals must start at zero without gaps")
        elif row.policy == "timed_prefix":
            indexed = []
            for file in files:
                clock = file.stem.replace("_", ".")
                if not re.fullmatch(r"\d+(?:\.\d+)?", clock):
                    raise ValueError(f"{row.sample_id}: frame filenames must encode seconds")
                indexed.append((float(clock), file))
            indexed.sort()
        else:
            raise ValueError(f"{row.sample_id}: full-video policy requires a video file")
        if len({index for index, _ in indexed}) != len(indexed):
            raise ValueError(f"{row.sample_id}: duplicate source frame times")
        if row.policy == "frame_ordinal_prefix":
            filenames = [file for index, file in indexed if index < row.cutoff and
                         (not row.ranges or any(start <= index < end for start, end in row.ranges))]
        else:
            selection = timed_indices([time for time, _ in indexed], row.cutoff, row.ranges, window)
            filenames = [indexed[index][1] for index in selection]
        clips, recent = split(len(filenames), window)
        images = {}
        for position in [item for clip in clips for item in clip] + recent:
            with Image.open(filenames[position]) as image:
                images[position] = image.convert("RGB")
        return clips, recent, images
    if row.policy == "frame_ordinal_prefix":
        raise ValueError(f"{row.sample_id}: ordinal policy requires a directory of ordered frames")

    times, length = video_timestamps(row.video_path)
    if row.policy == "full_video" and row.duration is not None:
        # VST's retimed media is sampled in its original annotation timeline.
        times = [time * row.duration / length for time in times]
        length = row.duration
    indices = timed_indices(times, row.cutoff if row.cutoff is not None else length, row.ranges, window)
    clips, recent = split(len(indices), window)
    wanted = {indices[pos]: pos for clip in [*clips, recent] for pos in clip}
    images = {}
    with av.open(str(row.video_path)) as video:
        for index, frame in enumerate(video.decode(video=0)):
            if index in wanted:
                images[wanted[index]] = frame.to_image()
            if len(images) == len(wanted):
                break
    if len(images) != len(wanted):
        raise ValueError(f"{row.sample_id}: selected frames could not be decoded")
    return clips, recent, images


def jpeg_view(image, quality):
    from PIL import Image

    image = image.convert("RGB")
    image.thumbnail((384, 384))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return Image.open(buffer).convert("RGB")
