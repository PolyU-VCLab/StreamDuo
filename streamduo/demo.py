"""Answer a video question using a complete checkpoint or a base model with a reader LoRA."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

WRITER = (
    "Describe only directly visible historical facts from these frames in one short sentence. "
    "Focus on concrete actions, object locations, object states, and temporal events. "
    "Do not answer any question. Do not mention option letters, choices, yes/no, or counts "
    "unless they are visually explicit. Do not guess, infer hidden facts, or state a final conclusion."
)


def valid_caption(text):
    """Match the experiment's filter before deduplicating caption memory."""
    if not text or re.match(r"^[A-D](?:[.)](?:$|\s)|$)", text):
        return False
    banned = ("option ", "answer is ", "confirmed by multiple observations",
              "not visible in any of the provided frames", "there is enough information")
    return not re.search(r"\b(?:yes|no)\b", text.lower()) and not any(x in text.lower() for x in banned)


def caption_history(clips, images, generate):
    captions = []
    seen = set()
    for clip in clips:
        caption = " ".join(generate([images[index] for index in clip], WRITER).split())
        caption = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", caption).strip()
        key = caption.lower()
        if key in seen or not valid_caption(caption):
            continue
        captions.append(caption)
        seen.add(key)
    return captions


def reader_prompt(question, captions):
    if not captions:
        return question
    memory = "\n".join(f"- {caption}" for caption in captions)
    return (
        "Use the recent observations as the primary evidence.\n"
        "Use the historical memory only as supporting context.\n"
        "If the recent observations conflict with the memory, trust the recent observations.\n\n"
        f"Historical memory:\n{memory}\n\n{question}"
    )


def generate_from_frames(model, processor, frames, prompt):
    content = [{"type": "image", "image": frame} for frame in frames]
    content.append({"type": "text", "text": prompt})
    batch = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors="pt",
    ).to(model.device)
    tokens = model.generate(**batch, do_sample=False, max_new_tokens=256)
    return processor.decode(tokens[0, batch.input_ids.shape[1]:], skip_special_tokens=True).strip()


@dataclass(frozen=True)
class FrameWindow:
    history_frames: int = 16
    recent_frames: int = 4

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.history_frames, self.recent_frames)):
            raise ValueError("Frame counts must be positive integers")

    @classmethod
    def from_args(cls, args, parser):
        try:
            return cls(args.history_frames, args.recent_frames)
        except ValueError as error:
            parser.error(str(error))


def window_arguments(parser):
    parser.add_argument("--history-frames", type=int, default=FrameWindow.history_frames,
                        help="Maximum earlier frames sampled uniformly (default: %(default)s)")
    parser.add_argument("--recent-frames", type=int, default=FrameWindow.recent_frames,
                        help="Latest frames reserved for the reader (default: %(default)s)")


def split(n, window=FrameWindow()):
    """Reserve the latest observations, then sample the disjoint history."""
    if n < 1:
        raise ValueError("No observations before the query")
    stop = max(n - window.recent_frames, 0)
    count = min(stop, window.history_frames)
    if count == 1:
        history = [stop - 1]
    else:
        history = [round(i * (stop - 1) / (count - 1)) for i in range(count)]
    # Caption clips stay at four frames regardless of the recent window.
    clips = [history[i:i + 4] for i in range(0, count, 4)]
    return clips, list(range(stop, n))


def video_frames(path, cutoff):
    """Use the last decoded observation at or before each whole second."""
    import av
    with av.open(str(path)) as source:
        previous = origin = None
        second = 0
        for frame in source.decode(video=0):
            if frame.time is None:
                raise ValueError("Missing presentation timestamp")
            if origin is None:
                origin = frame.time
            t = frame.time - origin
            while previous is not None and second < t and second <= cutoff:
                yield previous
                second += 1
            if t > cutoff:
                return
            previous = frame
        if previous is not None and second <= t and second <= cutoff:
            yield previous


def collect(args, window=FrameWindow()):
    from PIL import Image
    if args.video:
        if args.at < 0 or math.isnan(args.at):
            raise ValueError("Invalid cutoff")
        # Two passes bound storage independently of the length of the prefix.
        n = sum(1 for _ in video_frames(args.video, args.at))
        clips, recent = split(n, window)
        needed = set(sum(clips, []) + recent)
        images = {i: frame.to_image() for i, frame in enumerate(video_frames(args.video, args.at))
                  if i in needed}
    else:
        if args.at != math.inf:
            raise ValueError("For ordered stills, pass only observations through the query")
        clips, recent = split(len(args.frames), window)
        images = {}
        for i in sum(clips, []) + recent:
            with Image.open(args.frames[i]) as image:
                images[i] = image.convert("RGB")
    return clips, recent, images


class Reader:
    """Reuse one checkpoint. Only a separate LoRA can be disabled for demo captioning."""

    def __init__(self, model, device, adapter=None, *, benchmark=False):
        self.benchmark = benchmark
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(model)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model, dtype="auto", device_map=device).eval()
        self.adapter = adapter
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter)).eval()

    def generate(self, frames, prompt):
        # The published benchmark prompt inserts a newline after the last image.
        return generate_from_frames(self.model, self.processor, frames,
                                    "\n" + prompt if self.benchmark else prompt)

    def answer(self, clips, recent, images, question):
        from contextlib import nullcontext

        # The archived benchmark runs kept the loaded LoRA active in both calls.
        frozen_writer = self.adapter and not self.benchmark
        with self.model.disable_adapter() if frozen_writer else nullcontext():
            captions = caption_history(clips, images, self.generate)
        frames = [images[i] for i in recent]
        answer = self.generate(frames, reader_prompt(question, captions))
        return dict(clips=clips, recent=recent, captions=captions, answer=answer)


def model_arguments(parser):
    window_arguments(parser)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", default="auto")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--frames", type=Path, nargs="+", help="Chronological stills ending at the query")
    parser.add_argument("--at", type=float, default=math.inf, help="Video cutoff in seconds")
    parser.add_argument("--question", required=True)
    model_arguments(parser)
    args = parser.parse_args()
    observations = collect(args, FrameWindow.from_args(args, parser))
    reader = Reader(args.model, args.device, args.adapter)
    result = reader.answer(*observations, args.question)
    print(json.dumps(dict(question=args.question, **result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
