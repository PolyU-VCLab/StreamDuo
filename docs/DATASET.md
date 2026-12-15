# StreamDuo 56K

[Hugging Face dataset](https://huggingface.co/datasets/VCLab-PolyU/StreamDuo-56K) · [Download annotations](../README.md#download-and-prepare-data) · [Training](TRAINING.md)

The `train` split has one Parquet shard (9.58 MB) with **56,081 questions** and **43,375 distinct media paths**. It stores prompts, answers, observation windows and teacher assignments. Videos are a separate download.

## Teacher assignment

Qwen3-VL-235B answers each question using captions (H), recent frames (R), then both. Each bit is 1 for a correct answer and 0 otherwise.

| Pattern (H, R, combined) | Route | Teacher input | Questions |
| --- | --- | --- | ---: |
| `101` | H | Caption memory | 9,813 |
| `011` | R | Recent frames | 28,244 |
| `111` | Both | Two separate views with equal loss weights | 18,024 |

The combined check filters questions. Each `Both` question appears once and contributes the average of the two teacher losses.

## Fields

| Fields | Interpretation |
| --- | --- |
| `sample_id` | Unique key for joining prepared inputs. |
| `source_dataset`, `source_kind` | Origin of the question (`qa`) or clip (`media`). |
| `video_id`, `video_path` | Match media by path. One video ID can span several clips. |
| `prompt`, `choices`, `gold_answer`, `answer_type` | Original prompt, ordered label/text pairs, reference letter and question format. |
| `option_note` | Six prompts repeat options, including two conflicting lists with null choice text. Preserve the original prompt and gold letter. |
| `route`, `evidence_pattern` | Teacher assignment and three correctness bits. |
| `observation_policy`, `observation_ranges` | Clock and half-open intervals. Missing ranges mean the full prefix. |
| `observation_cutoff_seconds`, `observation_cutoff_frame`, `duration_seconds` | Exclusive end on the applicable clock and annotation duration where available. |
| `source_frame_files` | Original ordered filenames for the eight OVIS windows. |

## Obtain the media

Run `./run.sh prepare` from the repository root. [The preparation script](../streamduo/prepare_data.py) downloads the pinned annotations and index, checks their SHA-256 hashes and estimates video transfer size.

### Try a small download

```bash
# Download and verify a small sample (about 33 MB).
./run.sh download --index data/streamduo --video-root data/media --source VST --group CLEVRER --fetch
./run.sh download --index data/streamduo --video-root data/media --source VST --group CLEVRER --verify
```

For one video, replace the source and group with `--source Molmo2-VideoCapQA --video-id MC_NS7lmK44`.

### Prepare the full split

| Access method | Unique paths | Collections |
| --- | ---: | --- |
| Individual files or byte ranges | 25,805 | AVA, COIN, Molmo2-Cap, Molmo2-VideoCapQA, NExT-QA, Perception Test, Shot2Story, STAR, VST |
| Archive extraction | 17,288 | LLaVA-Video-178K, LongVideo-Reason, ThinkStream |
| Local import | 282 | [Ego4D](https://ego4d-data.org/docs/start-here/) and [OVIS](https://competitions.codalab.org/competitions/36203) |

A full download can transfer **about 2.37 TB**. Some ThinkStream clips require [Tarsier2 access](https://huggingface.co/datasets/omni-research/Tarsier2-Recap-585K). Rerun to resume.

```bash
./run.sh download --index data/streamduo --video-root data/media --all --cache-dir data/archives
./run.sh download --index data/streamduo --video-root data/media --source Ego4D --source-root /path/to/ego4d
./run.sh download --index data/streamduo --video-root data/media --source OVIS --source-root /path/to/ovis
./run.sh download --index data/streamduo --video-root data/media --verify --report data/missing.jsonl
```

Check the media layout before training.

```bash
./run.sh train --data data/streamduo --video-root data/media --check-media
```

- **Ego4D** requires authorized video files or aligned frame directories. Keep the originals available because the importer creates symlinks.
- **OVIS** requires the parent directory of the sequences in `source_frame_files`. The importer copies frames in annotation order.

## Prepare the observations

For local imports, match the original clip boundaries and timestamps at `data/media/<video_path>`. The `--check-media` flag checks paths and file presence only.

- **55,174 timed prefixes** use seconds. Keep only the listed ranges before the cutoff. For timed frame directories, use timestamps such as `00001_25.jpg` for 1.25 seconds.
- **899 full videos** use the entire clip on its annotated timeline.
- **8 ordinal windows** use frame positions. Place the files in `source_frame_files` order under the row’s directory, with zero-based integer stems such as `0.png`, `1.png` and `2.png`.

## Build a routed split

For new data, exclude held-out videos. Save one question per line in `data/candidates.jsonl` with a unique ID, original choices, label and observation cutoff.

```json
{"sample_id":"clip-01-q1","source_dataset":"Example","source_kind":"qa","video_id":"clip-01","video_path":"clip-01.mp4","prompt":"What was on the table? A. Cup B. Book","choices":[{"label":"A","text":"Cup"},{"label":"B","text":"Book"}],"gold_answer":"A","observation_policy":"timed_prefix","observation_cutoff_seconds":12.0}
```

```bash
./run.sh route --data data/candidates.jsonl --video-root data/media \
  --history-frames 16 --recent-frames 4 \
  --model Qwen/Qwen3-VL-235B-A22B-Instruct --output data/verifier.jsonl
./run.sh build --data data/candidates.jsonl --predictions data/verifier.jsonl \
  --output data/routed.jsonl
```

Set the [frame counts](TRAINING.md#frame-sampling) in `route`. The builder joins predictions by `sample_id` and preserves `frame_window`. Changing the training window keeps the stored assignments. To recompute them, rerun `route` and `build` on the candidate data.

For the example above, `H=A, R=B, C=A` gives `101` and selects the History teacher.

<details>
<summary>Rebuild the released assignments without videos or a verifier</summary>

```bash
./run.sh build --data data/streamduo --from-patterns --output data/rebuilt.jsonl
```

This replays stored decisions for retained questions only. It cannot recover discarded candidates.

</details>

## Attribution and use

Credit the original providers and follow their terms. The annotations include original scene text. Review sensitive content and redistribution permissions before sharing any material.
