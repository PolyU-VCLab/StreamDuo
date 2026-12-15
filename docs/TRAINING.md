# Training

[Set up the environment](../README.md#environment) and [prepare StreamDuo 56K](../README.md#download-and-prepare-data). The trainer updates only the language LoRA. Disabling it lets the frozen Qwen3-VL backbone write captions and provide both teacher views.

| Role | Evidence during training |
| --- | --- |
| Student | Raw historical and recent frames together |
| History teacher | Captions of the historical clips only |
| Realtime teacher | Recent frames only |

At the first answer token, the student minimizes full-vocabulary reverse KL to each [assigned teacher](DATASET.md#teacher-assignment). For `Both`, the trainer averages the two losses. Reference answers are used only for offline routing.

## Frame sampling

| Option | Default | Selection |
| --- | ---: | --- |
| `--history-frames` | 16 | Uniform samples from the earlier observations |
| `--recent-frames` | 4 | Latest observations up to the question time |

Both limits count frames and accept positive integers. Recent frames take priority. The writer captions the remaining historical samples in groups of up to four.

Use the same options for `route`, `train`, `demo` and `eval`. For example, append `--history-frames 8 --recent-frames 2` to each command.

## Train a reader

Select the devices with `CUDA_VISIBLE_DEVICES` or keep your scheduler’s setting. Use a new output directory.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NPROC_PER_NODE=gpu ./run.sh train \
  --data data/streamduo/data/train-00000-of-00001.parquet --video-root data/media \
  --model Qwen/Qwen3-VL-4B-Instruct --output results/streamduo-4b \
  --history-frames 16 --recent-frames 4 \
  --effective-batch 64 --epochs 1 --seed 42
```

For 8B, use `--model Qwen/Qwen3-VL-8B-Instruct --output results/streamduo-8b`.

| Setting | Value |
| --- | --- |
| Language LoRA | Rank 16, alpha 32, dropout 0 |
| Optimizer | AdamW, `--lr 2e-5`, weight decay `0.01` |
| Global batch | 64 examples, split evenly across GPUs |
| One epoch | 877 updates, 17 examples in the final update |

Choose a GPU count that divides 64. The paper used 16 workers and the published row order. Changing the worker count changes the shuffle. Pass `--shared-devices` to record device sharing.

## Prepared observations

To reuse frames and captions, pass `--prepared-views views.jsonl --prepared-root frames/`. Each JSONL or Parquet record needs `sample_id`, `captions` and two ordered lists of relative paths, `historical_frames` and `recent_frames`. Keep the lists disjoint, include at least one recent frame and regenerate prepared inputs when the [sampling settings](#frame-sampling) change.

The paper used cached frames and precomputed teacher targets. This trainer computes targets on demand and has yet to be tested at full scale.

## Complete checkpoints

Reserve disk space for both the base and merged models.

| Path | Contents |
| --- | --- |
| `results/streamduo-4b/adapter/` | LoRA weights and configuration |
| `results/streamduo-4b/merged/` | Standalone model and processor |
| `results/streamduo-4b/training-run.json` | Training settings and data hash |

Use `merged/` directly for [inference](../README.md#inference) or [evaluation](EVALUATION.md). If export stops after saving `adapter/`, merge it with the **original base** on CPU or add `--device cuda:0`.

```bash
./run.sh merge --model Qwen/Qwen3-VL-4B-Instruct \
  --adapter results/streamduo-4b/adapter --output models/StreamDuo-4B-local
```

For a local base, the adapter stores `local-base`. Supply the original directory with `--model`.
