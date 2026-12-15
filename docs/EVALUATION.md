# Evaluation

[Environment](../README.md#environment) · [Checkpoints](../README.md#inference) · [Download script](../eval/download.sh) (requires `hf`, `curl`, `tar` and `unzip`)

For the paper settings, keep the default [frame counts](TRAINING.md#frame-sampling). Choose the 4B or 8B checkpoint for single-GPU evaluation.

```bash
MODEL=VCLab-PolyU/StreamDuo-4B  # or VCLab-PolyU/StreamDuo-8B, results/streamduo-4b/merged
```

## OVO-Bench

[Official instructions](https://github.com/JoeLeelyf/OVO-Bench) · [Annotations](https://github.com/JoeLeelyf/OVO-Bench/blob/c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json) · [Video archives](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench/tree/fec29e3385747b5642d995370143ba92d2819bd2)

**1,468 questions** · 153 GB of archives plus extraction space.

```bash
bash eval/download.sh ovo
OVO=data/ovo_bench
./run.sh eval --benchmark ovo --data "$OVO/ovo_bench_new.json" \
  --video-root "$OVO/chunked_videos" --validate-only
./run.sh eval --benchmark ovo --data "$OVO/ovo_bench_new.json" \
  --video-root "$OVO/chunked_videos" --model "$MODEL" --output "results/$(basename "$MODEL")/ovo.jsonl"
```

| Track | Tasks | Questions |
| --- | --- | ---: |
| Backward Tracing | EPM, ASI, HLD | 631 |
| Real-Time Visual Perception | OCR, ACR, ATR, STU, FPD, OJR | 837 |

Table 1 reports `ovo_avg`, the mean of the two track scores.

## StreamingBench

[Official instructions](https://github.com/THUNLP-MT/StreamingBench) · [Annotations](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/questions_real.json) · [Video archives](https://huggingface.co/datasets/mjuicem/StreamingBench/tree/48872fa707124474ce4c5172ddc58efb8bc88058)

**2,498 Real-Time Visual Understanding questions** · 132 GB of archives plus extraction space.

```bash
bash eval/download.sh streamingbench
SB=data/streamingbench
./run.sh eval --benchmark streamingbench --data "$SB/questions_real.json" \
  --video-root "$SB/videos" --validate-only
./run.sh eval --benchmark streamingbench --data "$SB/questions_real.json" \
  --video-root "$SB/videos" --model "$MODEL" --output "results/$(basename "$MODEL")/streamingbench.jsonl"
```

Table 2 uses `accuracy` on the [VST split](https://github.com/1ranGuan/VST/blob/4a881b5bf0ed44904548da6ae5133273aa0c3f5b/eval/eval_data/anno/eval/StreamingBench/json/real_time_visual_understanding.json). The [loader](../eval/benchmark_data.py) skips two unmatched questions and corrects one timestamp.

## Multi-GPU evaluation

Select GPU IDs (e.g. `0,2`) or keep your scheduler’s setting. Each visible GPU loads a full model.

### StreamDuo-4B

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NPROC_PER_NODE=gpu ./run.sh eval --benchmark ovo --model VCLab-PolyU/StreamDuo-4B \
  --data data/ovo_bench/ovo_bench_new.json --video-root data/ovo_bench/chunked_videos \
  --output results/4B/ovo.jsonl

NPROC_PER_NODE=gpu ./run.sh eval --benchmark streamingbench --model VCLab-PolyU/StreamDuo-4B \
  --data data/streamingbench/questions_real.json --video-root data/streamingbench/videos \
  --output results/4B/streamingbench.jsonl
```

### StreamDuo-8B

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NPROC_PER_NODE=gpu ./run.sh eval --benchmark ovo --model VCLab-PolyU/StreamDuo-8B \
  --data data/ovo_bench/ovo_bench_new.json --video-root data/ovo_bench/chunked_videos \
  --output results/8B/ovo.jsonl

NPROC_PER_NODE=gpu ./run.sh eval --benchmark streamingbench --model VCLab-PolyU/StreamDuo-8B \
  --data data/streamingbench/questions_real.json --video-root data/streamingbench/videos \
  --output results/8B/streamingbench.jsonl
```
