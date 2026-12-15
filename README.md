<h1 align="center">StreamDuo</h1>
<p align="center"><b>Harmonizing Past and Present<br>Streaming Video Understanding via Complementary On-Policy Self-Distillation</b></p>
<p align="center">
  Junwei Chen<sup>1,2†</sup> · Jinrui Zhang<sup>1,2†</sup> · Zhiyuan Qi<sup>1,2</sup> · Lei Zhang<sup>1,2★</sup><br>
  <sup>1</sup> The Hong Kong Polytechnic University &nbsp; <sup>2</sup> OPPO Research Institute<br>
  † Equal contribution &nbsp; ★ Corresponding author
</p>
<p align="center">
  <a href="LICENSE"><img src="assets/code-license.svg" alt="Code license MIT"></a>
  <a href="#license"><img src="assets/base-license.svg" alt="Base model license Apache 2.0"></a>
  <a href="#environment"><img src="assets/python.svg" alt="Python 3.12"></a>
</p>
<p align="center">
  <a href="https://polyu-vclab.github.io/StreamDuo-page/"><img src="assets/project.svg" alt="" width="18" height="18"> <b>Project Page</b></a> ·
  <a href="https://polyu-vclab.github.io/StreamDuo-page/?demo=finals#demo"><b>▶ Demo</b></a> ·
  <a href="#code"><img src="assets/github.svg" width="18" height="18" alt=""> <b>Code</b></a> ·
  <a href="https://huggingface.co/VCLab-PolyU/StreamDuo-4B"><img src="assets/huggingface.svg" width="19" height="18" alt=""> <b>4B Model</b></a> ·
  <a href="https://huggingface.co/VCLab-PolyU/StreamDuo-8B"><img src="assets/huggingface.svg" width="19" height="18" alt=""> <b>8B Model</b></a> ·
  <a href="https://huggingface.co/datasets/VCLab-PolyU/StreamDuo-56K"><img src="assets/huggingface.svg" width="19" height="18" alt=""> <b>StreamDuo 56K</b></a>
</p>
<p align="center">
  <a href="#motivation">Motivation</a> ·
  <a href="#method">Method</a> ·
  <a href="#models">Models</a> ·
  <a href="#results">Results</a> ·
  <a href="#environment">Environment</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#download-and-prepare-data">Data</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a>
</p>

**StreamDuo** pairs caption memory of past events with recent frames for streaming video understanding. Its **self-improvement** method trains one reader using two views of the same frozen backbone, one for the past and one for the present.

<p align="center"><b>Stephen Curry · 2022 NBA Finals · Game 6</b></p>

**What name was printed above number 11 on the blue jersey near the seated player, and what are the players in blue doing now?**

https://github.com/user-attachments/assets/41442117-0179-4c21-b9d1-909ff9fdd783

<details>
<summary><b>Compare the two recorded answers</b></summary>

Training-free StreamDuo with Qwen3-VL-8B-Instruct. The video shows caption excerpts.

**Recent frames only**

> The name "JAMES" was printed above number 11, and the players in blue are celebrating their championship victory.

**Caption memory + recent frames**

> The name "THOMPSON" was printed above number 11 on the blue jersey, and the players in blue are celebrating their victory by huddling together and being surrounded by reporters and cameras.

</details>

[Watch the second demo](https://polyu-vclab.github.io/StreamDuo-page/?demo=pilot#demo) · [Try your own video](#inference) · [Broadcast source · CCTV Sports](https://sports.cctv.com/2022/06/17/VIDEjRpxlglq9HJMi3DeR6E7220617.shtml)

## Motivation

**Can a model remember the past without losing sight of the present?** SimpleStream found that more visual history can improve recall but hurt real-time perception. On OVO-Bench, we kept the same four recent frames and varied how Qwen3-VL-8B saw the past.

![Answer margins, linear probes and attention on recent frames from the paper](assets/Fig1.png)

- **Answer margins.** Uniform, CLIP-selected and object-masked histories widened the margin for past events but narrowed it for current details. Captions widened both.
- **Linear probes.** Probes improved recall more with uniform or CLIP-selected frames than with captions, suggesting the reader underused visual history.
- **Attention.** Caption memory increased attention to recent frames and reduced attention entropy across their patches.

## Method

![StreamDuo inference and Duo Supervision from the paper](assets/Fig2-ab.png)

**Online answering.** By default, StreamDuo keeps the four most recent frames and samples up to 16 earlier frames uniformly. The writer captions each historical clip independently, without seeing the question. The reader answers from the ordered captions and recent frames.

**Duo Supervision.** The student sees raw historical and recent frames together. A frozen History teacher sees only captions, and a frozen Realtime teacher sees only recent frames. All three receive the same question. The student learns from one or both teachers through [on-policy self-distillation](docs/TRAINING.md).

## StreamDuo 56K

<p align="center">
  <img src="assets/Fig2-c.png" width="42%" alt="Dataset composition by question type and teacher assignment">
  <img src="assets/Fig2-d.png" width="55%" alt="Evidence-based routing using three verifier checks">
</p>

We retain questions that Qwen3-VL-235B answers correctly with both inputs together and with at least one input alone. The successful individual views determine the [teacher assignments](docs/DATASET.md#teacher-assignment) for all **56,081 questions**.

[Hugging Face](https://huggingface.co/datasets/VCLab-PolyU/StreamDuo-56K) · [Media guide](docs/DATASET.md) · [Download and prepare data](#download-and-prepare-data)

## Results

### Table 1. OVO-Bench

The overall score averages the Real-Time Visual Perception and Backward Tracing track means.

![Table 1. Full OVO-Bench results by task. StreamDuo-4B scores 72.65% and StreamDuo-8B scores 74.51%.](assets/Table1.png)

### Table 2. StreamingBench

ALL reports accuracy across the 2,498 Real-Time Visual Understanding questions used in the paper.

![Table 2. Full StreamingBench results by task. StreamDuo-4B scores 82.67% and StreamDuo-8B scores 83.31%.](assets/Table2.png)

[Compare results and ablations](https://polyu-vclab.github.io/StreamDuo-page/#results) · [Explore the caption interventions](https://polyu-vclab.github.io/StreamDuo-page/#case-studies)

## Models

Both BF16 checkpoints include the vision encoder, tokenizer and processor.

| Model | Base model | Weight size | Format |
| --- | --- | ---: | --- |
| [StreamDuo-4B](https://huggingface.co/VCLab-PolyU/StreamDuo-4B) | Qwen3-VL-4B-Instruct | 8.3 GiB | Safetensors |
| [StreamDuo-8B](https://huggingface.co/VCLab-PolyU/StreamDuo-8B) | Qwen3-VL-8B-Instruct | 16.3 GiB | Safetensors |

## Code

| Task | Command | Implementation |
| --- | --- | --- |
| Ask a question about a video | `./run.sh demo` | [Reader and caption memory](streamduo/demo.py) |
| Prepare [StreamDuo 56K](docs/DATASET.md) | `./run.sh download` | [Media downloader](streamduo/download_media.py) |
| Construct a new split | `./run.sh route` then `./run.sh build` | [Verifier](streamduo/teacher_routing.py) · [Split builder](streamduo/build_data.py) |
| [Train and export](docs/TRAINING.md) | `./run.sh train` | [Training loop](streamduo/train_opsd.py) · [Observation windows](streamduo/training_data.py) |
| Merge an existing adapter | `./run.sh merge` | [Checkpoint export](streamduo/merge_lora.py) |
| [Evaluate checkpoints](docs/EVALUATION.md) | `./run.sh eval` | [Benchmark readers and scoring](eval/) |

## Environment

Use Linux x86-64 and Python 3.12. The release pins PyTorch 2.9.0 and Transformers 4.57.0.

```bash
git clone https://github.com/PolyU-VCLab/StreamDuo.git
cd StreamDuo
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
./run.sh --help
```

For a smaller installation, choose [inference](requirements/inference.txt), [training](requirements/train.txt), [evaluation](requirements/eval.txt) or [data](requirements/data.txt) dependencies. Run commands from the repository root. For restricted Hugging Face downloads, run `hf auth login` first.

## Inference

Replace `clip.mp4` with your video.

```bash
SIZE=4B  # 4B or 8B
MODEL="models/StreamDuo-$SIZE"
hf download "VCLab-PolyU/StreamDuo-$SIZE" --local-dir "$MODEL"

./run.sh demo --model "$MODEL" --video clip.mp4 --at 28.5 \
  --question "What did the person put down earlier?"
```

`--at` sets the cutoff in seconds. Omit it for the full video, or use `--frames a.jpg b.jpg c.jpg` for chronological stills. The demo samples at 1 fps and returns `clips`, `recent`, `captions` and `answer` as JSON.

[Frame sampling](docs/TRAINING.md#frame-sampling) defaults to `--history-frames 16 --recent-frames 4` for `demo`, `route`, `train` and `eval`.

## Download and prepare data

Download the annotations and media index, verify the training split and estimate the video download size.

```bash
hf download VCLab-PolyU/StreamDuo-56K --repo-type dataset \
  --revision 0ba8f0f1dfff1b076db82bfee11ebf10f80eef8a --local-dir data/streamduo
TRAIN=data/streamduo/data/train-00000-of-00001.parquet
echo "4edf24ac6013b90f01f68a177374a23e68163b5261b1f0cd30b79e34837452d3  $TRAIN" | sha256sum -c -
./run.sh train --data "$TRAIN" --video-root data/media --validate-only
./run.sh download --data "$TRAIN" --video-root data/media --plan --report data/missing.jsonl
```

Follow the [media guide](docs/DATASET.md#obtain-the-media) to download or import the videos, then verify the full split.

```bash
./run.sh download --data "$TRAIN" --video-root data/media --verify
./run.sh train --data "$TRAIN" --video-root data/media --check-media
```

### Data construction and teacher routing

StreamDuo 56K is already routed. For new data, follow the [routing guide](docs/DATASET.md#build-a-routed-split).

## Training

Choose a GPU count that divides the global batch size of 64. Skip the export if your scheduler sets `CUDA_VISIBLE_DEVICES`.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NPROC_PER_NODE=gpu ./run.sh train \
  --data "$TRAIN" --video-root data/media \
  --model Qwen/Qwen3-VL-4B-Instruct --output results/streamduo-4b \
  --effective-batch 64 --epochs 1 --seed 42
```

Use a new output directory. Training saves the LoRA in `adapter/` and exports a complete model to `merged/`. For local inference, pass `--model results/streamduo-4b/merged`.

[8B training and settings](docs/TRAINING.md) · [Merge an existing adapter](docs/TRAINING.md#complete-checkpoints)

## Evaluation

[Download and validate the benchmarks](docs/EVALUATION.md) before running the commands below.

| Benchmark | Evaluation split | Questions | Paper metric |
| --- | --- | ---: | --- |
| [OVO-Bench](docs/EVALUATION.md#ovo-bench) | Backward Tracing and Real-Time Visual Perception | 1,468 | `ovo_avg` |
| [StreamingBench](docs/EVALUATION.md#streamingbench) | Real-Time Visual Understanding | 2,498 | `accuracy` |

```bash
SIZE=4B  # 4B or 8B
MODEL="models/StreamDuo-$SIZE"
./run.sh eval --benchmark ovo --model "$MODEL" \
  --data data/ovo_bench/ovo_bench_new.json \
  --video-root data/ovo_bench/chunked_videos --output "results/$SIZE/ovo.jsonl"
./run.sh eval --benchmark streamingbench --model "$MODEL" \
  --data data/streamingbench/questions_real.json \
  --video-root data/streamingbench/videos --output "results/$SIZE/streamingbench.jsonl"
```

Scores are saved in `*.metrics.json`. [Multi-GPU evaluation](docs/EVALUATION.md#multi-gpu-evaluation)

## License

- **Code** is licensed under [MIT](LICENSE).
- **Base models** [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) use [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). See the checkpoint notices for [StreamDuo-4B](https://huggingface.co/VCLab-PolyU/StreamDuo-4B/blob/main/NOTICE) and [StreamDuo-8B](https://huggingface.co/VCLab-PolyU/StreamDuo-8B/blob/main/NOTICE) for details of the merged updates.
- **Data and media** retain their respective providers’ terms. The code license does not cover third-party footage, logos or annotations.
