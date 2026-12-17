<h1 align="center">StreamDuo</h1>
<p align="center"><b>Harmonizing Past and Present<br>Streaming Video Understanding via Complementary On-Policy Self-Distillation</b></p>
<p align="center">
  Junwei Chen<sup>1,2†</sup> · Jinrui Zhang<sup>1,2†</sup> · Zhiyuan Qi<sup>1,2</sup> · Lei Zhang<sup>1,2★</sup><br>
  <sup>1</sup> The Hong Kong Polytechnic University &nbsp; <sup>2</sup> OPPO Research Institute<br>
  † Equal contribution &nbsp; ★ Corresponding author
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.26075"><img src="https://img.shields.io/badge/arXiv-2612.26075-B31B1B?style=flat-square" alt="arXiv 2612.26075"></a>
  <a href="LICENSE"><img src="assets/code-license.svg" alt="Code license MIT"></a>
  <a href="#license"><img src="assets/base-license.svg" alt="Base model license Apache 2.0"></a>
  <a href="#environment"><img src="assets/python.svg" alt="Python 3.12"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.26075/leaderboard-badge-link?eval=53340" title="StreamDuo (Qwen3-VL-32B) on OVOBench"><img src="https://paperswithcode.co/api/v1/papers/2612.26075/leaderboard-badge.svg?eval=53340&amp;live=1" alt="Papers with Code: StreamDuo (Qwen3-VL-32B) on OVOBench"></a>
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.26075"><b>Paper</b></a> ·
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
  <a href="#results">Results</a> ·
  <a href="#models">Models</a> ·
  <a href="#environment">Installation</a> ·
  <a href="#inference">Quick Start</a> ·
  <a href="#download-and-prepare-data">Data</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

**StreamDuo** pairs caption memory of past events with recent frames for streaming video understanding. Its **self-improvement** method trains one reader using two views of the same frozen backbone, one for the past and one for the present.

**News · 2026-12-17** &nbsp; The [StreamDuo paper](https://arxiv.org/abs/2612.26075) is now available on arXiv. [Read the PDF](https://arxiv.org/pdf/2612.26075).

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

<a id="environment"></a>

## 🚀 Installation

Linux x86-64 · Python 3.12 · PyTorch 2.9.0 · Transformers 4.57.0

```bash
git clone https://github.com/PolyU-VCLab/StreamDuo.git
cd StreamDuo
python3.12 -m venv .venv
source .venv/bin/activate
```

| Task | Install |
| --- | --- |
| All tasks | `python -m pip install -r requirements.txt` |
| Inference | `python -m pip install -r requirements/inference.txt` |
| Data preparation | `python -m pip install -r requirements/data.txt` |
| Training | `python -m pip install -r requirements/train.txt` |
| Evaluation | `python -m pip install -r requirements/eval.txt` |

For restricted downloads, sign in with `hf auth login`.

<a id="inference"></a>

## ⚡ Quick Start

Ask [StreamDuo-4B](https://huggingface.co/VCLab-PolyU/StreamDuo-4B) a question at 28.5 seconds in your video. The model downloads on first use.

```bash
python -m streamduo.demo --model VCLab-PolyU/StreamDuo-4B \
  --video clip.mp4 --at 28.5 \
  --question "What did the person put down earlier?"
```

The JSON output includes frame indices, captions and the answer. Omit `--at` for the full video. To use [StreamDuo-8B](https://huggingface.co/VCLab-PolyU/StreamDuo-8B), set `--model VCLab-PolyU/StreamDuo-8B`.

<details>
<summary>Download a local checkpoint or use individual frames</summary>

```bash
SIZE=4B  # 4B or 8B
MODEL="models/StreamDuo-$SIZE"
hf download "VCLab-PolyU/StreamDuo-$SIZE" --local-dir "$MODEL"

./run.sh demo --model "$MODEL" --frames a.jpg b.jpg c.jpg \
  --question "What changed between the first and last frames?"
```

</details>

<a id="download-and-prepare-data"></a>

## 📥 Download and Prepare Data

[StreamDuo 56K](https://huggingface.co/datasets/VCLab-PolyU/StreamDuo-56K) contains 56,081 training questions in one 9.58 MB Parquet file. Videos are separate.

**1. Download the annotations and media index.** This also verifies the files and estimates the video transfer size.

```bash
./run.sh prepare
```

**2. Get the videos.** Try the [33 MB example](docs/DATASET.md#try-a-small-download) or fetch all downloadable videos (about **2.37 TB** before cache reuse). Some archives require Tarsier2 access.

```bash
./run.sh download --index data/streamduo --video-root data/media --all --cache-dir data/archives
```

**3. Import [Ego4D and OVIS](docs/DATASET.md#prepare-the-full-split) and verify the full split.** Resolve missing files in `data/missing.jsonl` before training. The checks below do not load a model.

```bash
./run.sh download --index data/streamduo --video-root data/media --verify --report data/missing.jsonl
./run.sh train --data data/streamduo --video-root data/media --check-media
```

<a id="training"></a>

## 🏋️ Training

StreamDuo 56K already includes teacher assignments. For a new collection, follow the [routing guide](docs/DATASET.md#build-a-routed-split).

Training reads local media and loads the base model from Hugging Face or a local path. Choose a GPU count that divides 64. Keep your scheduler’s GPU selection if already set.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NPROC_PER_NODE=gpu ./run.sh train \
  --data data/streamduo --video-root data/media \
  --model Qwen/Qwen3-VL-4B-Instruct --output results/streamduo-4b \
  --effective-batch 64 --epochs 1 --seed 42
```

Use a new output directory. Training saves the LoRA in `adapter/` and the standalone model in `merged/`. For local inference, pass `--model results/streamduo-4b/merged`.

[8B training](docs/TRAINING.md#train-a-reader) · [Frame sampling](docs/TRAINING.md#frame-sampling) · [Merge an existing adapter](docs/TRAINING.md#complete-checkpoints)

<a id="evaluation"></a>

## 📈 Evaluation

[Download and validate the benchmarks](docs/EVALUATION.md) before running the commands below.

| Benchmark | Evaluation split | Questions | Paper metric |
| --- | --- | ---: | --- |
| [OVO-Bench](docs/EVALUATION.md#ovo-bench) | Backward Tracing and Real-Time Visual Perception | 1,468 | `ovo_avg` |
| [StreamingBench](docs/EVALUATION.md#streamingbench) | Real-Time Visual Understanding | 2,498 | `accuracy` |

```bash
SIZE=4B  # 4B or 8B
MODEL="VCLab-PolyU/StreamDuo-$SIZE"
./run.sh eval --benchmark ovo --model "$MODEL" \
  --data data/ovo_bench/ovo_bench_new.json \
  --video-root data/ovo_bench/chunked_videos --output "results/$SIZE/ovo.jsonl"
./run.sh eval --benchmark streamingbench --model "$MODEL" \
  --data data/streamingbench/questions_real.json \
  --video-root data/streamingbench/videos --output "results/$SIZE/streamingbench.jsonl"
```

Scores are saved in `*.metrics.json`. [Multi-GPU evaluation](docs/EVALUATION.md#multi-gpu-evaluation)

<a id="code"></a>

## 📁 Repository Layout

<details>
<summary>Browse the source directories</summary>

```text
StreamDuo/
├── streamduo/
│   ├── demo.py             # Caption memory and video QA
│   ├── prepare_data.py     # Download and verify StreamDuo 56K
│   ├── download_media.py   # Fetch, import and verify videos
│   ├── teacher_routing.py  # Check each evidence view
│   ├── build_data.py       # Assign teachers and build a training split
│   ├── training_data.py    # Load questions and sample frames
│   ├── train_opsd.py       # Train the reader and export checkpoints
│   └── merge_lora.py       # Merge an existing adapter
├── eval/
│   ├── download.sh         # Download benchmark annotations and videos
│   ├── benchmark_data.py   # OVO-Bench and StreamingBench loaders
│   ├── answer_parsing.py   # Extract answer choices
│   └── evaluate.py         # Run inference and compute metrics
├── docs/                   # Data, training and evaluation guides
├── assets/                 # Paper figures, tables and badges
├── requirements/           # Task-specific dependencies
├── requirements.txt        # Full installation
└── run.sh                  # Command launcher
```

</details>

[run.sh](run.sh) forwards arguments to the Python modules below. Set `NPROC_PER_NODE=gpu` for one training or evaluation worker per visible GPU.

| Task | Launcher | Python module |
| --- | --- | --- |
| Inference | `./run.sh demo` | [`python -m streamduo.demo`](streamduo/demo.py) |
| Prepare 56K | `./run.sh prepare` | [`python -m streamduo.prepare_data`](streamduo/prepare_data.py) |
| Download videos | `./run.sh download` | [`python -m streamduo.download_media`](streamduo/download_media.py) |
| Verify evidence | `./run.sh route` | [`python -m streamduo.teacher_routing`](streamduo/teacher_routing.py) |
| Build a split | `./run.sh build` | [`python -m streamduo.build_data`](streamduo/build_data.py) |
| Train | `./run.sh train` | [`python -m streamduo.train_opsd`](streamduo/train_opsd.py) |
| Merge LoRA | `./run.sh merge` | [`python -m streamduo.merge_lora`](streamduo/merge_lora.py) |
| Evaluate | `./run.sh eval` | [`python -m eval.evaluate`](eval/evaluate.py) |

<a id="citation"></a>

## 📖 Citation

```bibtex
@article{chen2026streamduo,
  title   = {Harmonizing Past and Present: Streaming Video Understanding via Complementary On-Policy Self-Distillation},
  author  = {Chen, Junwei and Zhang, Jinrui and Qi, Zhiyuan and Zhang, Lei},
  journal = {arXiv preprint arXiv:2612.26075},
  year    = {2026}
}
```

## 🙏 Acknowledgement

StreamDuo builds on [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL). [SimpleStream](https://github.com/EvolvingLMMs-Lab/SimpleStream) motivated our study of how memory affects real-time perception. We thank these teams and the authors of [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench), [StreamingBench](https://github.com/THUNLP-MT/StreamingBench) and [VST](https://github.com/1ranGuan/VST) for sharing their work.

<a id="license"></a>

## 📜 License

- **Code** — [MIT](LICENSE).
- **Models** — The [4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and [8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) Qwen3-VL base models use [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). See the license and modification notices for [StreamDuo-4B](https://huggingface.co/VCLab-PolyU/StreamDuo-4B/blob/main/NOTICE) and [StreamDuo-8B](https://huggingface.co/VCLab-PolyU/StreamDuo-8B/blob/main/NOTICE).
- **Data and media** — Third-party annotations, footage and logos remain subject to their providers’ terms.
