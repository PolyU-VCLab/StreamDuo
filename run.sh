#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./run.sh COMMAND [OPTIONS]

  demo       Answer a question about a video or a set of frames
  prepare    Download and verify StreamDuo 56K and estimate video transfer size
  download   Plan, fetch or verify training media
  route      Run the verifier on candidate questions
  build      Build a training split from verifier decisions
  train      Train the reader and export a merged checkpoint
  merge      Merge an existing adapter into its base model
  eval       Evaluate OVO-Bench or StreamingBench

Use ./run.sh COMMAND --help for options.
Training and evaluation use one process by default. Set NPROC_PER_NODE
to a positive process count or gpu for one worker per visible GPU.
EOF
}

command_name=${1:-help}
workers=1
case "$command_name" in
    demo)     module=streamduo.demo ;;
    prepare)  module=streamduo.prepare_data ;;
    download) module=streamduo.download_media ;;
    route)    module=streamduo.teacher_routing ;;
    build)    module=streamduo.build_data ;;
    train)    module=streamduo.train_opsd; workers=${NPROC_PER_NODE-1} ;;
    eval)     module=eval.evaluate; workers=${NPROC_PER_NODE-1} ;;
    merge)    module=streamduo.merge_lora ;;
    help|-h|--help) usage; exit 0 ;;
    *) echo "Unknown command: $command_name" >&2; usage >&2; exit 2 ;;
esac
shift

# Import from the checkout without changing the caller's working directory.
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"

if [[ $workers != gpu && ! $workers =~ ^[1-9][0-9]*$ ]]; then
    echo "NPROC_PER_NODE must be gpu or a positive integer" >&2
    exit 2
fi
if [[ $workers == 1 || ${1:-} == --help || ${1:-} == -h ]]; then
    exec python -m "$module" "$@"
fi
exec python -m torch.distributed.run --standalone \
    --nproc-per-node="$workers" --module "$module" "$@"
