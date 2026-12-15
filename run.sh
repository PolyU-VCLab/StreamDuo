#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./run.sh COMMAND [OPTIONS]

  demo       Answer a question about a video or a set of frames
  download   Plan, fetch or verify training media
  route      Run the verifier on candidate questions
  build      Build a training split from verifier decisions
  train      Train the reader and export a merged checkpoint
  merge      Merge an existing adapter into its base model
  eval       Evaluate OVO-Bench, StreamingBench or custom questions

Use ./run.sh COMMAND --help for options.
For training or evaluation, set NPROC_PER_NODE=gpu for one process per
visible GPU, or use a positive process count (default 1).
EOF
}

command_name=${1:-help}
case "$command_name" in
    demo)     module=streamduo.demo ;;
    download) module=streamduo.download_media ;;
    route)    module=streamduo.teacher_routing ;;
    build)    module=streamduo.build_data ;;
    train)    module=streamduo.train_opsd ;;
    merge)    module=streamduo.merge_lora ;;
    eval)     module=eval.evaluate ;;
    help|-h|--help) usage; exit 0 ;;
    *) echo "Unknown command: $command_name" >&2; usage >&2; exit 2 ;;
esac
shift

# Resolve modules from the checkout and data paths from the caller's directory.
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
if [[ $command_name == train || $command_name == eval ]]; then
    workers=${NPROC_PER_NODE-1}
    if [[ $workers != gpu && ! $workers =~ ^[1-9][0-9]*$ ]]; then
        echo "NPROC_PER_NODE must be gpu or a positive integer" >&2
        exit 2
    fi
    if [[ $workers != 1 && ${1:-} != --help && ${1:-} != -h ]]; then
        exec python -m torch.distributed.run --standalone --nproc-per-node="$workers" --module "$module" "$@"
    fi
fi
exec python -m "$module" "$@"
