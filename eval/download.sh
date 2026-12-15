#!/usr/bin/env bash
# Download the benchmark revisions used by StreamDuo from the repository root.
set -euo pipefail

case "${1:-}" in
    ovo)
        dest=data/ovo_bench
        annotation=JoeLeelyf/OVO-Bench/c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json
        dataset=JoeLeelyf/OVO-Bench
        revision=fec29e3385747b5642d995370143ba92d2819bd2
        pattern='chunked_videos.tar.part*'
        ;;
    streamingbench)
        dest=data/streamingbench
        annotation=THUNLP-MT/StreamingBench/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/questions_real.json
        dataset=mjuicem/StreamingBench
        revision=48872fa707124474ce4c5172ddc58efb8bc88058
        pattern='Real-Time Visual Understanding_*.zip'
        ;;
    *)
        echo 'Usage: bash eval/download.sh {ovo|streamingbench}' >&2
        exit 2
        ;;
esac

mkdir -p "$dest/archives"
file="$dest/${annotation##*/}"
curl -fL --retry 3 "https://raw.githubusercontent.com/$annotation" -o "$file.part"
mv "$file.part" "$file"
hf download "$dataset" --repo-type dataset --revision "$revision" \
    --include "$pattern" --local-dir "$dest/archives"

if [[ $1 == ovo ]]; then
    cat "$dest"/archives/chunked_videos.tar.parta{a..o} | tar -xf - -C "$dest"
else
    mkdir -p "$dest/videos"
    for archive in "$dest"/archives/Real-Time\ Visual\ Understanding_*.zip; do
        unzip -n "$archive" 'sample_*/video.mp4' -d "$dest/videos"
    done
fi
