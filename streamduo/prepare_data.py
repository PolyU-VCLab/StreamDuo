"""Download and verify StreamDuo 56K, then estimate the video transfer size."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from huggingface_hub import snapshot_download

from streamduo.training_data import ROUTES, TRAIN_SHARD, read_rows

DATASET = "VCLab-PolyU/StreamDuo-56K"
REVISION = "0ba8f0f1dfff1b076db82bfee11ebf10f80eef8a"
MANIFEST_SHA256 = "f8cdc576cf659c6f950febc0165e9973c2aaa29d33b956f23cb6b62550ea581e"


def verify(path, expected):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {path}")


def verify_release(snapshot, video_root):
    manifest = snapshot / "manifest.json"
    verify(manifest, MANIFEST_SHA256)
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    index = metadata["media_index"]["sha256"]
    files = {name: digest for name, digest in index.items() if name.endswith(".json")}
    files[TRAIN_SHARD] = metadata["sha256"]
    for name, digest in files.items():
        verify(snapshot / name, digest)

    rows = read_rows(snapshot / TRAIN_SHARD, video_root)
    routes = Counter(ROUTES[row.evidence_pattern] for row in rows)
    if len(rows) != metadata["rows"] or routes != metadata["routes"]:
        raise SystemExit("Training split does not match the release manifest")
    print(f"Verified {len(rows):,} questions and the media index.", flush=True)
    return ["manifest.json", *files]


def prepare(directory, video_root):
    snapshot = Path(snapshot_download(
        DATASET, repo_type="dataset", revision=REVISION,
        allow_patterns=["manifest.json", TRAIN_SHARD, "media_index/*.json",
                        "video_id_to_urls_mapping.json"],
    ))
    for name in verify_release(snapshot, video_root):
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(snapshot / name, target)
    return directory / TRAIN_SHARD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, default=Path("data/streamduo"))
    parser.add_argument("--video-root", type=Path, default=Path("data/media"))
    parser.add_argument("--report", type=Path, default=Path("data/missing.jsonl"))
    args = parser.parse_args()
    train = prepare(args.local_dir, args.video_root)
    subprocess.run([
        sys.executable, "-m", "streamduo.download_media", "--plan",
        "--data", train, "--video-root", args.video_root, "--report", args.report,
    ], check=True)


if __name__ == "__main__":
    main()
