"""Fetch or verify the original media used by StreamDuo 56K."""
import argparse
import bz2
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import re
import shutil
import struct
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen
import zlib


def local(root, name):
    path = Path(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or "://" in name:
        raise ValueError(f"Unsafe relative path {name}")
    return root / path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, item, verify=True):
    if "frames" in item:
        for i in range(len(item["frames"])):
            if not any(f.is_file() and f.stat().st_size for f in (path / f"{i}.{s}" for s in ("png", "jpg", "jpeg"))):
                raise ValueError(f"Missing frame {i} in {path}")
        return
    if item.get("local") and path.is_dir():
        if not any(p.suffix.lower() in {".jpg", ".png", ".jpeg"} for p in path.iterdir()):
            raise ValueError(f"Empty frame directory {path}")
        return
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        raise ValueError(f"Size mismatch for {path}")
    if verify and digest(path) != item["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def transfer(url, begin, end, dest):
    """Resume an interrupted byte range. Never accept a whole shard for a partial request."""
    if not url.startswith(("https://huggingface.co/", "https://storage.googleapis.com/")):
        raise ValueError("Unrecognized media host")
    for attempt in range(5):
        pos = begin + dest.stat().st_size
        if pos >= end:
            return
        headers = {"Range": f"bytes={pos}-{end-1}", "Accept-Encoding": "identity"}
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as response:
                valid = response.status == 206 and response.headers.get("Content-Range", "").startswith(
                    f"bytes {pos}-{end-1}/")
                if not valid and not (response.status == 200 and pos == 0 and
                                      int(response.headers.get("Content-Length", -1)) == end):
                    raise ValueError("Server did not return the requested range")
                with dest.open("ab") as out:
                    shutil.copyfileobj(response, out, 1024 * 1024)
            if dest.stat().st_size != end - begin:
                raise OSError("Incomplete response")
            return
        except (OSError, IncompleteRead) as exc:
            if attempt == 4 or getattr(exc, "code", 0) in (401, 403, 404):
                raise
            time.sleep(2 ** attempt)


def fetch_range(item, files, stage, partial):
    start = item["offset"]
    length = item["bytes"]
    if "zip" in item:
        # Include the local ZIP header and its variable-length name and extra fields.
        length = item["zip"][1] + 4096
    end = min(start + length, sum(f["bytes"] for f in files))
    if partial.exists() and partial.stat().st_size > end - start:
        raise ValueError("Stale partial download")
    partial.touch(exist_ok=True)
    base = 0
    for file in files:
        stop = base + file["bytes"]
        if start < stop and end > base:
            transfer(file["url"], start - base, min(stop, end) - base, partial)
        base = stop
    if "zip" not in item:
        return partial
    method, packed = item["zip"]
    with partial.open("rb") as data, stage.open("xb") as out:
        header = data.read(30)
        if header[:4] != b"PK\x03\x04" or struct.unpack_from("<H", header, 8)[0] != method:
            raise ValueError("Incorrect ZIP member")
        data.seek(sum(struct.unpack_from("<HH", header, 26)), 1)
        decoder = {0: None, 8: zlib.decompressobj(-15), 12: bz2.BZ2Decompressor()}[method]
        while packed:
            chunk = data.read(min(packed, 1024 * 1024))
            if not chunk:
                raise ValueError("Truncated ZIP member")
            out.write(decoder.decompress(chunk) if decoder else chunk)
            packed -= len(chunk)
    return stage


def install(root, name, item, writer):
    target = local(root, name)
    if not target.parent.resolve().is_relative_to(root.resolve()):
        raise ValueError("Destination escapes output root")
    if target.is_symlink() or target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + "." + item.get("sha256", "frames")[:12] + ".part")
    if partial.is_symlink():
        raise ValueError("Unsafe partial file")
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "media"
        try:
            result = writer(stage, partial)
            check(result, item)
        except ValueError:
            if not item.get("local"):
                partial.unlink(missing_ok=True)
            raise
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        result.rename(target)
        if "zip" in item:
            partial.unlink(missing_ok=True)


def hub_archive(file, cache):
    from huggingface_hub import hf_hub_download

    match = re.fullmatch(r"https://huggingface.co/datasets/([^/]+/[^/]+)/resolve/([0-9a-f]{40})/(.+)", file["url"])
    if not match:
        raise ValueError("Invalid pinned archive URL")
    path = Path(hf_hub_download(match[1], match[3], repo_type="dataset", revision=match[2], cache_dir=cache))
    check(path, file)
    return path


class Parts:
    """Read a multipart tar without creating a second full archive."""
    def __init__(self, streams):
        self.streams = iter(streams)
        self.current = next(self.streams, None)

    def read(self, size):
        chunks = []
        while size and self.current:
            block = self.current.read(size)
            chunks.append(block)
            size -= len(block)
            if not block:
                self.current = next(self.streams, None)
        return b"".join(chunks)


def fetch_tar(root, cache, files, items):
    wanted = defaultdict(list)
    for path, item in items:
        wanted[item["member"]].append((path, item))
    parts = [files] if items[0][1].get("multipart") else [[file] for file in files]
    for group in parts:
        with ExitStack() as stack:
            streams = [stack.enter_context(hub_archive(file, cache).open("rb")) for file in group]
            with tarfile.open(fileobj=Parts(streams), mode="r|*", bufsize=1024 * 1024) as archive:
                for entry in archive:
                    key = re.sub(r"[^/]+/videos/youtube_video_2024/", "youtube/", entry.name.removeprefix("./"))
                    if key.startswith("longvila_videos_"):
                        key = Path(key).name
                    if not entry.isfile() or key not in wanted:
                        continue
                    copies = wanted.pop(key)
                    first = None
                    for path, item in copies:
                        def write(stage, partial):
                            if first:
                                shutil.copyfile(first, stage)
                            else:
                                with archive.extractfile(entry) as src, stage.open("xb") as dest:
                                    shutil.copyfileobj(src, dest, 1024 * 1024)
                            return stage
                        install(root, path, item, write)
                        first = root / path
                    if not wanted:
                        return
    if wanted:
        raise ValueError(f"{len(wanted)} members missing from the source archives")


def import_file(source, name, item, index, stage):
    if "frames" in item:
        frames = [local(source, f) for f in item["frames"]]
        if all(p.is_file() for p in frames):
            stage.mkdir()
            for i, frame in enumerate(frames):
                shutil.copyfile(frame, stage / f"{i}{frame.suffix.lower()}")
            return stage
    path = local(source, name)
    if not path.exists():
        path = index.get(path.name)
    if not path:
        raise FileNotFoundError(name)
    stage.symlink_to(path.resolve())
    return stage


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", "--video-root", type=Path, default=Path("videos"))
    cli.add_argument("--index", type=Path, help="Directory containing video_id_to_urls_mapping.json")
    cli.add_argument("--data", type=Path, help="Optional Parquet or JSONL subset of the released split")
    cli.add_argument("--source", help="Original source_dataset name")
    cli.add_argument("--group", help="Restrict to one group shown in the plan")
    cli.add_argument("--video-id", help="Select every path associated with an annotation video_id")
    cli.add_argument("--path", help="Select one exact video_path")
    cli.add_argument("--limit", type=int, help="Select the first N matching paths in lexical order")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--cache-dir", type=Path, default=Path("archives"))
    cli.add_argument("--report", type=Path, default=Path("missing-media.jsonl"))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="List missing paths by archive group without downloading")
    mode.add_argument("--verify", action="store_true", help="Recheck SHA-256 and fail on incomplete selections")
    mode.add_argument("--fetch", action="store_true", help="Fetch a selected source, video ID or path")
    mode.add_argument("--all", action="store_true", help="Fetch all indexed downloads. Can require multiple TB")
    mode.add_argument("--source-root", type=Path, help="Import already acquired files and ordered OVIS frames")
    args = cli.parse_args()
    if args.fetch and not (args.source or args.path or args.video_id):
        cli.error("Select --source, --path or --video-id before --fetch, or use --all")
    if args.all and (args.source or args.video_id or args.path or args.group or args.limit):
        cli.error("Use --fetch with a selection, or --all to fetch all indexed downloads")
    if args.group and not args.source:
        cli.error("--group needs --source")
    if not 1 <= args.workers <= 32 or (args.limit is not None and args.limit < 1):
        cli.error("Expected positive --limit and 1 to 32 workers")
    if args.source_root and not args.source_root.is_dir():
        cli.error("Expected a valid --source-root directory")
    if args.index is None:
        args.index = args.data.parent.parent if args.data else Path(__file__).resolve().parent
    if not (args.index / "video_id_to_urls_mapping.json").is_file():
        cli.error("Download the full StreamDuo-56K repository and point --index at its root")
    if args.report.suffix != ".jsonl" or args.report.is_symlink() or (args.data and args.report.resolve() == args.data.resolve()):
        cli.error("Provide a separate .jsonl report")
    return args


def selected(args, mapping):
    subset = None
    if args.data:
        if args.data.suffix == ".parquet":
            import pyarrow.parquet as pq
            subset = set(pq.read_table(args.data, columns=["video_path"])["video_path"].to_pylist())
        else:
            subset = {json.loads(line)["video_path"] for line in args.data.read_text().splitlines() if line.strip()}
    if args.video_id:
        ids = {r["path"] for r in mapping["videos"].get(args.video_id, [])}
        subset = ids if subset is None else subset & ids
    found = {}
    for source in mapping["sources"]:
        if args.source and source != args.source:
            continue
        records = json.loads(local(args.index / "media_index", source + ".json").read_text())
        for path, item in records.items():
            if args.group and item["group"] != args.group:
                continue
            if (args.path and path != args.path) or (subset is not None and path not in subset):
                continue
            if path not in found or "zip" in item:
                found[path] = dict(item, source=source)
    if args.data and not (args.source or args.video_id or args.path) and subset - found.keys():
        raise SystemExit("Some video paths are missing from this index. Check the annotation version.")
    if not found:
        raise SystemExit("No matching media. Check the source, group and video identifier.")
    return dict(sorted(found.items())[:args.limit])


def main():
    args = arguments()
    mapping = json.loads((args.index / "video_id_to_urls_mapping.json").read_text())
    records = selected(args, mapping)
    root, archives = args.output, mapping["archives"]
    missing, errors, tar, ranges = {}, {}, defaultdict(list), []
    plan = Counter()
    for name, item in records.items():
        target = local(root, name)
        if target.exists():
            try:
                check(target, item, args.verify or args.fetch or args.all or bool(args.source_root))
            except (OSError, ValueError) as exc:
                errors[name] = str(exc)
            else:
                continue
        missing[name] = item
        plan[item["source"], item["group"]] += 1
        if not item.get("local") and name not in errors:
            if "member" in item:
                tar[item["archive"]].append((name, item))
            else:
                ranges.append((name, item))
    for (source, group), count in sorted(plan.items()):
        print(f"{source} / {group}    {count} missing or invalid")
    size = sum(i["zip"][1] + 4096 if "zip" in i else i["bytes"] for _, i in ranges)
    size += sum(f["bytes"] for key in tar for f in archives[key])
    print(f"{len(records)} paths selected. Estimated transfer before cache reuse: {size:,} bytes", flush=True)
    if args.source_root:
        index = {}
        if args.source:
            names = {Path(p).name for p in missing}
            for path in args.source_root.rglob("*"):
                if path.name in names:
                    index[path.name] = None if path.name in index else path
        for name, item in missing.items():
            if name in errors:
                continue
            try:
                install(root, name, item, lambda file, _: import_file(args.source_root, name, item, index, file))
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as exc:
                errors[name] = str(exc)
    if args.fetch or args.all:
        def download(pair):
            name, item = pair
            try:
                files = archives[item["archive"]]
                install(root, name, item, lambda file, part: fetch_range(item, files, file, part))
            except Exception as exc:
                return name, str(exc).split("?")[0]
        with ThreadPoolExecutor(args.workers) as workers:
            for i, result in enumerate(workers.map(download, ranges), 1):
                if result:
                    errors[result[0]] = result[1]
                if i % 100 == 0:
                    print(f"Checked {i}/{len(ranges)} direct downloads", flush=True)
        for key, items in tar.items():
            try:
                fetch_tar(root, args.cache_dir, archives[key], items)
            except Exception as exc:
                for name, _ in items:
                    if not (root / name).exists():
                        errors[name] = str(exc).split("?")[0]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    unresolved = 0
    with TemporaryDirectory(dir=args.report.parent) as tmp:
        report = Path(tmp) / "report"
        with report.open("w", encoding="utf-8") as out:
            for name, item in missing.items():
                if name in errors or not (root / name).exists():
                    reason = errors.get(name, "local input required" if item.get("local") else "missing")
                    print(json.dumps(dict(source_dataset=item["source"], video_path=name,
                                          group=item["group"], reason=reason)), file=out)
                    unresolved += 1
        report.replace(args.report)
    print(f"{len(records)-unresolved} ready, {unresolved} unresolved. Report: {args.report}")
    if errors or (args.verify and unresolved) or (args.fetch and unresolved == len(records)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
