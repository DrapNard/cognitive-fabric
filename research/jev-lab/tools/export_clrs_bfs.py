#!/usr/bin/env python3
"""Export official CLRS-30 BFS examples with source and predecessor targets."""

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import tarfile
from pathlib import Path

MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_SPLIT_BYTES = 128 * 1024 * 1024
MAX_GRAPHS = 10_000
MAX_NODES = 64
EXPECTED_ARCHIVE_SHA256 = "7743b2f14459c34eb25f1eb6a70047924634bfd00f2ddf5872456b75f73c93b3"


def load_tfrecord_parser():
    """Reuse the already audited bounded TFRecord/Example parser without editing it."""
    module_path = Path(__file__).with_name("export_clrs_dag.py")
    spec = importlib.util.spec_from_file_location("jev_clrs_example_parser", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the shared CLRS TFRecord parser")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_member_hash(bundle, member):
    source = bundle.extractfile(member)
    if source is None:
        raise ValueError(f"official archive is missing {member}")
    digest = hashlib.sha256()
    total = 0
    while block := source.read(1024 * 1024):
        total += len(block)
        if total > MAX_SPLIT_BYTES:
            raise ValueError("official BFS split exceeds byte bound")
        digest.update(block)
    return total, digest.hexdigest()


def validate_example(example, index):
    required = {"input_A", "input_s", "output_pi", "hint_reach_h", "lengths"}
    if not required.issubset(example):
        raise ValueError(f"BFS example {index} is missing required official features")
    source_vector = example["input_s"]
    nodes = len(source_vector)
    if not 2 <= nodes <= MAX_NODES:
        raise ValueError(f"BFS example {index} node count is outside 2..={MAX_NODES}")
    adjacency = example["input_A"]
    parents = example["output_pi"]
    reach = example["hint_reach_h"]
    length = int(example["lengths"][0])
    if len(adjacency) != nodes * nodes or len(parents) != nodes:
        raise ValueError(f"BFS example {index} has inconsistent graph or output dimensions")
    if len(reach) % nodes or not 1 <= length <= len(reach) // nodes:
        raise ValueError(f"BFS example {index} has inconsistent reachability trajectory")
    sources = [node for node, value in enumerate(source_vector) if value > 0.5]
    if len(sources) != 1:
        raise ValueError(f"BFS example {index} source marker is not one-hot")
    if any(not math.isfinite(value) or value not in (0.0, 1.0) for value in adjacency):
        raise ValueError(f"BFS example {index} adjacency is not finite binary data")
    for row in range(nodes):
        for col in range(nodes):
            if adjacency[row * nodes + col] != adjacency[col * nodes + row]:
                raise ValueError(f"BFS example {index} graph is not undirected")
    if any(not isinstance(parent, int) or parent < 0 or parent >= nodes for parent in parents):
        raise ValueError(f"BFS example {index} contains an invalid predecessor index")
    final_reach = reach[(length - 1) * nodes : length * nodes]
    if any(not math.isfinite(value) or value not in (0.0, 1.0) for value in final_reach):
        raise ValueError(f"BFS example {index} reachability target is not binary")
    if final_reach[sources[0]] != 1.0 or parents[sources[0]] != sources[0]:
        raise ValueError(f"BFS example {index} root targets violate the official convention")
    return {
        "nodes": nodes,
        "source": sources[0],
        "adjacency": [int(value) for value in adjacency],
        "predecessor": [int(value) for value in parents],
        "reachable": [int(value) for value in final_reach],
    }


def export_split(archive, split, output, parser):
    member = (
        f"clrs_dataset/bfs_{split}/1.0.0/"
        f"clrs_dataset-{split}.tfrecord-00000-of-00001"
    )
    with tarfile.open(archive, "r:gz") as bundle:
        raw_size, raw_digest = raw_member_hash(bundle, member)
        source = bundle.extractfile(member)
        if source is None:
            raise ValueError(f"official archive is missing {member}")
        rows = []
        for index, record in enumerate(parser.tfrecord_records(source)):
            if index >= MAX_GRAPHS:
                raise ValueError("official BFS split exceeds graph-count bound")
            rows.append(validate_example(parser.decode_example(record), index))
    if not rows:
        raise ValueError(f"official BFS {split} split is empty")
    output.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    return {
        "graphs": len(rows),
        "nodes": sorted({row["nodes"] for row in rows}),
        "raw_member": member,
        "raw_bytes": raw_size,
        "raw_sha256": raw_digest,
        "export_sha256": sha256_file(output),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="Pinned official CLRS-30 v1.0.0 archive")
    cli.add_argument("output", type=Path, help="Dedicated export directory")
    args = cli.parse_args()
    if args.archive.is_symlink() or not args.archive.is_file():
        cli.error("archive must be a regular, non-symlink file")
    if args.archive.stat().st_size > MAX_ARCHIVE_BYTES:
        cli.error("archive exceeds the 256 MiB input bound")
    archive_digest = sha256_file(args.archive)
    if archive_digest != EXPECTED_ARCHIVE_SHA256:
        cli.error("archive SHA-256 does not match the pinned official CLRS-30 v1.0.0 archive")
    if args.output.is_symlink():
        cli.error("output directory must not be a symlink")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.output.is_dir():
        cli.error("output path must be a directory")
    parser = load_tfrecord_parser()
    manifest = {
        "dataset": "CLRS-30 BFS",
        "version": "1.0.0",
        "upstream_archive_sha256": archive_digest,
        "license": "Upstream CLRS-30 dataset; review upstream dataset license before redistribution",
        "input_features": ["input_s", "input_A"],
        "targets": ["output_pi", "final(hint_reach_h)"],
        "splits": {},
    }
    for split in ("train", "val", "test"):
        manifest["splits"][split] = export_split(
            args.archive, split, args.output / f"{split}.jsonl", parser
        )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
