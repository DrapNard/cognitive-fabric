#!/usr/bin/env python3
"""Export the official CLRS-30 DAG shortest-path trajectories to bounded JSONL."""

import argparse
import hashlib
import json
import math
import struct
import tarfile
from pathlib import Path

MAX_RECORD_BYTES = 16 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024
MAX_GRAPHS = 10_000
POLY = 0x82F63B78
CRC_TABLE = []
for _index in range(256):
    _value = _index
    for _ in range(8):
        _value = (_value >> 1) ^ (POLY if _value & 1 else 0)
    CRC_TABLE.append(_value)


def crc32c(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc = (crc >> 8) ^ CRC_TABLE[(crc ^ byte) & 0xFF]
    return crc ^ 0xFFFFFFFF


def masked_crc(data):
    value = crc32c(data)
    return (((value >> 15) | (value << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def read_varint(data, offset):
    value = 0
    shift = 0
    while offset < len(data) and shift < 70:
        byte = data[offset]
        offset += 1
        if shift == 63 and byte > 1:
            raise ValueError("protobuf varint exceeds 64-bit bounds")
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, offset
        shift += 7
    raise ValueError("malformed protobuf varint")


def fields(data):
    offset = 0
    while offset < len(data):
        key, offset = read_varint(data, offset)
        number, wire = key >> 3, key & 7
        if number == 0:
            raise ValueError("protobuf field zero")
        if wire == 0:
            value, offset = read_varint(data, offset)
        elif wire == 1:
            if offset + 8 > len(data):
                raise ValueError("truncated fixed-width protobuf field")
            value, offset = data[offset : offset + 8], offset + 8
        elif wire == 2:
            size, offset = read_varint(data, offset)
            if size > MAX_RECORD_BYTES or offset + size > len(data):
                raise ValueError("protobuf field exceeds record bounds")
            value, offset = data[offset : offset + size], offset + size
        elif wire == 5:
            if offset + 4 > len(data):
                raise ValueError("truncated fixed-width protobuf field")
            value, offset = data[offset : offset + 4], offset + 4
        else:
            raise ValueError("unsupported protobuf wire type")
        yield number, wire, value


def decode_example(data):
    example_fields = list(fields(data))
    feature_container = next(value for number, wire, value in example_fields if number == 1 and wire == 2)
    values = {}
    for number, wire, entry in fields(feature_container):
        if number != 1 or wire != 2:
            continue
        entry_fields = list(fields(entry))
        key = next(value for field, kind, value in entry_fields if field == 1 and kind == 2).decode("utf-8")
        if key in values:
            raise ValueError("duplicate CLRS feature key")
        feature = next(value for field, kind, value in entry_fields if field == 2 and kind == 2)
        feature_fields = list(fields(feature))
        kind, payload = next((field, value) for field, wire_type, value in feature_fields if field in (1, 2, 3) and wire_type == 2)
        packed = next(value for field, wire_type, value in fields(payload) if field == 1 and wire_type == 2)
        if kind == 2:
            if len(packed) % 4:
                raise ValueError(f"float feature {key} has a malformed length")
            values[key] = struct.unpack(f"<{len(packed) // 4}f", packed)
        elif kind == 3:
            numbers = []
            offset = 0
            while offset < len(packed):
                value, offset = read_varint(packed, offset)
                numbers.append(value if value < (1 << 63) else value - (1 << 64))
            values[key] = numbers
    return values


def tfrecord_records(stream):
    total = 0
    while True:
        header = stream.read(12)
        if not header:
            return
        if len(header) != 12:
            raise ValueError("truncated TFRecord header")
        length = struct.unpack("<Q", header[:8])[0]
        if length == 0 or length > MAX_RECORD_BYTES:
            raise ValueError("TFRecord exceeds per-example bound")
        if struct.unpack("<I", header[8:])[0] != masked_crc(header[:8]):
            raise ValueError("TFRecord length checksum mismatch")
        data = stream.read(length)
        checksum = stream.read(4)
        if len(data) != length or len(checksum) != 4:
            raise ValueError("truncated TFRecord body")
        if struct.unpack("<I", checksum)[0] != masked_crc(data):
            raise ValueError("TFRecord data checksum mismatch")
        total += length
        if total > MAX_TOTAL_BYTES:
            raise ValueError("TFRecord split exceeds total byte bound")
        yield data


def export_split(archive, split, output):
    member = f"clrs_dataset/dag_shortest_paths_{split}/1.0.0/clrs_dataset-{split}.tfrecord-00000-of-00001"
    extracted = []
    with tarfile.open(archive, "r:gz") as bundle:
        source = bundle.extractfile(member)
        if source is None:
            raise ValueError(f"official archive is missing {member}")
        for index, record in enumerate(tfrecord_records(source)):
            if index >= MAX_GRAPHS:
                raise ValueError("split exceeds graph-count bound")
            example = decode_example(record)
            adjacency = example["input_adj"]
            weights = example["input_A"]
            source_vector = example["input_s"]
            trajectory = example["hint_d"]
            length = int(example["lengths"][0])
            nodes = len(source_vector)
            if nodes < 2 or nodes * nodes != len(adjacency) or len(weights) != nodes * nodes:
                raise ValueError("CLRS graph dimensions are inconsistent")
            if len(trajectory) % nodes or not 1 <= length <= len(trajectory) // nodes:
                raise ValueError("CLRS hint trajectory length is inconsistent")
            sources = [i for i, value in enumerate(source_vector) if value > 0.5]
            if len(sources) != 1:
                raise ValueError("CLRS source marker is not one-hot")
            final = trajectory[(length - 1) * nodes : length * nodes]
            distances = []
            for node, value in enumerate(final):
                if not math.isfinite(value) or value < 0:
                    raise ValueError("CLRS DAG distance is non-finite or negative")
                distances.append(None if node != sources[0] and value == 0.0 else value)
            edges = []
            for from_node in range(nodes):
                for to_node in range(nodes):
                    index = from_node * nodes + to_node
                    if from_node != to_node and adjacency[index] > 0.5:
                        weight = weights[index]
                        if not math.isfinite(weight) or not 0 <= weight <= 2:
                            raise ValueError("CLRS edge weight is outside the expected range")
                        edges.append({"from": from_node, "to": to_node, "weight": weight})
            extracted.append({"nodes": nodes, "source": sources[0], "edges": edges, "distances": distances})
    output.write_text("".join(json.dumps(item, separators=(",", ":")) + "\n" for item in extracted))
    return len(extracted), hashlib.sha256(output.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official CLRS30_v1.0.0.tar.gz archive")
    parser.add_argument("output", type=Path, help="Empty or dedicated output directory")
    args = parser.parse_args()
    if not args.archive.is_file() or args.archive.stat().st_size > MAX_TOTAL_BYTES:
        parser.error("archive is missing or exceeds 512 MiB")
    if args.output.is_symlink():
        parser.error("output directory must not be a symlink")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.output.is_dir():
        parser.error("output path must be a directory")

    def file_sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    manifest = {
        "dataset": "CLRS-30 DAG shortest paths",
        "version": "1.0.0",
        "license": "Apache-2.0 (upstream code; dataset terms to be reviewed separately)",
        "archive_sha256": file_sha256(args.archive),
        "splits": {},
    }
    for split in ("train", "val", "test"):
        count, digest = export_split(args.archive, split, args.output / f"{split}.jsonl")
        manifest["splits"][split] = {"graphs": count, "sha256": digest}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
