"""Dependency-free validation of the public checkpoint and input contracts.

These checks inspect files and tensor headers, not model compatibility or quality.
The runtime separately checks state-dict keys and shapes against the model.
"""

import json
import math
from pathlib import Path
import struct


RGB_KEYS = ("hi_res_video_path", "good_video_path", "video_path", "low_res_video_path", "bad_video_path", "image")


def local_path(value, *, relative_to=None):
    value = str(value)
    if not value or "://" in value or ("/version=" in value and "/ckpt_id=" in value):
        raise ValueError(f"Expected a local path, got {value!r}")
    path = Path(value).expanduser()
    if not path.is_absolute() and relative_to is not None:
        path = Path(relative_to) / path
    return path.resolve()


def load_input_records(path):
    """Resolve each record's paths against its own JSON/JSONL file directory."""
    path = local_path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".json", ".jsonl"))
    else:
        files = [path]
    if not files:
        raise ValueError(f"No JSON/JSONL input files in {path}")
    records = []
    for file in files:
        with file.open(encoding="utf-8") as stream:
            if file.suffix.lower() == ".jsonl":
                rows = []
                for line_number, line in enumerate(stream, 1):
                    if line.strip():
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"{file}:{line_number}: invalid JSON") from exc
            else:
                data = json.load(stream)
                rows = data if isinstance(data, list) else [data]
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Each record in {file} must be an object")
            item = dict(row)
            for key in (*RGB_KEYS, "flow_video_path"):
                if item.get(key):
                    item[key] = str(local_path(item[key], relative_to=file.parent))
            item["_source_index"] = len(records)
            records.append(item)
    if not records:
        raise ValueError("Input contains no records")
    return records


def _integer(value, label, *, minimum=1):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer >= {minimum}")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be an integer >= {minimum}") from exc
    if result < minimum or str(result) != str(value).strip():
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return result


def _finite_matrix(value, width, label, length=None):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a nonempty [T, {width}] array")
    if length is not None and len(value) != length:
        raise ValueError(f"{label} has {len(value)} frames, expected {length}")
    for index, row in enumerate(value):
        if not isinstance(row, list) or len(row) != width:
            raise ValueError(f"{label}[{index}] must have {width} numbers")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in row):
            raise ValueError(f"{label}[{index}] contains a non-finite or non-numeric value")


def validate_records(records, *, video_length=121, num_chunks=1):
    for index, item in enumerate(records):
        label = f"record {item.get('_source_index', index)}"
        source = next((item[key] for key in RGB_KEYS if item.get(key)), None)
        for name, value in (("RGB image/video", source), ("flow_video_path", item.get("flow_video_path"))):
            if not value or not local_path(value).is_file():
                raise ValueError(f"{label}: missing local {name}: {value!r}")
        poses = item.get("poses")
        _finite_matrix(poses, 14, f"{label}.poses")
        for frame, pose in enumerate(poses):
            for start in (3, 10):
                if sum(x * x for x in pose[start:start + 4]) < 1e-12:
                    raise ValueError(f"{label}.poses[{frame}] contains a zero quaternion")
        _finite_matrix(item.get("grippers"), 2, f"{label}.grippers", len(poses))
        if num_chunks == 1 and len(poses) > video_length:
            raise ValueError(f"{label}: {len(poses)} poses exceed one {video_length}-frame chunk; preprocess or use --num_chunks 0")
        if "num_frames" in item and _integer(item["num_frames"], f"{label}.num_frames") != len(poses):
            raise ValueError(f"{label}: num_frames must equal the number of poses")
        if "original_num_frames" in item:
            original = _integer(item["original_num_frames"], f"{label}.original_num_frames")
            if original < len(poses) and not (item.get("num_frames") in (121, "121") and len(poses) == 121):
                raise ValueError(f"{label}: tail cropping requires num_frames=121 and 121 aligned poses")
        for key in ("text", "caption", "prompt"):
            if key in item and not isinstance(item[key], str):
                raise ValueError(f"{label}.{key} must be a string")
        if not any(key in item for key in ("text", "caption", "prompt")):
            raise ValueError(f"{label}: provide a text, caption or prompt string (an empty string is allowed)")
        if "prompts" in item and (not isinstance(item["prompts"], list) or not item["prompts"] or any(not isinstance(x, str) for x in item["prompts"])):
            raise ValueError(f"{label}.prompts must be a nonempty list of strings")
    return records


def _nonempty_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty file: {path}")
    return path


def safetensors_header(path):
    """Inspect tensor offsets without loading tensor data or importing torch."""
    path = _nonempty_file(Path(path))
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        header_size = struct.unpack("<Q", prefix)[0]
        if not 1 <= header_size <= min(size - 8, 100_000_000):
            raise ValueError(f"Invalid safetensors header size: {path}")
        try:
            header = json.loads(stream.read(header_size))
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Invalid safetensors JSON: {path}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header object: {path}")
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    if not tensors:
        raise ValueError(f"No tensors in {path}")
    ranges = []
    for key, info in tensors.items():
        if not isinstance(info, dict) or not isinstance(info.get("shape"), list) or not isinstance(info.get("dtype"), str):
            raise ValueError(f"Invalid tensor metadata for {key} in {path}")
        if any(type(dim) is not int or dim < 0 for dim in info["shape"]):
            raise ValueError(f"Invalid shape for {key} in {path}")
        offsets = info.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
            raise ValueError(f"Invalid tensor offsets for {key} in {path}")
        start, end = offsets
        if not 0 <= start <= end <= size - 8 - header_size:
            raise ValueError(f"Tensor {key} points outside {path}")
        if end > start:
            ranges.append((start, end))
    ranges.sort()
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError(f"Overlapping tensors in {path}")
    return tensors


def validate_checkpoint(checkpoint, base_model):
    checkpoint, base_model = local_path(checkpoint), local_path(base_model)
    config_path = _nonempty_file(checkpoint / "config.json")
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict) or not config:
        raise ValueError("Checkpoint config.json must be a nonempty object")
    files = [config_path]
    if any((checkpoint / name).exists() for name in ("diffusion_pytorch_model.bin", "diffusion_pytorch_model.bin.index.json")):
        raise ValueError("This release expects safetensors backbone weights; remove obsolete .bin copies from the export")
    index_path = checkpoint / "diffusion_pytorch_model.safetensors.index.json"
    single = checkpoint / "diffusion_pytorch_model.safetensors"
    if index_path.exists() and single.exists():
        raise ValueError("Checkpoint contains both monolithic and indexed transformer weights; keep one representation")
    tensor_keys = set()
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Empty weight_map: {index_path}")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in weight_map.items()):
            raise ValueError("weight_map must map tensor names to shard filenames")
        files.append(index_path)
        for name in sorted(set(weight_map.values())):
            shard = checkpoint / name
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Shard must be a local safetensors filename: {name}")
            keys = set(safetensors_header(shard))
            expected = {key for key, value in weight_map.items() if value == name}
            if keys != expected:
                raise ValueError(f"Index/tensor mismatch in {name}: missing={sorted(expected - keys)[:5]}, extra={sorted(keys - expected)[:5]}")
            if tensor_keys.intersection(keys):
                raise ValueError(f"Duplicate tensors across shards: {name}")
            tensor_keys.update(keys)
            files.append(shard)
    else:
        tensor_keys = set(safetensors_header(single))
        files.append(single)
    for name in ("flow_stream.pt", "lora.pt"):
        files.append(_nonempty_file(checkpoint / name))
    base_files = [
        _nonempty_file(base_model / "Wan2.2_VAE.pth"),
        _nonempty_file(base_model / "models_t5_umt5-xxl-enc-bf16.pth"),
    ]
    tokenizer = base_model / "google" / "umt5-xxl"
    base_files.append(_nonempty_file(tokenizer / "tokenizer_config.json"))
    vocabulary = [p for p in (tokenizer / "spiece.model", tokenizer / "tokenizer.json") if p.is_file() and p.stat().st_size]
    if not vocabulary:
        raise ValueError(f"Missing tokenizer vocabulary (spiece.model or tokenizer.json): {tokenizer}")
    base_files.extend(p for p in sorted(tokenizer.iterdir()) if p.is_file() and p not in base_files)
    return {
        "checkpoint": str(checkpoint), "base_model": str(base_model),
        "transformer_tensor_count": len(tensor_keys),
        "checkpoint_files": [{"name": str(p.relative_to(checkpoint)), "bytes": p.stat().st_size} for p in files],
        "base_files": [{"name": str(p.relative_to(base_model)), "bytes": p.stat().st_size} for p in base_files],
        "scope": "file presence, safetensors headers and index consistency; tensor compatibility and inference are not tested",
    }
