"""Local media, checkpoint and result I/O for the released inference runtime."""
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import cv2
import numpy as np
import torch

from utils.distributed_inference import get_worker_info
from utils.infer_rollout import (
    resolve_num_samples_per_item, resolve_original_frame_crop,
    rollout_name_suffix, sample_rollout_seeds,
)

SHARD_SYNC_INTERVAL = 1
MEDIA_FIELDS = (
    "hi_res_video_path", "good_video_path", "video_path", "low_res_video_path",
    "bad_video_path", "image", "flow_video_path",
)
PUBLIC_RESULT_FIELDS = frozenset({"id", "text", "num_frames", "original_num_frames"})


def require_local_path(path, *, kind=None):
    """Resolve an explicit local path without URI conversion or remote downloads."""
    value = os.fspath(path)
    if not value.strip() or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value):
        raise ValueError("An explicit local filesystem path is required.")
    resolved = Path(value).expanduser().resolve()
    if kind == "file" and not resolved.is_file():
        raise FileNotFoundError(f"Local file does not exist: {resolved}")
    if kind == "directory" and not resolved.is_dir():
        raise FileNotFoundError(f"Local directory does not exist: {resolved}")
    return str(resolved)


def _path_from_record(item, keys):
    for key in keys:
        if item.get(key):
            return require_local_path(item[key], kind="file")
    return None


def load_items(args):
    from jf_world.validation import load_input_records, validate_records

    items = load_input_records(args.input_dir)
    if args.max_episodes > 0:
        items = items[:args.max_episodes]
    return validate_records(
        items, video_length=args.video_length, num_chunks=args.num_chunks,
    )


def make_tmp_output_path(final_path):
    """Stage next to the destination so the final rename is atomic."""
    destination = Path(require_local_path(final_path))
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix=".jf-world-write-", dir=destination.parent)
    return os.path.join(tmp_dir, destination.name), tmp_dir


def save_video_tmp_then_move(sample, final_path, fps):
    from videox_fun.utils.utils import save_videos_grid

    final_path = require_local_path(final_path)
    tmp_path, tmp_dir = make_tmp_output_path(final_path)
    try:
        save_videos_grid(sample, tmp_path, fps=fps)
        if not is_processed_video(tmp_path):
            raise RuntimeError(f"Video encoding did not produce a non-empty file: {final_path}")
        os.replace(tmp_path, final_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def sync_result_shard(tmp_path, final_path):
    """Atomically persist a local rank shard; write failures must abort the run."""
    staging_path, staging_dir = make_tmp_output_path(final_path)
    try:
        shutil.copyfile(tmp_path, staging_path)
        os.replace(staging_path, final_path)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def make_result_record(item, video_path, seed=None, sample_index=None, num_samples=None):
    """Emit only public result fields, never opaque source metadata or paths."""
    record = {key: item[key] for key in sorted(PUBLIC_RESULT_FIELDS) if key in item}
    record["source_index"] = int(item["_source_index"])
    record["video_path"] = os.path.basename(video_path)
    if "poses" in item:
        pose_frames = len(item["poses"])
        crop = resolve_original_frame_crop(item)
        record["output_num_frames"] = min(pose_frames, crop) if crop is not None else pose_frames
    if seed is not None:
        record["seed"] = int(seed)
    if sample_index is not None:
        record["sample_index"] = int(sample_index)
    if num_samples is not None:
        record["num_samples"] = int(num_samples)
    return record


def tokenizer_source(model_name, tokenizer_subpath):
    root = Path(require_local_path(model_name, kind="directory"))
    return require_local_path(root / tokenizer_subpath, kind="directory")


def _load_tensor_state(path, filename):
    source = Path(require_local_path(path))
    if source.is_dir():
        source = source / filename
    source = require_local_path(source, kind="file")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{filename} must contain a non-empty tensor state dictionary.")
    if any(not isinstance(key, str) or not torch.is_tensor(value) for key, value in state.items()):
        raise ValueError(f"{filename} must contain string keys and tensor values only.")
    return state


def load_flow_stream_state(path):
    return _load_tensor_state(path, "flow_stream.pt")


def load_flow_lora_state(path):
    if path is None:
        raise FileNotFoundError("The released checkpoint requires local lora.pt weights.")
    return _load_tensor_state(path, "lora.pt")


def setup_device(args):
    if args.ulysses_degree != 1 or args.ring_degree != 1:
        raise NotImplementedError("Independent inference workers require ulysses_degree=ring_degree=1.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for generation; no CUDA device is available.")
    local_rank = get_worker_info().local_rank
    if not 0 <= local_rank < torch.cuda.device_count():
        raise RuntimeError(f"LOCAL_RANK={local_rank} is outside the visible CUDA devices.")
    torch.cuda.set_device(local_rank)
    return torch.device(f"cuda:{local_rank}")


def print_info(*args, **kwargs):
    if get_worker_info().rank == 0:
        print(*args, **kwargs)

def _safe_stem(path, fallback):
    stem = os.path.splitext(os.path.basename(path))[0] if path else fallback
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in stem) or fallback

def _make_output_name(args, source_index, stem, task_tag=None, seed=None, sample_index=0):
    suffix = rollout_name_suffix(seed, sample_index, resolve_num_samples_per_item(args))
    if args.output_index_prefix:
        if task_tag:
            return f"{source_index:06d}_{task_tag}_{stem}{suffix}.mp4"
        return f"{source_index:06d}_{stem}{suffix}.mp4"
    return f"{stem}{suffix}.mp4"

def make_item_output_info(item, idx, args, seed=None, sample_index=0):
    source_index = int(item.get("_source_index", idx))
    source_video = _path_from_record(item, ("hi_res_video_path", "good_video_path", "video_path", "low_res_video_path", "bad_video_path", "image"))
    flow_video = _path_from_record(item, ("flow_video_path",))
    prompt = (
        args.prompt_override
        or item.get("text")
        or item.get("caption")
        or item.get("prompt")
        or ""
    ).replace("\n", " ").replace("\r", " ").strip()
    out_name = _make_output_name(
        args, source_index, _safe_stem(source_video, 'sample'),
        seed=seed, sample_index=sample_index,
    )
    return {
        "source_index": source_index,
        "source_video": source_video,
        "flow_video": flow_video,
        "prompt": prompt,
        "video_path": os.path.abspath(os.path.join(args.output_dir, out_name)),
    }

def write_jsonl_record(fp, record):
    fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    fp.flush()

def is_processed_video(video_path):
    return os.path.isfile(video_path) and os.path.getsize(video_path) > 0

def scan_existing_outputs(output_dir):
    """Single-pass scan to find existing non-empty .mp4 files in output_dir."""
    existing = set()
    try:
        with os.scandir(output_dir) as entries:
            for entry in entries:
                if entry.name.endswith('.mp4') and entry.is_file() and entry.stat().st_size > 0:
                    existing.add(entry.name)
    except FileNotFoundError:
        pass
    return existing

def get_video_frame_count(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if total <= 0:
        raise ValueError(f"No frames in video: {video_path}")
    return total

def read_video_tensor(video_path, target_h, target_w, frame_count, device, frame_indices=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise ValueError(f"No frames in video: {video_path}")
    if frame_indices is None:
        positions = np.linspace(0, total - 1, frame_count, dtype=np.float64)
    else:
        positions = np.asarray(frame_indices, dtype=np.float64)
        if positions.ndim != 1 or len(positions) != frame_count:
            raise ValueError(
                f"frame_indices must contain exactly {frame_count} indices, got {positions.shape}."
            )
        if positions.min() < 0 or positions.max() > total - 1:
            raise ValueError(
                f"frame_indices out of range for {video_path}: "
                f"[{positions.min()}, {positions.max()}] vs frame_count={total}."
            )
    lower = np.floor(positions).astype(np.int64)
    upper = np.ceil(positions).astype(np.int64)
    wanted = set(int(i) for i in np.concatenate([lower, upper]))
    frames = {}
    idx = 0
    try:
        while idx <= max(wanted):
            ok, frame = cap.read()
            if not ok:
                break
            if idx in wanted:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                t = torch.from_numpy(frame).permute(2, 0, 1).contiguous().float().unsqueeze(0)
                if t.shape[2] != target_h or t.shape[3] != target_w:
                    t = torch.nn.functional.interpolate(
                        t, size=(target_h, target_w), mode="bilinear", align_corners=False
                    )
                frames[idx] = t.squeeze(0)
            idx += 1
    finally:
        cap.release()
    missing = [int(i) for i in wanted if int(i) not in frames]
    if missing:
        raise ValueError(f"Video {video_path} missing sampled frame {missing[0]}")
    lower_frames = torch.stack([frames[int(i)] for i in lower], dim=0)
    upper_frames = torch.stack([frames[int(i)] for i in upper], dim=0)
    alpha = torch.from_numpy((positions - lower).astype(np.float32)).view(-1, 1, 1, 1)
    interpolated = (1.0 - alpha) * lower_frames + alpha * upper_frames
    video = interpolated.permute(1, 0, 2, 3).unsqueeze(0)
    video = (video / 255.0) * 2.0 - 1.0
    return video.to(device)

def read_first_frame_from_video(video_path, target_h, target_w, device):
    if video_path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        image = cv2.imread(video_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {video_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        frame = torch.from_numpy(image).permute(2, 0, 1).contiguous().float().unsqueeze(0)
        if frame.shape[2] != target_h or frame.shape[3] != target_w:
            frame = torch.nn.functional.interpolate(
                frame, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
        frame = frame.unsqueeze(2)
        video = (frame / 255.0) * 2.0 - 1.0
        return video.to(device)
    return read_video_tensor(video_path, target_h, target_w, 1, device)

def apply_flow_lora(transformer, lora_state, multiplier, device, dtype):
    """Attach a live LoRA network to the transformer (mirrors training apply_to + multiplier)."""
    suffix = ".lora_down.weight"
    layers = {key[: -len(suffix)] for key in lora_state if key.endswith(suffix)}
    if not layers:
        raise ValueError("lora.pt contains no lora_down weights.")
    expected_keys = {
        f"{layer}.{suffix}"
        for layer in layers
        for suffix in ("lora_down.weight", "lora_up.weight", "alpha")
    }
    missing = expected_keys - set(lora_state)
    unexpected = set(lora_state) - expected_keys
    if missing or unexpected:
        raise RuntimeError(
            f"Invalid LoRA state: missing_keys={sorted(missing)}, "
            f"unexpected_keys={sorted(unexpected)}"
        )
    if any(not torch.isfinite(value).all().item() for value in lora_state.values()):
        raise ValueError("LoRA state contains non-finite values.")
    rank = next(int(v.shape[0]) for k, v in lora_state.items() if k.endswith("lora_down.weight"))
    alpha = None
    for key, value in lora_state.items():
        if key.endswith("alpha"):
            alpha = float(value.detach().float().item())
            break
    for layer in layers:
        down, up = lora_state[f"{layer}.lora_down.weight"], lora_state[f"{layer}.lora_up.weight"]
        layer_alpha = float(lora_state[f"{layer}.alpha"].detach().float().item())
        if rank <= 0 or down.ndim < 2 or up.ndim < 2 or down.shape[0] != rank or up.shape[1] != rank:
            raise ValueError(f"Inconsistent LoRA rank in layer {layer}.")
        if layer_alpha != alpha:
            raise ValueError("This checkpoint loader requires uniform LoRA alpha across layers.")
    from videox_fun.utils.lora_utils import create_network

    network = create_network(
        multiplier=multiplier,
        network_dim=rank,
        network_alpha=alpha if alpha is not None else rank,
        text_encoder=None,
        transformer=transformer,
        neuron_dropout=None,
        target_lora_names=layers,
    )
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    info = network.load_state_dict(lora_state, strict=False)
    if info.missing_keys or info.unexpected_keys:
        raise RuntimeError(
            "LoRA checkpoint does not match the attached network: "
            f"missing_keys={info.missing_keys}, unexpected_keys={info.unexpected_keys}"
        )
    network.set_multiplier(multiplier)
    network.to(device=device, dtype=dtype)
    network.eval()
    print_info(f"Applied flow LoRA: modules={len(layers)} rank={rank} alpha={alpha} multiplier={multiplier} load_info={info}")
    return network

def rebuild_results_jsonl(args, items):
    result_path = os.path.abspath(os.path.join(args.output_dir, "results.jsonl"))
    existing_videos = scan_existing_outputs(args.output_dir)
    num_samples = resolve_num_samples_per_item(args)
    tmp_path, tmp_dir = make_tmp_output_path(result_path)
    count = 0
    try:
        with open(tmp_path, "w") as fp:
            for idx, item in enumerate(items):
                source_index = int(item.get("_source_index", idx))
                seeds = sample_rollout_seeds(args.seed, source_index, num_samples)
                for sample_index, seed in enumerate(seeds):
                    info = make_item_output_info(
                        item, idx, args, seed=seed, sample_index=sample_index,
                    )
                    video_name = os.path.basename(info["video_path"])
                    if video_name in existing_videos:
                        fp.write(json.dumps(
                            make_result_record(
                                item, info["video_path"],
                                seed=seed, sample_index=sample_index, num_samples=num_samples,
                            ),
                            ensure_ascii=False,
                        ) + "\n")
                        count += 1
        os.makedirs(os.path.dirname(result_path), exist_ok=True)
        expected_count = len(items) * num_samples
        if count != expected_count:
            raise RuntimeError(
                f"Inference incomplete: found {count}/{expected_count} output videos; "
                "results.jsonl was not published."
            )
        os.replace(tmp_path, result_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print_info(f"results: {result_path} ({count}/{len(items) * num_samples} videos)")
