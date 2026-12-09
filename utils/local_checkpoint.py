"""Strict loading of complete, local inference checkpoints.

Checkpoint loading never downloads weights and never fills missing tensors. A
training checkpoint must contain the whole configured model, including PRoPE.
"""

import json
from collections.abc import Mapping
from pathlib import Path


def local_path(path, *, directory=False):
    text = str(path)
    if "://" in text:
        raise ValueError(f"Expected a local checkpoint path, received {text!r}")
    resolved = Path(path).expanduser().resolve()
    exists = resolved.is_dir() if directory else resolved.is_file()
    if not exists:
        kind = "directory" if directory else "file"
        raise FileNotFoundError(f"Checkpoint {kind} does not exist: {resolved}")
    return resolved


def load_local_state_dict(path):
    """Read a plain tensor state dictionary, without executable pickle objects."""
    import torch

    path = local_path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"Checkpoint must contain a nonempty tensor state dictionary: {path}")
    invalid = [key for key, value in state.items()
               if not isinstance(key, str) or not isinstance(value, torch.Tensor)]
    if invalid:
        raise ValueError(f"Non-tensor checkpoint entries in {path}: {invalid[:20]}")
    return dict(state)


def load_local_checkpoint_directory(path, weights_name="diffusion_pytorch_model.bin"):
    """Load an explicit model file or the shards named by its local index.

    Only model filenames are considered: unrelated LoRA/optimizer files in the
    same directory must never be folded into the backbone.
    """
    root = local_path(path, directory=True)
    safe_name = str(Path(weights_name).with_suffix(".safetensors"))
    candidates = (weights_name, safe_name + ".index.json", safe_name,
                  weights_name + ".index.json")
    present = [root / name for name in candidates if (root / name).is_file()]
    if len(present) > 1:
        raise ValueError(f"Ambiguous checkpoint: keep one complete weights file or index, found {[p.name for p in present]}")
    selected = present[0] if present else None
    if selected is None:
        raise FileNotFoundError(f"No complete model file or shard index found in {root}; expected {candidates}")
    if not selected.name.endswith(".index.json"):
        return load_local_state_dict(selected)

    with selected.open(encoding="utf-8") as handle:
        index = json.load(handle)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Missing or empty weight_map in {selected}")
    if any(not isinstance(key, str) or not isinstance(value, str)
           for key, value in weight_map.items()):
        raise ValueError(f"weight_map must map tensor names to shard filenames: {selected}")
    state = {}
    for shard in sorted(set(weight_map.values())):
        shard_path = (root / shard).resolve()
        if Path(shard).is_absolute() or not shard_path.is_relative_to(root):
            raise ValueError(f"Shard must be inside the checkpoint directory: {shard!r}")
        shard_state = load_local_state_dict(shard_path)
        expected = {key for key, filename in weight_map.items() if filename == shard}
        actual = set(shard_state)
        if actual != expected:
            raise ValueError(
                f"Shard index mismatch in {shard_path}: missing={sorted(expected - actual)[:20]}, "
                f"unexpected={sorted(actual - expected)[:20]}"
            )
        duplicate = set(state).intersection(shard_state)
        if duplicate:
            raise ValueError(f"Duplicate tensors across shards: {sorted(duplicate)[:20]}")
        state.update(shard_state)
    return state


def load_state_dict_strict(model, state, *, source, assign=False):
    """Validate every model tensor before mutating model weights."""
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatched = [f"{key}: checkpoint={tuple(state[key].shape)}, model={tuple(expected[key].shape)}"
                  for key in sorted(set(state).intersection(expected))
                  if state[key].shape != expected[key].shape]
    if missing or unexpected or mismatched:
        raise ValueError(
            f"Incomplete or incompatible checkpoint {source}: "
            f"missing ({len(missing)})={missing[:30]}; "
            f"unexpected ({len(unexpected)})={unexpected[:30]}; "
            f"shape mismatches ({len(mismatched)})={mismatched[:30]}. "
            "Inference requires all configured model weights; no random initialization is allowed."
        )
    model.load_state_dict(state, strict=True, assign=assign)
    remaining_meta = [key for key, tensor in model.state_dict().items() if tensor.is_meta]
    if remaining_meta:
        raise RuntimeError(f"Unmaterialized checkpoint tensors: {remaining_meta[:30]}")
    return model
