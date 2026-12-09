"""Helpers for generating multiple seeded rollouts per inference item."""

import random

_SEED_MOD = 2**31


def resolve_num_samples_per_item(args) -> int:
    n = int(getattr(args, "num_samples_per_item", 1) or 1)
    if n < 1:
        raise ValueError(f"--num_samples_per_item must be >= 1, got {n}")
    return n


def sample_rollout_seeds(base_seed, source_index, num_samples):
    """Return distinct generation seeds for one input item.

    ``num_samples == 1`` keeps ``base_seed`` so existing single-sample jobs stay
    bit-identical. Otherwise seeds are drawn from an item-local RNG seeded by
    ``(base_seed, source_index)`` so reruns and skip-existing resume match.
    """
    num_samples = int(num_samples)
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    base_seed = int(base_seed)
    if num_samples == 1:
        return [base_seed]
    rng = random.Random((base_seed & 0xFFFFFFFF) + (int(source_index) + 1) * 1_000_003)
    seeds = []
    used = set()
    while len(seeds) < num_samples:
        seed = rng.randrange(_SEED_MOD)
        if seed not in used:
            used.add(seed)
            seeds.append(seed)
    return seeds


def split_rollout_work_index(work_idx, num_samples):
    return work_idx // num_samples, work_idx % num_samples


def rollout_name_suffix(seed, sample_index, num_samples):
    if int(num_samples) <= 1 or seed is None:
        return ""
    return f"_n{int(sample_index):02d}_seed{int(seed)}"


def resolve_original_frame_crop(item):
    """Return the requested output crop for 121-frame padded input records."""
    try:
        num_frames = int(item.get("num_frames"))
        original_num_frames = int(item.get("original_num_frames"))
    except (AttributeError, TypeError, ValueError):
        return None

    if num_frames == 121 and 0 < original_num_frames < num_frames:
        return original_num_frames
    return None
