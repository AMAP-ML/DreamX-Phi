#!/usr/bin/env python3
"""Public local-file entry point; --help and --dry-run need only Python."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

from jf_world.validation import local_path, load_input_records, validate_checkpoint, validate_records

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "ckpt6000.json"


def parser():
    p = argparse.ArgumentParser(description="DreamX-Phi ckpt-6000 local-file inference (one complete model per GPU)")
    p.add_argument("--base_model", "--base-model", required=True, help="Local Wan2.2 base-model directory")
    p.add_argument("--checkpoint", required=True, help="Local complete ckpt-6000 directory")
    p.add_argument("--input", required=True, help="JSON/JSONL file or directory; media paths are relative to each input file")
    p.add_argument("--output", required=True, help="Dedicated output directory; shared by ranks of this run")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Inference preset JSON")
    for name, kind in (("guidance_scale", float), ("seed", int), ("num_inference_steps", int),
                       ("num_chunks", int), ("num_samples_per_item", int), ("max_episodes", int)):
        flags = list(dict.fromkeys(("--" + name, "--" + name.replace("_", "-"))))
        p.add_argument(*flags, type=kind, default=None)
    p.add_argument("--overwrite", action="store_true", default=None)
    p.add_argument("--validate-only", action="store_true", help="Validate local files and input schema without loading the model")
    p.add_argument("--dry-run", action="store_true", help="Print resolved arguments without opening models or inputs")
    return p


def resolve_args(options):
    defaults = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config = json.loads(options.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Inference config must be a JSON object")
    unknown = set(config) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown inference options: {sorted(unknown)}")
    defaults.update(config)
    for name in ("guidance_scale", "seed", "num_inference_steps", "num_chunks", "num_samples_per_item", "max_episodes", "overwrite"):
        value = getattr(options, name)
        if value is not None:
            defaults[name] = value
    cfg = defaults
    for name in ("use_svi_anchor", "svi_latent_prefix", "svi_prefix_video_first_frame", "lora_rgb_only", "use_multiarm_prope", "overwrite", "output_index_prefix"):
        if type(cfg[name]) is not bool:
            raise ValueError(f"{name} must be a JSON boolean")
    for name in ("negative_prompt", "normalize_mode", "multiarm_normalize_mode"):
        if not isinstance(cfg[name], str):
            raise ValueError(f"{name} must be a string")
    if cfg["prompt_override"] is not None and not isinstance(cfg["prompt_override"], str):
        raise ValueError("prompt_override must be a string or null")
    if type(cfg["chunk_seed_stride"]) is not int or cfg["chunk_seed_stride"] < 0:
        raise ValueError("chunk_seed_stride must be a non-negative integer")
    if not isinstance(cfg["svi_anchor_blend"], (float, int)) or isinstance(cfg["svi_anchor_blend"], bool) or not 0 <= cfg["svi_anchor_blend"] <= 1:
        raise ValueError("svi_anchor_blend must be between 0 and 1")
    for name in ("video_length", "num_inference_steps", "num_samples_per_item", "fps", "attn_compress", "num_arm_slots"):
        if type(cfg[name]) is not int or cfg[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(cfg["num_chunks"]) is not int or cfg["num_chunks"] < 0:
        raise ValueError("num_chunks must be a non-negative integer")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if type(cfg["max_episodes"]) is not int or cfg["max_episodes"] == 0 or cfg["max_episodes"] < -1:
        raise ValueError("max_episodes must be -1 or a positive integer")
    for name in ("guidance_scale", "shift", "lora_multiplier"):
        if isinstance(cfg[name], bool) or not isinstance(cfg[name], (int, float)) or not math.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    shape = cfg["sample_size"]
    if not isinstance(shape, list) or len(shape) != 2 or any(type(x) is not int or x <= 0 or x % 32 for x in shape):
        raise ValueError("sample_size must contain height and width, each a positive multiple of 32")
    if (cfg["video_length"] - 1) % 4:
        raise ValueError("video_length must have the form 4*n+1")
    if cfg["ulysses_degree"] != 1 or cfg["ring_degree"] != 1:
        raise ValueError("This release uses per-GPU sample parallelism; sequence parallelism is unsupported")
    if cfg["use_multiarm_prope"] is not True or cfg["num_arm_slots"] != 2 or cfg["multiarm_normalize_mode"] != "motion_amplitude":
        raise ValueError("ckpt-6000 requires two-arm PRoPE with motion_amplitude normalization")
    if cfg["lora_path"] is not None or cfg["lora_rgb_only"]:
        raise ValueError("ckpt-6000 uses its own lora.pt on both streams; separate LoRA and RGB-only mode are unsupported")
    if cfg["weight_dtype"] not in ("float16", "bfloat16", "float32"):
        raise ValueError("Invalid weight_dtype")
    if cfg["sampler_name"] not in ("Flow", "Flow_Unipc", "Flow_DPM++"):
        raise ValueError("Invalid sampler_name")
    if cfg["svi_conditioning_mode"] not in ("first_frame", "prefix_half", "first_frame_then_prefix_half"):
        raise ValueError("Invalid svi_conditioning_mode")
    if cfg["svi_prope_reference_mode"] not in ("chunk_first", "video_first"):
        raise ValueError("Invalid svi_prope_reference_mode")
    if cfg["svi_prefix_video_first_frame"] and cfg["svi_conditioning_mode"] == "first_frame":
        raise ValueError("svi_prefix_video_first_frame requires recurrent prefix-half conditioning")
    cfg.update({
        "config_path": str(ROOT / "configs" / "wan2.2" / "wan_civitai_5b.yaml"),
        "model_name": str(local_path(options.base_model)),
        "transformer_path": str(local_path(options.checkpoint)),
        "input_dir": str(local_path(options.input)),
        "output_dir": str(local_path(options.output)),
    })
    return argparse.Namespace(**cfg)


def main(argv=None):
    p = parser()
    options = p.parse_args(argv)
    try:
        args = resolve_args(options)
        if options.dry_run:
            if int(os.environ.get("RANK", "0")) == 0:
                print(json.dumps(vars(args), indent=2, ensure_ascii=False))
            return 0
        report = validate_checkpoint(args.transformer_path, args.model_name)
        records = load_input_records(args.input_dir)
        if args.max_episodes > 0:
            records = records[:args.max_episodes]
        validate_records(records, video_length=args.video_length, num_chunks=args.num_chunks)
        if options.validate_only:
            report["input_records"] = len(records)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        (output / "resolved_config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")
    from jf_world.runtime import main as run_inference
    run_inference(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
