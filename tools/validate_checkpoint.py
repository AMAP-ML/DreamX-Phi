#!/usr/bin/env python3
"""Inspect an exported checkpoint without CUDA, torch, or private services."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jf_world.validation import validate_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--base_model", "--base-model", required=True)
    p.add_argument("--manifest", type=Path, help="Write a portable manifest (absolute paths are excluded)")
    p.add_argument("--sha256", action="store_true", help="Read all listed weights to compute checksums; can take time")
    args = p.parse_args()
    try:
        report = validate_checkpoint(args.checkpoint, args.base_model)
        if args.sha256:
            for root_key, list_key in (("checkpoint", "checkpoint_files"), ("base_model", "base_files")):
                for entry in report[list_key]:
                    digest = hashlib.sha256()
                    with (Path(report[root_key]) / entry["name"]).open("rb") as stream:
                        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                            digest.update(block)
                    entry["sha256"] = digest.hexdigest()
        portable = {key: value for key, value in report.items() if key not in ("checkpoint", "base_model")}
        portable["format_version"] = 1
        portable["model_label"] = "DreamX-Phi ckpt-6000"
        if args.manifest:
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(json.dumps(portable, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(portable, indent=2))
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
