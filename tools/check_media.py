#!/usr/bin/env python3
"""Decode public input media and verify dimensions/frame coverage on the CPU."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jf_world.validation import RGB_KEYS, load_input_records, validate_records


def inspect_video(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    count, shape = 0, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if shape is None:
                shape = list(frame.shape[:2])
            elif shape != list(frame.shape[:2]):
                raise ValueError(f"Inconsistent frame dimensions: {path}")
            count += 1
    finally:
        cap.release()
    if not count:
        raise ValueError(f"No decoded frames: {path}")
    return {"frames": count, "height_width": shape}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--video-length", type=int, default=121)
    p.add_argument("--num-chunks", type=int, default=1)
    args = p.parse_args()
    import cv2
    try:
        records = validate_records(load_input_records(args.input), video_length=args.video_length, num_chunks=args.num_chunks)
        report = []
        for item in records:
            source = next(item[key] for key in RGB_KEYS if item.get(key))
            if Path(source).suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
                image = cv2.imread(source)
                if image is None:
                    raise ValueError(f"Cannot decode image: {source}")
                rgb = {"frames": 1, "height_width": list(image.shape[:2])}
            else:
                rgb = inspect_video(source)
            flow = inspect_video(item["flow_video_path"])
            if flow["frames"] < len(item["poses"]):
                raise ValueError(f"Record {item['_source_index']}: flow has {flow['frames']} frames for {len(item['poses'])} poses")
            report.append({"source_index": item["_source_index"], "rgb": rgb, "flow": flow, "pose_frames": len(item["poses"])})
        print(json.dumps(report, indent=2))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
