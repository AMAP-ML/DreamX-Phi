#!/usr/bin/env python3
"""Check CUDA BF16 kernels, optional FlashAttention, and inference imports."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _flash_attention_report(torch, load, expected_devices):
    """Execute the project's FA2 varlen path; never accept an SDPA fallback."""
    try:
        flash_attn = load("flash_attn")
        attention_utils = load("videox_fun.models.attention_utils")
    except Exception as exc:
        raise RuntimeError("FlashAttention is required but its CUDA extension could not be imported: " + str(exc)) from exc
    if not getattr(attention_utils, "FLASH_ATTN_2_AVAILABLE", False):
        raise RuntimeError("FlashAttention 2 is required but the project marks it unavailable")
    if not callable(getattr(attention_utils, "flash_attention", None)):
        raise RuntimeError("The project's FlashAttention implementation is unavailable")

    devices = []
    for index in range(expected_devices):
        with torch.cuda.device(index), torch.inference_mode():
            q = torch.randn(1, 32, 2, 128, device=f"cuda:{index}", dtype=torch.bfloat16)
            k = torch.randn(1, 48, 2, 128, device=f"cuda:{index}", dtype=torch.bfloat16)
            v = torch.randn(1, 48, 2, 128, device=f"cuda:{index}", dtype=torch.bfloat16)
            try:
                # Explicit version=2 bypasses neither the CUDA extension nor its errors.
                # The project's flash_attention() has no SDPA fallback.
                actual = attention_utils.flash_attention(q, k, v, version=2)
                torch.cuda.synchronize(index)
            except Exception as exc:
                raise RuntimeError(f"FlashAttention 2 BF16 varlen CUDA forward failed on device {index}: {exc}") from exc
            if tuple(actual.shape) != tuple(q.shape) or actual.dtype != torch.bfloat16:
                raise RuntimeError(f"FlashAttention returned an invalid shape or dtype on device {index}")
            if not torch.isfinite(actual).all().item():
                raise RuntimeError(f"FlashAttention returned non-finite values on device {index}")
            reference = torch.nn.functional.scaled_dot_product_attention(
                q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2),
                dropout_p=0.0, is_causal=False,
            ).transpose(1, 2)
            try:
                torch.testing.assert_close(actual.float(), reference, atol=0.02, rtol=0.05)
            except AssertionError as exc:
                raise RuntimeError(f"FlashAttention numerical check failed on device {index}: {exc}") from exc
            max_abs_diff = float((actual.float() - reference).abs().max().item())
            torch.cuda.synchronize(index)
            devices.append({"index": index, "status": "passed", "q_shape": list(q.shape),
                            "kv_shape": list(k.shape), "dtype": "bfloat16",
                            "max_abs_diff_vs_fp32_sdpa": max_abs_diff,
                            "atol": 0.02, "rtol": 0.05})
            del q, k, v, actual, reference
    return {"tested_backend": "flash_attn_2_varlen_cuda", "version": str(getattr(flash_attn, "__version__", "unknown")),
            "module_path": str(getattr(flash_attn, "__file__", "unknown")),
            "project_flash_attn_2_available": True,
            "project_flash_attn_3_available": bool(getattr(attention_utils, "FLASH_ATTN_3_AVAILABLE", False)),
            "checked_devices": devices}


def collect_report(expected_devices, *, module_loader=None, require_flash_attn=False):
    if expected_devices < 1:
        raise ValueError("expected-devices must be positive")
    load = module_loader or importlib.import_module
    torch = load("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    visible = torch.cuda.device_count()
    if visible < expected_devices:
        raise RuntimeError(f"Expected at least {expected_devices} visible CUDA devices, found {visible}")
    devices = []
    for index in range(expected_devices):
        with torch.cuda.device(index):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError(f"CUDA device {index} does not support BF16")
            x = torch.randn(256, 256, device=f"cuda:{index}", dtype=torch.bfloat16)
            y = x @ x
            torch.cuda.synchronize(index)
            devices.append({"index": index, "name": torch.cuda.get_device_name(index),
                            "memory_bytes": torch.cuda.get_device_properties(index).total_memory,
                            "capability": list(torch.cuda.get_device_capability(index)), "bf16_matmul": "passed"})
            del x, y
    versions = {"torch": str(torch.__version__)}
    for name in ("torchvision", "diffusers", "transformers", "accelerate", "cv2",
                 "safetensors", "omegaconf", "imageio", "sentencepiece", "google.protobuf"):
        module = load(name)
        versions[name] = str(getattr(module, "__version__", "available"))
    load("videox_fun.models.wan_transformer3d_prope")
    load("videox_fun.pipeline.pipeline_wan2_2_flow_ti2v")
    report = {"scope": "CUDA BF16 kernels and module imports only; no checkpoint loading or generation",
              "python": sys.executable, "python_version": sys.version.split()[0],
              "torch_cuda": torch.version.cuda,
              "torch_cxx11_abi": getattr(getattr(torch, "_C", None), "_GLIBCXX_USE_CXX11_ABI", None),
              "visible_devices": visible, "checked_devices": devices,
              "attention_backend": os.environ.get("VIDEOX_ATTENTION_TYPE", "FLASH_ATTENTION"),
              "flash_attn_required": bool(require_flash_attn), "packages": versions}
    if require_flash_attn:
        report["flash_attention"] = _flash_attention_report(torch, load, expected_devices)
        report["scope"] = "CUDA BF16 matmul, FlashAttention 2 varlen forward and imports; no checkpoint loading or generation"
        versions["flash_attn"] = report["flash_attention"]["version"]
    return report


def _publish_report(output, text):
    """Replace a report only after the whole check and serialization succeed."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                         prefix="." + output.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-devices", type=int, default=8)
    parser.add_argument("--require-flash-attn", action="store_true",
                        help="Require a real BF16 FlashAttention 2 varlen CUDA forward and numerical check")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "FLASH_ATTENTION")
        report = collect_report(args.expected_devices, require_flash_attn=args.require_flash_attn)
        text = json.dumps(report, indent=2) + "\n"
        if args.output:
            _publish_report(args.output, text)
        print(text, end="")
        return 0
    except Exception as exc:
        print("H20 environment check failed: " + str(exc), file=sys.stderr)
        if args.output and args.output.exists():
            print("Existing report preserved; it does not describe this failed check: " + str(args.output), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
