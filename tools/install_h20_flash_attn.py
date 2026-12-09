#!/usr/bin/env python3
"""Install the pinned official FA2 wheel without replacing Torch or dependencies."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
import urllib.request

FLASH_VERSION = "2.8.3"
RELEASE_URL = "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
# Official release asset digests, verified at:
# https://github.com/Dao-AILab/flash-attention/releases/expanded_assets/v2.8.3
WHEEL_SHA256 = {
    False: "1c8d2fb083edea3647688fcd4bb21d4641eb01f50359d8fa6200ecd093ba1c54",
    True: "0a6d13b01818ff2758bdb9dc87362c72016303a7c26dd4f497e9e82006744209",
}


def wheel_spec(torch, *, python_version=None, system=None, machine=None):
    py = tuple(python_version or sys.version_info[:2])
    system = system or platform.system()
    machine = machine or platform.machine()
    if system != "Linux" or machine != "x86_64" or py != (3, 10):
        raise RuntimeError("Pinned H20 FlashAttention wheels require Linux x86_64 and Python 3.10")
    if torch.__version__.split("+")[0] != "2.6.0" or torch.version.cuda != "12.4":
        raise RuntimeError("Pinned wheel requires the existing torch 2.6.0 CUDA 12.4 build; Torch will not be replaced")
    abi = bool(torch._C._GLIBCXX_USE_CXX11_ABI)
    name = f"flash_attn-{FLASH_VERSION}+cu12torch2.6cxx11abi{str(abi).upper()}-cp310-cp310-linux_x86_64.whl"
    return {"name": name, "url": RELEASE_URL + name, "sha256": WHEEL_SHA256[abi],
            "torch": str(torch.__version__), "torch_cuda": torch.version.cuda, "cxx11_abi": abi}


def verify_wheel(path, expected):
    digest = _sha256(path)
    if digest != expected:
        raise RuntimeError(f"FlashAttention wheel SHA256 mismatch: {path.name}")
    return digest


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_wheel(spec, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / spec["name"]
    if target.exists():
        verify_wheel(target, spec["sha256"])
        return target
    temporary = target.with_name(target.name + ".part")
    request = urllib.request.Request(spec["url"], headers={"User-Agent": "DreamX-Phi-H20-FlashAttention"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                handle.write(chunk)
        verify_wheel(temporary, spec["sha256"])
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def install(cache_dir, *, wheel=None, output=None):
    import torch
    spec = wheel_spec(torch)
    before_torch = version("torch")
    wheel = Path(wheel).resolve() if wheel else download_wheel(spec, cache_dir)
    if wheel.name != spec["name"]:
        raise RuntimeError("Supplied wheel filename does not match the Python/Torch/CUDA/ABI build")
    verify_wheel(wheel, spec["sha256"])
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--only-binary=:all:", str(wheel)], check=True)
    if version("torch") != before_torch:
        raise RuntimeError("Torch version changed unexpectedly during the FlashAttention-only installation")
    installed_flash = version("flash-attn")
    if installed_flash.split("+")[0] != FLASH_VERSION:
        raise RuntimeError("Installed FlashAttention version does not match the pinned wheel")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    report = {"scope": "Hash-verified wheel installation only; CUDA execution requires check_h20_env.py --require-flash-attn",
              "python": sys.executable, "wheel": str(wheel), "flash_attn_version": installed_flash, **spec}
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-cache", type=Path, default=Path(__file__).resolve().parents[1] / "validation-artifacts/flash-attn-wheels")
    parser.add_argument("--wheel", type=Path, help="Offline copy of the exact pinned official wheel; SHA256 verification remains mandatory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        install(args.wheel_cache, wheel=args.wheel, output=args.output)
        return 0
    except Exception as exc:
        print("H20 FlashAttention installation failed: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
