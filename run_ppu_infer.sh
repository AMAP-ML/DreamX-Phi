#!/usr/bin/env bash
set -euo pipefail

# 设置现有环境和本地模型、输入路径。
# 以下路径也可以通过同名环境变量覆盖。
MODEL_ROOT="${MODEL_ROOT:-$HOME/models/DreamX-Phi}"
# 模型和输入必须是本机可访问的绝对路径。
PPU_ENV_ROOT="${PPU_ENV_ROOT:-$HOME/.local/share/DreamX-Phi/envs/ppu}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-$MODEL_ROOT/Wan2.2-TI2V-5B}"
CKPT_DIR="${CKPT_DIR:-$MODEL_ROOT/ckpt-6000}"
INPUT_JSONL="${INPUT_JSONL:-/path/to/robotwin_121_v2.jsonl}"

# 以下默认值通常不需要修改。每次运行均创建独立目录。
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/dreamx_phi_runs}"
MASTER_PORT="${MASTER_PORT:-30001}"
SINGLE_DEVICE="${SINGLE_DEVICE:-0}"
EIGHT_DEVICES="${EIGHT_DEVICES:-0,1,2,3,4,5,6,7}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="$REPO_DIR/run_ppu_infer.sh"
MODE="${1:-single}"
FOREGROUND=0
RUN_DIR=""
INFER_PID=""

usage() {
    cat <<'HELP'
用法：bash run_ppu_infer.sh [setup|single|eight] [--foreground]

先修改脚本顶部的 PPU_ENV_ROOT、BASE_MODEL_DIR、CKPT_DIR、INPUT_JSONL。
  setup               可选：固定现有包版本后补齐 requirements.txt，不替换厂商 torch。
  single              默认模式：前台运行单卡、第一条真实数据。
  eight               完整数据集、8 卡；预检通过后自动转到后台。
  eight --foreground  完整数据集、8 卡，保持前台运行。
  --help              显示用法，无需配置模型或环境。

每次运行独立保存 infer.log、run.pid、run.status 和 exit_code.txt。
single/eight 不会自动安装依赖、解压环境或下载模型。
HELP
}

die() { printf '错误：%s\n' "$*" >&2; exit 2; }

on_exit() {
    local code=$?
    if [[ -n "$RUN_DIR" && -d "$RUN_DIR" ]] && (( code != 0 )); then
        printf 'FAILED\n' > "$RUN_DIR/run.status"
        printf '%s\n' "$code" > "$RUN_DIR/exit_code.txt"
        printf '运行失败（exit=%s），日志：%s/infer.log\n' "$code" "$RUN_DIR" >&2
    fi
}

stop_inference() {
    local code="$1"
    trap - INT TERM
    if [[ -n "$INFER_PID" ]]; then
        kill -TERM "$INFER_PID" 2>/dev/null || true
        wait "$INFER_PID" 2>/dev/null || true
    fi
    exit "$code"
}

activate_ppu() {
    [[ "$PPU_ENV_ROOT" == /* ]] || die 'PPU_ENV_ROOT 必须是绝对路径'
    export PYTHON_BIN="$PPU_ENV_ROOT/bin/python"
    [[ -x "$PYTHON_BIN" ]] || die "找不到已有 PPU 环境：$PYTHON_BIN"
    unset PYTHONHOME PYTHONPATH LOCAL_RANK RANK WORLD_SIZE
    export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
    export PATH="$PPU_ENV_ROOT/bin:$PATH"
    export NNODES=1 NODE_RANK=0 MASTER_PORT
    if [[ "$MODE" == single ]]; then
        export CUDA_VISIBLE_DEVICES="$SINGLE_DEVICE" NPROC_PER_NODE=1
    else
        export CUDA_VISIBLE_DEVICES="$EIGHT_DEVICES" NPROC_PER_NODE=8
    fi
}

set_infer_args() {
    local input="$INPUT_JSONL" limit=-1
    if [[ "$MODE" == single ]]; then
        input="$RUN_DIR/smoke-input.jsonl"
        limit=1
    fi
    INFER_ARGS=(
        --base_model "$BASE_MODEL_DIR"
        --checkpoint "$CKPT_DIR"
        --input "$input"
        --output "$RUN_DIR"
        --config "$REPO_DIR/configs/ckpt6000.json"
        --max_episodes "$limit"
        --num_samples_per_item 1
        --guidance_scale 3
        --seed 42
    )
}

preflight() {
    local name value
    for name in BASE_MODEL_DIR CKPT_DIR INPUT_JSONL; do
        value="${!name}"
        [[ "$value" == /* ]] || die "$name 必须是绝对路径：$value"
        [[ -e "$value" ]] || die "$name 不存在，请修改脚本顶部配置：$value"
    done
    [[ -d "$BASE_MODEL_DIR" && -d "$CKPT_DIR" ]] || die '两个模型路径都必须是目录'
    [[ "$MASTER_PORT" =~ ^[0-9]{1,5}$ ]] || die 'MASTER_PORT 必须是 1..65535 的整数'
    (( 10#$MASTER_PORT >= 1 && 10#$MASTER_PORT <= 65535 )) || die 'MASTER_PORT 必须是 1..65535 的整数'
    printf 'Python：%s\n可见设备：%s\n' "$PYTHON_BIN" "$CUDA_VISIBLE_DEVICES"
    if ! "$PYTHON_BIN" - <<'PY'
import os
import sys
import torch
import torchvision
import cv2
import omegaconf
import safetensors
from videox_fun.models.wan_transformer3d_prope import Wan2_2Transformer3DModel
from videox_fun.pipeline.pipeline_wan2_2_flow_ti2v import Wan2_2FlowTI2VPipeline

expected = int(os.environ["NPROC_PER_NODE"])
selected = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
if len(selected) != expected or any(not item.strip() for item in selected):
    raise ValueError(f"Expected {expected} device IDs, got {selected}")
print("Python:", sys.executable)
print("Torch:", torch.__version__, "Torchvision:", torchvision.__version__)
print("Device API available:", torch.cuda.is_available())
print("Visible devices:", torch.cuda.device_count())
if not torch.cuda.is_available() or torch.cuda.device_count() < expected:
    raise RuntimeError(f"The PPU environment must expose at least {expected} devices")
PY
    then
        printf '环境检查失败。缺少依赖时先运行：bash run_ppu_infer.sh setup\n' >&2
        printf '若为版本冲突或设备不可见，请保留报错检查已有 PPU 环境。\n' >&2
        return 1
    fi

    "$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path
from jf_world.validation import load_input_records

records = load_input_records(os.environ["INPUT_JSONL"])
output = Path(os.environ["RUN_DIR"]) / "smoke-input.jsonl"
output.write_text(json.dumps(records[0], ensure_ascii=False) + "\n", encoding="utf-8")
print("Input records:", len(records))
print("First-record media paths resolved into:", output)
PY
    set_infer_args
    "$PYTHON_BIN" infer.py "${INFER_ARGS[@]}" --validate-only
    "$PYTHON_BIN" tools/check_media.py --input "$RUN_DIR/smoke-input.jsonl"
    "$PYTHON_BIN" infer.py "${INFER_ARGS[@]}" --dry-run > "$RUN_DIR/planned-config.json"
}

run_inference() {
    set_infer_args
    printf 'RUNNING\n' > "$RUN_DIR/run.status"
    trap 'stop_inference 130' INT
    trap 'stop_inference 143' TERM
    bash scripts/infer.sh "${INFER_ARGS[@]}" &
    INFER_PID=$!
    local code=0
    wait "$INFER_PID" || code=$?
    INFER_PID=""
    (( code == 0 )) || return "$code"
    [[ -s "$RUN_DIR/results.jsonl" ]] || { printf '推理进程退出但缺少非空 results.jsonl\n' >&2; return 1; }
    printf '0\n' > "$RUN_DIR/exit_code.txt"
    printf 'SUCCEEDED\n' > "$RUN_DIR/run.status"
    printf '推理完成，结果：%s/results.jsonl\n' "$RUN_DIR"
}

case "$MODE" in
    --help|-h|help) usage; exit 0 ;;
    setup|single|eight)
        if (( $# > 1 )); then
            [[ "$MODE" == eight && "$#" == 2 && "$2" == --foreground ]] || die '无效参数，使用 --help 查看用法'
            FOREGROUND=1
        fi
        ;;
    __eight_worker)
        [[ "$#" == 2 && "$2" == /* && -f "$2/run.mode" ]] || die '无效的后台运行目录'
        [[ "$(cat "$2/run.mode")" == eight ]] || die '后台运行模式不匹配'
        RUN_DIR="$2"
        MODE=eight
        FOREGROUND=1
        ;;
    *) die '模式必须是 setup、single 或 eight；使用 --help 查看用法' ;;
esac

cd "$REPO_DIR"
if [[ -n "$RUN_DIR" ]]; then
    trap on_exit EXIT
    activate_ppu
    run_inference
    exit 0
fi

activate_ppu
[[ "$OUTPUT_ROOT" == /* ]] || die 'OUTPUT_ROOT 必须是绝对路径'
mkdir -p "$OUTPUT_ROOT"
RUN_DIR="$(mktemp -d "$OUTPUT_ROOT/ckpt6000_${MODE}_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
export RUN_DIR PPU_ENV_ROOT BASE_MODEL_DIR CKPT_DIR INPUT_JSONL OUTPUT_ROOT SINGLE_DEVICE EIGHT_DEVICES
printf '%s\n' "$MODE" > "$RUN_DIR/run.mode"
printf 'PREPARING\n' > "$RUN_DIR/run.status"
printf '%s\n' "$$" > "$RUN_DIR/run.pid"
trap on_exit EXIT
exec > >(tee -a "$RUN_DIR/infer.log") 2>&1
printf '模式：%s\n运行目录：%s\n' "$MODE" "$RUN_DIR"

if [[ "$MODE" == setup ]]; then
    "$PYTHON_BIN" -m pip list --format=freeze > "$RUN_DIR/existing-env-constraints.txt"
    "$PYTHON_BIN" -m pip install -r requirements.txt -c "$RUN_DIR/existing-env-constraints.txt"
    printf '0\n' > "$RUN_DIR/exit_code.txt"
    printf 'SUCCEEDED\n' > "$RUN_DIR/run.status"
    printf '依赖安装完成；接下来运行 bash run_ppu_infer.sh single。\n'
    exit 0
fi

preflight
if [[ "$MODE" == eight && "$FOREGROUND" == 0 ]]; then
    printf 'STARTING\n' > "$RUN_DIR/run.status"
    nohup "$BASH" "$SCRIPT_PATH" __eight_worker "$RUN_DIR" >> "$RUN_DIR/infer.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$RUN_DIR/run.pid"
    printf '已启动后台监督进程 PID：%s\n' "$!"
    printf '查看日志：tail -f %q\n' "$RUN_DIR/infer.log"
    printf '查看状态：cat %q\n' "$RUN_DIR/run.status"
    exit 0
fi

printf '%s\n' "$$" > "$RUN_DIR/run.pid"
run_inference
