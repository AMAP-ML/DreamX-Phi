#!/usr/bin/env bash
set -euo pipefail

H20_ENV_ROOT="${H20_ENV_ROOT:-$HOME/.local/share/DreamX-Phi/envs/h20}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACT_ROOT="${H20_ARTIFACT_ROOT:-$REPO_DIR/validation-artifacts}"
CHECK_DEVICES="${H20_CHECK_DEVICES:-${SINGLE_DEVICE:-0}}"
MARKER_NAME=".dreamx-h20-env"

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'HELP'
用法：bash setup_h20_env.sh [--flash-attn-only]

要求：Linux x86_64、可用的 NVIDIA 驱动/nvidia-smi、conda。
新建独立的 H20_ENV_ROOT（默认 $HOME/.local/share/DreamX-Phi/envs/h20）。
安装 Python 3.10、torch 2.6.0 / torchvision 0.21.0 cu124 和 requirements-h20.txt。
默认增量安装经 SHA256 验证的官方 FlashAttention 2.8.3 wheel。
--flash-attn-only 只向已有环境安装 FlashAttention，不重装 Torch 或其他依赖。
随后运行 pip check、单卡 CUDA/BF16/FlashAttention 内核检查。
无需 conda activate；不会安装驱动或 CUDA Toolkit，不会安装 PEFT。
日志和结果保存在 validation-artifacts/h20_setup_*。
候选环境仍需真实 checkpoint 和 H20 推理验证。
HELP
    exit 0
fi
FLASH_ONLY=0
if [[ "${1:-}" == --flash-attn-only ]]; then FLASH_ONLY=1; shift; fi
(( $# == 0 )) || { printf '无效参数，请使用 --help\n' >&2; exit 2; }
[[ "$H20_ENV_ROOT" == /* && "$ARTIFACT_ROOT" == /* ]] || { printf '环境和日志根目录必须是绝对路径\n' >&2; exit 2; }
unset PYTHONHOME PYTHONPATH LOCAL_RANK RANK WORLD_SIZE
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export VIDEOX_ATTENTION_TYPE="${VIDEOX_ATTENTION_TYPE:-FLASH_ATTENTION}"
cd "$REPO_DIR"
mkdir -p "$ARTIFACT_ROOT"
SETUP_DIR="$(mktemp -d "$ARTIFACT_ROOT/h20_setup_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
printf 'PREPARING\n' > "$SETUP_DIR/setup.status"
on_exit() {
    local code=$?
    if (( code != 0 )); then
        printf 'FAILED\n' > "$SETUP_DIR/setup.status"
        printf '%s\n' "$code" > "$SETUP_DIR/exit_code.txt"
        printf '安装失败，日志：%s/setup.log\n' "$SETUP_DIR" >&2
    fi
}
trap on_exit EXIT
exec > >(tee -a "$SETUP_DIR/setup.log") 2>&1
printf 'H20 环境：%s\n安装记录：%s\n' "$H20_ENV_ROOT" "$SETUP_DIR"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { printf '该候选环境脚本要求 Linux x86_64\n' >&2; exit 2; }
command -v nvidia-smi >/dev/null || { printf '找不到 nvidia-smi，请先确认已分配 GPU 和可用 NVIDIA 驱动\n' >&2; exit 2; }
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv | tee "$SETUP_DIR/nvidia-smi.csv"
printf 'cu124 建议驱动基线为 550.54.14 或更新；较旧驱动的兼容性由后续 CUDA 检查确认。\n'

if [[ -e "$H20_ENV_ROOT" ]]; then
    [[ -d "$H20_ENV_ROOT" && -x "$H20_ENV_ROOT/bin/python" ]] && { (( FLASH_ONLY == 1 )) || [[ -f "$H20_ENV_ROOT/$MARKER_NAME" ]]; } || {
        printf '拒绝修改已有且未经此脚本管理的环境：%s；请指定新的 H20_ENV_ROOT\n' "$H20_ENV_ROOT" >&2
        exit 2
    }
else
    (( FLASH_ONLY == 0 )) || { printf "FlashAttention-only 安装要求已存在的 H20_ENV_ROOT\n" >&2; exit 2; }
    CONDA_BIN="${CONDA_BIN:-${CONDA_EXE:-}}"
    if [[ -z "$CONDA_BIN" ]]; then CONDA_BIN="$(command -v conda || true)"; fi
    [[ -n "$CONDA_BIN" ]] || { printf '找不到 conda；请先配置 conda 或设置 CONDA_BIN 为其可执行文件路径\n' >&2; exit 2; }
    "$CONDA_BIN" create --prefix "$H20_ENV_ROOT" python=3.10 pip -y
    [[ -x "$H20_ENV_ROOT/bin/python" ]] || { printf 'conda 创建后仍找不到目标 Python\n' >&2; exit 1; }
    printf 'DreamX-Phi H20 candidate environment\n' > "$H20_ENV_ROOT/$MARKER_NAME"
fi

PYTHON_BIN="$H20_ENV_ROOT/bin/python"
export PATH="$H20_ENV_ROOT/bin:$PATH"
if (( FLASH_ONLY == 0 )); then
    "$PYTHON_BIN" -m pip install --upgrade pip setuptools wheel
    "$PYTHON_BIN" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    "$PYTHON_BIN" -m pip install -r "$REPO_DIR/requirements-h20.txt"
fi
IFS=',' read -r -a SELECTED_DEVICES <<< "$CHECK_DEVICES"
export CUDA_VISIBLE_DEVICES="$CHECK_DEVICES"
FLASH_CHECK_ARGS=(--expected-devices "${#SELECTED_DEVICES[@]}" --output "$SETUP_DIR/environment.json")
if (( FLASH_ONLY == 1 )) || [[ "$VIDEOX_ATTENTION_TYPE" == FLASH_ATTENTION ]]; then
    FLASH_INSTALL_ARGS=(--wheel-cache "$ARTIFACT_ROOT/flash-attn-wheels" --output "$SETUP_DIR/flash-attn-install.json")
    [[ -z "${FLASH_ATTN_WHEEL:-}" ]] || FLASH_INSTALL_ARGS+=(--wheel "$FLASH_ATTN_WHEEL")
    "$PYTHON_BIN" "$REPO_DIR/tools/install_h20_flash_attn.py" "${FLASH_INSTALL_ARGS[@]}"
    FLASH_CHECK_ARGS+=(--require-flash-attn)
fi
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" "$REPO_DIR/tools/check_h20_env.py" "${FLASH_CHECK_ARGS[@]}"
"$PYTHON_BIN" -m pip list --format=json > "$SETUP_DIR/packages.json"
"$PYTHON_BIN" --version > "$SETUP_DIR/python-version.txt"
printf '0\n' > "$SETUP_DIR/exit_code.txt"
printf 'SUCCEEDED\n' > "$SETUP_DIR/setup.status"
printf '环境安装和检查通过。接下来运行 bash run_h20_infer.sh check，再配置输入并运行 single。\n'
printf '真实模型加载及生成尚未由本安装检查验证。\n'
