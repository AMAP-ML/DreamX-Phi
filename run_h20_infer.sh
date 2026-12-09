#!/usr/bin/env bash
set -euo pipefail
set +x

# 配置本地环境、模型和输入路径。
H20_ENV_ROOT="${H20_ENV_ROOT:-$HOME/.local/share/DreamX-Phi/envs/h20}"
INPUT_JSONL="${INPUT_JSONL:-/path/to/robotwin_121_v2.jsonl}"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models/DreamX-Phi}"

SINGLE_DEVICE="${SINGLE_DEVICE:-0}"
EIGHT_DEVICES="${EIGHT_DEVICES:-0,1,2,3,4,5,6,7}"
VIDEOX_ATTENTION_TYPE="${VIDEOX_ATTENTION_TYPE:-FLASH_ATTENTION}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-single}"

usage() {
    cat <<'HELP'
用法：bash run_h20_infer.sh [模式] [--foreground]
  setup           创建独立 NVIDIA CUDA 环境并检查（需要 conda 和驱动）。
  flash-attn-setup 只向已有 H20 环境安装和验证 FlashAttention。
  check           检查选定卡的 BF16、FlashAttention（默认）和模块导入。
  single          默认：单卡前台生成第一条真实样本。
  eight           8 卡后台推理全部输入；--foreground 可保持前台。

修改顶部 H20_ENV_ROOT、INPUT_JSONL；MODEL_ROOT 默认 $HOME/models/DreamX-Phi。
模型目录可通过 CKPT_DIR、BASE_MODEL_DIR 覆盖。无需 conda activate。
HELP
}

case "$MODE" in
    --help|-h|help) usage; exit 0 ;;
    setup|flash-attn-setup|check|single) (( $# <= 1 )) || { usage >&2; exit 2; } ;;
    eight) if (( $# > 1 )); then [[ "$#" == 2 && "$2" == --foreground ]] || { usage >&2; exit 2; }; fi ;;
    *) usage >&2; exit 2 ;;
esac
[[ "$H20_ENV_ROOT" == /* && "$MODEL_ROOT" == /* ]] || { printf 'H20_ENV_ROOT 和 MODEL_ROOT 必须是绝对路径\n' >&2; exit 2; }
export H20_ENV_ROOT MODEL_ROOT SINGLE_DEVICE EIGHT_DEVICES VIDEOX_ATTENTION_TYPE
unset PYTHONHOME PYTHONPATH LOCAL_RANK RANK WORLD_SIZE
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
cd "$REPO_DIR"

if [[ "$MODE" == setup ]]; then exec bash "$REPO_DIR/setup_h20_env.sh"; fi
if [[ "$MODE" == flash-attn-setup ]]; then exec bash "$REPO_DIR/setup_h20_env.sh" --flash-attn-only; fi
[[ -x "$H20_ENV_ROOT/bin/python" ]] || { printf '找不到 H20 Python，请先运行 bash run_h20_infer.sh setup\n' >&2; exit 2; }
SELECTED_H20_ENV_ROOT="$H20_ENV_ROOT"
activate_h20() {
    export H20_ENV_ROOT="$SELECTED_H20_ENV_ROOT"
    export PPU_ENV_ROOT="$H20_ENV_ROOT"
    export PYTHON_BIN="$H20_ENV_ROOT/bin/python"
    export PATH="$H20_ENV_ROOT/bin:$PATH"
    export NNODES=1 NODE_RANK=0
}
activate_h20

case "$MODE" in
    check)
        IFS=',' read -r -a SELECTED_DEVICES <<< "$EIGHT_DEVICES"
        export CUDA_VISIBLE_DEVICES="$EIGHT_DEVICES"
        FLASH_CHECK_ARGS=(--expected-devices "${#SELECTED_DEVICES[@]}")
        [[ "$VIDEOX_ATTENTION_TYPE" != FLASH_ATTENTION ]] || FLASH_CHECK_ARGS+=(--require-flash-attn)
        exec "$PYTHON_BIN" "$REPO_DIR/tools/check_h20_env.py" "${FLASH_CHECK_ARGS[@]}"
        ;;
esac

export CKPT_DIR="${CKPT_DIR:-$MODEL_ROOT/ckpt-6000}"
export BASE_MODEL_DIR="${BASE_MODEL_DIR:-$MODEL_ROOT/Wan2.2-TI2V-5B}"
export INPUT_JSONL
if [[ "$MODE" == eight && "$#" == 2 ]]; then exec bash "$REPO_DIR/run_ppu_infer.sh" eight --foreground; fi
exec bash "$REPO_DIR/run_ppu_infer.sh" "$MODE"
