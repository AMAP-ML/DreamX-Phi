# DreamX-Phi inference

The `ckpt-6000` preset uses local model weights, a reference image, encoded flow,
and aligned two-arm actions. Each device loads a complete model. The commands
below cover single-machine execution.

## Environment

For NVIDIA H20, use Linux x86_64 with an NVIDIA driver and Conda. Run from the
repository root:

```bash
export H20_ENV_ROOT="$HOME/.local/share/DreamX-Phi/envs/h20"

bash run_h20_infer.sh setup
EIGHT_DEVICES=0 bash run_h20_infer.sh check
```

Setup creates a Python 3.10 environment, installs Torch 2.6.0 / torchvision 0.21.0
with CUDA 12.4 and `requirements-h20.txt`, then checks packages and CUDA/BF16.
The default attention backend is FlashAttention; setup installs the matching
official FlashAttention 2.8.3 wheel with SHA256 verification. These environment
checks do not load model weights.

For an existing compatible H20 environment, `bash run_h20_infer.sh flash-attn-setup`
installs only FlashAttention. Set `VIDEOX_ATTENTION_TYPE=SDPA` before setup and
inference to select PyTorch SDPA instead.

For PPU, use an existing vendor PyTorch environment and set `PPU_ENV_ROOT` to its
absolute path. `bash run_ppu_infer.sh setup` installs `requirements.txt` constrained
by existing package versions; preserve the device-specific Torch build. Use
`run_ppu_infer.sh` in place of `run_h20_infer.sh` for the generation commands below.

## Local assets

The following is a directory convention, not a collection of assets included
with this repository. Obtain compatible weights and real input media separately,
then place them under a local asset root such as `$HOME/DreamX-Phi-assets`:

```text
DreamX-Phi-assets/
├── models/
│   ├── Wan2.2-TI2V-5B/
│   │   ├── Wan2.2_VAE.pth
│   │   ├── models_t5_umt5-xxl-enc-bf16.pth
│   │   └── google/umt5-xxl/          # complete tokenizer files
│   └── ckpt-6000/
│       ├── config.json
│       ├── diffusion_pytorch_model.safetensors
│       ├── flow_stream.pt
│       └── lora.pt
└── inputs/
    └── sample/
        ├── input.jsonl
        ├── images/
        └── flows/
```

A complete safetensors shard set with its index can replace the single
transformer file. Keep all checkpoint components from the same export.
`input.jsonl` contains the text, poses, and grippers; its images and flow videos
belong under `inputs`, separate from the model directories.

Configure the paths for the launchers:

```bash
export DREAMX_ASSET_ROOT="$HOME/DreamX-Phi-assets"
export MODEL_ROOT="$DREAMX_ASSET_ROOT/models"
export BASE_MODEL_DIR="$MODEL_ROOT/Wan2.2-TI2V-5B"
export CKPT_DIR="$MODEL_ROOT/ckpt-6000"
export INPUT_JSONL="$DREAMX_ASSET_ROOT/inputs/sample/input.jsonl"
```

## Input format

Use UTF-8 JSONL with one object per line. Media paths can be relative to the
JSONL file; for example, `images/000000.png` and `flows/000000.mp4`.

| Field | Shape / type | Meaning |
| --- | --- | --- |
| `image` | Path string | Reference RGB image |
| `flow_video_path` | Path string | Training-compatible encoded-flow video |
| `text` | String | Scene or task prompt; may be empty |
| `poses` | Numeric array `[T, 14]` | Left arm followed by right arm |
| `grippers` | Numeric array `[T, 2]` | Left/right gripper scalars |

Each pose row is:

```text
[left_tx, left_ty, left_tz, left_qx, left_qy, left_qz, left_qw,
 right_tx, right_ty, right_tz, right_qx, right_qy, right_qz, right_qw]
```

Quaternion order is **xyzw**. Use consistent coordinates and translation units
for both arms, finite values, and the gripper convention used by the checkpoint.
For an RGB source video, `good_video_path` or `video_path` can replace `image`;
only the first frame is used as the initial observation. Supply one reference
field per record.

Encoded flow is a required second video stream. Inference does not estimate it
from RGB. It must use the checkpoint's flow encoding and match the reference,
poses, and grippers in episode, time sampling, and spatial alignment. An arbitrary
RGB video or flow visualization is not a replacement.

The default segment accepts `1 <= T <= 121`, with at least `T` decoded flow
frames. Short inputs are padded internally and cropped back to their length.
If supplied, `num_frames` must equal the pose count. For a sequence already
padded to 121 frames, retain `num_frames=121` and its `original_num_frames`
metadata so the original short length can be restored.

Optional local file checks:

```bash
"$H20_ENV_ROOT/bin/python" tools/check_media.py --input "$INPUT_JSONL"
"$H20_ENV_ROOT/bin/python" tools/validate_checkpoint.py \
  --base_model "$BASE_MODEL_DIR" --checkpoint "$CKPT_DIR"
```

These inspect media decoding and model-file structure; they do not establish
flow/action alignment or successful model generation.

## Generate video

Run the first input on one device in the foreground:

```bash
SINGLE_DEVICE=0 bash run_h20_infer.sh single
```

For all inputs on eight devices, check all eight and launch:

```bash
EIGHT_DEVICES=0,1,2,3,4,5,6,7 bash run_h20_infer.sh check
EIGHT_DEVICES=0,1,2,3,4,5,6,7 bash run_h20_infer.sh eight
# Keep the run in the foreground:
EIGHT_DEVICES=0,1,2,3,4,5,6,7 bash run_h20_infer.sh eight --foreground
```

Each invocation creates a new directory under `$HOME/dreamx_phi_runs`; set
`OUTPUT_ROOT` to use another absolute directory. It contains `infer.log`,
`run.pid`, `run.status`, `exit_code.txt`, generated videos,
`results_rankNNNNN.jsonl`, the merged `results.jsonl`, and
`resolved_config.json`. A completed run has `run.status=SUCCEEDED` and exit
code `0`. Result `video_path` values are relative to the run directory;
`source_index` identifies the input record.

## Parameters and direct CLI

Defaults are in `configs/ckpt6000.json`:

| Parameter | Default |
| --- | --- |
| Output | 640 × 480, 24 fps, up to 121 frames |
| Sampling | Flow, 50 steps, guidance 3, shift 5 |
| Seed / samples per input | 42 / 1 |
| Precision | BF16 |
| Conditioning | First frame, two-arm PRoPE, `motion_amplitude` normalization |
| LoRA | Checkpoint's `lora.pt`, multiplier 1.0, both streams |
| Output index prefix | `false` |

For parameter overrides, invoke the CLI with a fresh output directory:

```bash
"$H20_ENV_ROOT/bin/python" infer.py \
  --base_model "$BASE_MODEL_DIR" \
  --checkpoint "$CKPT_DIR" \
  --input "$INPUT_JSONL" \
  --output "$DREAMX_ASSET_ROOT/outputs/run-001" \
  --guidance_scale 3 --seed 42
```

`--validate-only` checks local files and the input schema without loading the
model. `--dry-run` prints resolved arguments. See `python infer.py --help` for
other overrides. Record the selected configuration when comparing outputs.
Use a new output directory when changing weights, data, or settings; existing
nonempty videos may otherwise be skipped unless `--overwrite` is supplied.
