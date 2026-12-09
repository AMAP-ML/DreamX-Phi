"""CUDA inference for the released dual-stream flow + multi-arm PRoPE checkpoint.

Local RGB/encoded-flow media and robot poses are processed in padded SVI chunks.
Each torchrun worker claims independent rollouts from the shared dynamic queue.
"""
import argparse
import os
import shutil
import tempfile

import numpy as np
import torch
from jf_world.pose import process_camera_pose_prope, process_robotwin_multiarm_pose_prope
from dataset.svi_chunks import (
    build_padded_svi_chunk_positions,
    get_svi_prope_reference_context,
    interpolate_robotwin_poses,
    interpolate_scalar_sequence,
)
from utils.svi_error_utils import (
    svi_inference_condition_pixel_frames,
    validate_svi_inference_prefix_video_first_frame_mode,
)
from utils.distributed_inference import DynamicInferenceQueue, get_worker_info
from utils.infer_rollout import (
    resolve_original_frame_crop,
    resolve_num_samples_per_item,
    sample_rollout_seeds,
    split_rollout_work_index,
)

# Shared local media, checkpoint and result I/O.
from jf_world.io import (
    print_info,
    load_items,
    make_item_output_info,
    save_video_tmp_then_move,
    write_jsonl_record,
    make_result_record,
    read_video_tensor,
    read_first_frame_from_video,
    get_video_frame_count,
    tokenizer_source,
    load_flow_stream_state,
    load_flow_lora_state,
    apply_flow_lora,
    setup_device,
    rebuild_results_jsonl,
    scan_existing_outputs,
    sync_result_shard,
    require_local_path,
    SHARD_SYNC_INTERVAL,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser("RoboTwin dual-stream flow + PRoPE inference")
    p.add_argument("--config_path", default="configs/wan2.2/wan_civitai_5b.yaml")
    p.add_argument("--model_name", required=True, help="Wan2.2-TI2V-5B base model directory")
    p.add_argument("--transformer_path", required=True,
                   help="Local flow+PRoPE checkpoint directory (including flow_stream.pt and lora.pt)")
    p.add_argument("--input_dir", required=True,
                   help="JSON/JSONL file or directory with flow_video_path + good/video_path + poses")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_episodes", type=int, default=-1)
    p.add_argument("--prompt_override", default=None)
    p.add_argument("--sample_size", type=int, nargs=2, default=[256, 320])
    p.add_argument("--video_length", type=int, default=81)
    p.add_argument(
        "--svi_conditioning_mode",
        choices=["first_frame", "prefix_half", "first_frame_then_prefix_half"],
        default="first_frame",
        help=(
            "RGB autoregressive condition used by the checkpoint. first_frame keeps the legacy "
            "one-frame overlap; prefix_half fixes floor(T_lat/2) leading latents and overlaps "
            "the corresponding RGB prefix between chunks; first_frame_then_prefix_half uses "
            "only the reference image for chunk 0 and generated prefix-half context thereafter."
        ),
    )
    p.add_argument(
        "--num_chunks",
        type=int,
        default=0,
        help=(
            "SVI clip count. 0 derives the minimum count needed for the pose length; a positive "
            "override must still provide enough output capacity for every pose frame."
        ),
    )
    p.add_argument(
        "--svi_min_tail_frames",
        type=int,
        default=25,
        help=(
            "Deprecated for inference compatibility. Partial tails are always kept, padded by "
            "repeating the last frame, and cropped back to the input pose length."
        ),
    )
    p.add_argument(
        "--chunk_seed_stride",
        type=int,
        default=1,
        help="Seed increment between SVI chunks; non-zero is recommended to avoid repeated clip noise.",
    )
    p.add_argument(
        "--use_svi_anchor",
        action="store_true",
        default=False,
        help="Blend the original RGB first frame into later-chunk I2V conditions (SVI-style identity anchor). Off by default.",
    )
    p.add_argument(
        "--no_svi_anchor",
        action="store_false",
        dest="use_svi_anchor",
        help="Disable original-first-frame anchor blending (default).",
    )
    p.add_argument(
        "--svi_anchor_blend",
        type=float,
        default=0.25,
        help="Blend weight of the original first frame into later-chunk I2V conditions when --use_svi_anchor.",
    )
    p.add_argument(
        "--svi_latent_prefix",
        action="store_true",
        default=False,
        help=(
            "Reuse the previous chunk's final latents directly as the recurrent prefix, skipping "
            "the pixel decode->re-encode round trip. Only the boundary frame is re-encoded as the "
            "first prefix latent to keep the Wan VAE first-frame packing. Requires a prefix_half "
            "recurrent condition; ignored for first_frame mode."
        ),
    )
    p.add_argument(
        "--svi_prefix_video_first_frame",
        action="store_true",
        default=False,
        help=(
            "With a recurrent prefix-half condition, replace its latent 0 with the original "
            "video's first RGB latent. In first_frame_then_prefix_half mode, chunk 0 keeps its "
            "single reference image and the replacement starts from chunk 1. Must match training."
        ),
    )
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=3.0)
    p.add_argument("--shift", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--num_samples_per_item",
        type=int,
        default=1,
        help="Independent rollouts per input item; each uses a distinct random seed.",
    )
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--negative_prompt", default="")
    p.add_argument("--sampler_name", default="Flow", choices=["Flow", "Flow_Unipc", "Flow_DPM++"])
    p.add_argument("--weight_dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--lora_path", default=None,
                   help="Required local LoRA weights; default: lora.pt under transformer_path.")
    p.add_argument("--lora_multiplier", type=float, default=1.0,
                   help="LoRA 强度；1.0 = 训练强度，0 关闭 LoRA delta。")
    p.add_argument(
        "--lora_rgb_only",
        action="store_true",
        help=(
            "仅在 RGB 分支调用中启用实时 LoRA delta；flow 分支使用冻结的"
            " merged/base 权重。必须与训练时 lora_rgb_only 一致。"
        ),
    )
    p.add_argument("--attn_compress", type=int, default=1, help="PRoPE attn_compress，必须与训练一致。")
    p.add_argument("--normalize_mode", default="max_translation",
                   help="位姿平移归一化方式，必须与训练 dataset 配置一致。")
    p.add_argument("--use_multiarm_prope", action="store_true",
                   help="Enable multi-arm PRoPE with a shared reference frame and shared scale.")
    p.add_argument("--num_arm_slots", type=int, default=2,
                   help="Number of fixed multi-arm PRoPE slots; must match the checkpoint.")
    p.add_argument("--multiarm_normalize_mode", type=str, default=None,
                   help="覆盖 multi-arm PRoPE 路径的归一化方式（仅 --use_multiarm_prope 时生效）。"
                        "null=沿用 --normalize_mode（默认 max_translation，与之前行为一致）。"
                        "'motion_amplitude'=按全局运动幅度缩放，恢复右臂运动信号、保留左右几何。"
                        "必须与训练时 multiarm_normalize_mode 一致。")
    p.add_argument(
        "--svi_prope_reference_mode",
        choices=["chunk_first", "video_first"],
        default="chunk_first",
        help=(
            "长视频各 chunk 的 PRoPE 参考系：chunk_first=每个 chunk 首帧；"
            "video_first=整段视频首帧，并使用完整对齐 pose 序列计算归一化尺度。"
        ),
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--output_index_prefix", action="store_true",
                   help="输出文件名前加 000123_ 序号前缀（默认不加）")
    p.add_argument("--ulysses_degree", type=int, default=1)
    p.add_argument("--ring_degree", type=int, default=1)
    return p.parse_args(argv)


def build_cam_emb_from_jsonl(
    item,
    video_length,
    vae_t=4,
    normalize_mode="max_translation",
    use_multiarm_prope=False,
    num_arm_slots=2,
    frame_indices=None,
    svi_prope_reference_mode="chunk_first",
    prope_context_frame_count=None,
):
    """从 jsonl 的 RoboTwin 双臂位姿构造 PRoPE cam_emb dict（每个 tensor 形状 [T_lat, ...]，无 batch 维）。

    与训练 dataset (VideoFlowPropeDataset.get_flow_prope_batch) 用同一个位姿处理函数：
      - use_multiarm_prope=True  → process_robotwin_multiarm_pose_prope（共享参考系+共享尺度）
      - use_multiarm_prope=False → process_camera_pose_prope（legacy dual-arm）
    传入已对齐到 4k+1 的 video_length，保证 T_lat 与 pipeline 的 latent 时间维一致
    （PRoPE 要求 seqlen % cameras == 0，cameras = T_lat = viewmats 的时间维）。
    svi_prope_reference_mode 控制每个 chunk 使用本 chunk 首帧，还是整段视频首帧作为参考。
    """
    poses = np.asarray(item["poses"], dtype=np.float32)
    full_poses = poses
    intrinsic = item.get("intrinsic")
    intrinsic = np.asarray(intrinsic, dtype=np.float32) if intrinsic is not None else None
    if intrinsic is not None and intrinsic.ndim == 1:
        intrinsic = np.tile(intrinsic[None], (poses.shape[0], 1))
    grippers = item.get("grippers")
    grippers = np.asarray(grippers, dtype=np.float32) if grippers is not None else None

    sample_frames = int(video_length)
    sample_frames = sample_frames - ((sample_frames - 1) % vae_t)
    if sample_frames < 5:
        sample_frames = 5
    context_frame_count = (
        full_poses.shape[0]
        if prope_context_frame_count is None
        else int(prope_context_frame_count)
    )
    reference_pose, normalization_pose = get_svi_prope_reference_context(
        full_poses,
        context_frame_count,
        svi_prope_reference_mode,
    )
    if frame_indices is None:
        indices = np.linspace(0, poses.shape[0] - 1, sample_frames, dtype=int)
        chunk_grippers = grippers
    else:
        positions = np.asarray(frame_indices, dtype=np.float64)
        if positions.ndim != 1 or len(positions) != sample_frames:
            raise ValueError(
                f"camera frame_indices must contain {sample_frames} entries, got {positions.shape}."
            )
        if positions.min() < 0 or positions.max() > poses.shape[0] - 1:
            raise ValueError(
                f"camera frame_indices out of range: [{positions.min()}, {positions.max()}] "
                f"vs poses={poses.shape[0]}."
            )
        poses = interpolate_robotwin_poses(poses, positions)
        if intrinsic is not None and intrinsic.ndim == 2 and intrinsic.shape[0] > 1:
            intrinsic = interpolate_scalar_sequence(
                intrinsic,
                np.minimum(positions, intrinsic.shape[0] - 1),
            )
        chunk_grippers = None
        if grippers is not None:
            chunk_grippers = interpolate_scalar_sequence(
                grippers,
                np.minimum(positions, grippers.shape[0] - 1),
            )
            if chunk_grippers.ndim == 1:
                chunk_grippers = chunk_grippers[:, None]
        indices = np.arange(sample_frames, dtype=int)

    if use_multiarm_prope:
        # Multi-arm PRoPE uses a shared reference frame and normalization scale.
        pose_result = process_robotwin_multiarm_pose_prope(
            poses,
            indices,
            num_arm_slots=num_arm_slots,
            normalize_mode=normalize_mode,
            pose_align_mode="sample",
            grippers=chunk_grippers,
            reference_pose=reference_pose,
            normalization_pose=normalization_pose,
        )
    else:
        # Legacy dual-arm PRoPE uses an independent reference and scale per arm.
        pose_result = process_camera_pose_prope(
            poses,
            intrinsic,
            video_indexs=indices,
            width=int(item.get("width", 640)),
            height=int(item.get("height", 480)),
            original_pose_width=int(item.get("width", 640)),
            original_pose_height=int(item.get("height", 480)),
            source_fps=float(item.get("fps", 16)),
            target_fps=float(item.get("fps", 16)),
            cam_method="prope",
            normalize_mode=normalize_mode,
            pose_align_mode="sample",
            reference_pose=reference_pose,
            normalization_pose=normalization_pose,
        )
    return pose_result["camera_condition"]


def setup_models(args):
    device = setup_device(args)
    args.config_path = require_local_path(args.config_path, kind="file")
    args.model_name = require_local_path(args.model_name, kind="directory")
    args.transformer_path = require_local_path(args.transformer_path, kind="directory")
    lora_state = load_flow_lora_state(args.lora_path or args.transformer_path)
    from omegaconf import OmegaConf
    from diffusers import FlowMatchEulerDiscreteScheduler
    from transformers import AutoTokenizer
    from videox_fun.models import AutoencoderKLWan, AutoencoderKLWan3_8, WanT5EncoderModel
    from videox_fun.models.wan_transformer3d_prope import Wan2_2Transformer3DModel
    from videox_fun.models.wan_dual_stream import init_flow_stream, attach_flow_stream_forward
    from videox_fun.pipeline.pipeline_wan2_2_flow_ti2v import Wan2_2FlowTI2VPipeline
    from videox_fun.utils.fm_solvers import FlowDPMSolverMultistepScheduler
    from videox_fun.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    from videox_fun.utils.utils import filter_kwargs

    config = OmegaConf.load(args.config_path)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.weight_dtype]
    # Enable the checkpoint's PRoPE adapter and camera attention branches.
    config["transformer_additional_kwargs"]["add_control_adapter"] = True
    config["transformer_additional_kwargs"]["cam_method"] = "prope"
    config["transformer_additional_kwargs"]["attn_compress"] = args.attn_compress

    print_info(f"Loading PRoPE transformer from: {args.transformer_path}")
    transformer = Wan2_2Transformer3DModel.from_pretrained(
        args.transformer_path,
        transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    ).eval()

    flow_stream = init_flow_stream(transformer)
    flow_info = flow_stream.load_state_dict(load_flow_stream_state(args.transformer_path), strict=False)
    print_info(f"Loaded flow_stream: {flow_info}")
    if flow_info.missing_keys:
        raise RuntimeError(
            f"flow_stream weights not loaded from {args.transformer_path}: "
            f"missing_keys={flow_info.missing_keys}. The flow patch/head would fall back to "
            "untrained transformer copies; aborting to avoid silent quality loss."
        )
    if flow_info.unexpected_keys:
        raise RuntimeError(f"Unexpected flow_stream weights: {flow_info.unexpected_keys}")
    flow_stream.eval()
    # Match training-time dual-stream semantics before attaching the live LoRA network below.
    # In RGB-only mode, the shared transformer blocks bypass LoRA during flow-branch calls.
    attach_flow_stream_forward(
        transformer,
        flow_stream,
        lora_rgb_only=args.lora_rgb_only,
    )
    print_info(f"Dual-stream live LoRA scope: {'RGB only' if args.lora_rgb_only else 'RGB + flow'}")

    VAEClass = {
        "AutoencoderKLWan": AutoencoderKLWan,
        "AutoencoderKLWan3_8": AutoencoderKLWan3_8,
    }[config["vae_kwargs"].get("vae_type", "AutoencoderKLWan")]
    vae = VAEClass.from_pretrained(
        os.path.join(args.model_name, config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source(args.model_name, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")),
        local_files_only=True,
    )
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(args.model_name, config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    ).eval()

    SCH = {
        "Flow": FlowMatchEulerDiscreteScheduler,
        "Flow_Unipc": FlowUniPCMultistepScheduler,
        "Flow_DPM++": FlowDPMSolverMultistepScheduler,
    }[args.sampler_name]
    if args.sampler_name in ("Flow_Unipc", "Flow_DPM++"):
        config["scheduler_kwargs"]["shift"] = 1
    scheduler = SCH(**filter_kwargs(SCH, OmegaConf.to_container(config["scheduler_kwargs"])))

    pipeline = Wan2_2FlowTI2VPipeline(
        transformer=transformer,
        transformer_2=None,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=scheduler,
        flow_stream=flow_stream,
    )
    pipeline.to(device=device)
    pipeline.flow_stream.to(device)

    # The released checkpoint requires this live adapter, including when the
    # caller intentionally chooses a zero multiplier for an ablation.
    pipeline._flow_lora_network = apply_flow_lora(
        pipeline.transformer, lora_state, args.lora_multiplier, device, dtype
    )

    return pipeline, device, vae


def run_inference(args, pipeline, device, vae, items=None):
    all_items = load_items(args) if items is None else items
    args.output_dir = require_local_path(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    worker = get_worker_info()
    rank = worker.rank
    num_samples = resolve_num_samples_per_item(args)
    work_count = len(all_items) * num_samples
    output_names = [
        os.path.basename(make_item_output_info(
            item, idx, args, seed=seed, sample_index=sample_index,
        )["video_path"])
        for idx, item in enumerate(all_items)
        for sample_index, seed in enumerate(sample_rollout_seeds(
            args.seed, int(item.get("_source_index", idx)), num_samples,
        ))
    ]
    if len(set(output_names)) != len(output_names):
        raise ValueError("Input media share output names; enable --output_index_prefix to avoid collisions.")
    print(
        f"[rank {rank}/{worker.world_size}] dynamic inference queue ready: "
        f"{len(all_items)} items x {num_samples} samples = {work_count} jobs",
        flush=True,
    )

    shard_path = os.path.abspath(os.path.join(args.output_dir, f"results_rank{rank:05d}.jsonl"))
    existing_videos = scan_existing_outputs(args.output_dir)
    record_count = 0
    H, W = args.sample_size
    vae_t = vae.config.temporal_compression_ratio
    video_length = int((args.video_length - 1) // vae_t * vae_t) + 1
    initial_condition_pixel_frames, recurrent_condition_pixel_frames = (
        svi_inference_condition_pixel_frames(
            video_length,
            vae_t,
            args.svi_conditioning_mode,
        )
    )
    if args.svi_prefix_video_first_frame:
        validate_svi_inference_prefix_video_first_frame_mode(
            args.svi_conditioning_mode
        )
    chunk_stride = video_length - recurrent_condition_pixel_frames
    use_latent_prefix = args.svi_latent_prefix and recurrent_condition_pixel_frames > 1
    if args.svi_latent_prefix and not use_latent_prefix:
        print_info("svi_latent_prefix ignored: recurrent condition is a single frame (first_frame mode).")
    if args.num_chunks < 0:
        raise ValueError("--num_chunks must be non-negative (0 means auto).")
    print_info(
        "SVI conditioning: "
        f"mode={args.svi_conditioning_mode}, "
        f"initial_condition_rgb_frames={initial_condition_pixel_frames}, "
        f"recurrent_condition_rgb_frames={recurrent_condition_pixel_frames}, "
        f"chunk_stride={chunk_stride}, "
        f"latent_prefix={use_latent_prefix}, "
        f"prefix_video_first_frame={args.svi_prefix_video_first_frame}"
    )

    work_queue = DynamicInferenceQueue(work_count, worker)
    tmp_shard_dir = tempfile.mkdtemp(prefix=f".jf-world-rank{rank}-", dir=args.output_dir)
    tmp_shard_path = os.path.join(tmp_shard_dir, os.path.basename(shard_path))
    shard_fp = open(tmp_shard_path, "w", encoding="utf-8")
    try:
        for work_idx in work_queue.iter_indices():
            idx, sample_index = split_rollout_work_index(work_idx, num_samples)
            item = all_items[idx]
            source_index = int(item.get("_source_index", idx))
            sample_seed = sample_rollout_seeds(args.seed, source_index, num_samples)[sample_index]
            info = make_item_output_info(item, idx, args, seed=sample_seed, sample_index=sample_index)
            source_video = info["source_video"]
            flow_video = info["flow_video"]
            video_path = info["video_path"]
            result_record = make_result_record(
                item, video_path,
                seed=sample_seed, sample_index=sample_index, num_samples=num_samples,
            )
            if source_video is None or flow_video is None:
                raise ValueError(f"Item {info['source_index']} is missing RGB media or flow_video_path.")
            if item.get("poses") is None:
                raise ValueError(f"Item {info['source_index']} is missing poses required for PRoPE.")
            if not args.overwrite and os.path.basename(video_path) in existing_videos:
                write_jsonl_record(shard_fp, result_record)
                record_count += 1
                if record_count % SHARD_SYNC_INTERVAL == 0:
                    sync_result_shard(tmp_shard_path, shard_path)
                print_info(f"already exists, skipped: {video_path}")
                continue

            print(
                f"[rank {rank}] [{idx + 1}/{len(all_items)} "
                f"sample {sample_index + 1}/{num_samples} seed={sample_seed}] {source_video}",
                flush=True,
            )
            first_frame = read_first_frame_from_video(source_video, H, W, device)
            flow_frame_count = get_video_frame_count(flow_video)
            pose_count = len(item["poses"])
            if pose_count <= 0:
                raise ValueError("poses must contain at least one frame.")
            if flow_frame_count < pose_count:
                raise ValueError(
                    f"Encoded flow has {flow_frame_count} frames but poses have {pose_count}; "
                    "flow media and poses must cover the same input timeline."
                )
            chunk_positions = build_padded_svi_chunk_positions(
                pose_count,
                video_length,
                overlap_frames=recurrent_condition_pixel_frames,
                num_chunks=args.num_chunks,
            )
            effective_num_chunks = len(chunk_positions)
            for chunk_idx, frame_positions in enumerate(chunk_positions):
                if len(frame_positions) != video_length:
                    raise RuntimeError(
                        f"SVI chunk {chunk_idx} has {len(frame_positions)} frames; "
                        f"expected exactly {video_length}."
                    )
            padded_output_frames = video_length + (effective_num_chunks - 1) * chunk_stride
            print_info(
                f"   pose_frames={pose_count}, flow_frames={flow_frame_count}, "
                f"num_chunks={effective_num_chunks} x {video_length}, "
                f"initial_condition_frames={initial_condition_pixel_frames}, "
                f"recurrent_condition_frames={recurrent_condition_pixel_frames}, "
                f"stride={chunk_stride}, "
                f"padded_output_frames={padded_output_frames}, "
                f"final_output_frames={pose_count}"
            )
            _nm = args.multiarm_normalize_mode if (args.use_multiarm_prope and args.multiarm_normalize_mode) else args.normalize_mode
            generated_chunks = []
            chunk_start_latents = None
            if args.svi_conditioning_mode == "prefix_half":
                source_frame_count = get_video_frame_count(source_video)
                chunk_start_image = read_video_tensor(
                    source_video,
                    H,
                    W,
                    initial_condition_pixel_frames,
                    device,
                    frame_indices=np.minimum(
                        chunk_positions[0][:initial_condition_pixel_frames],
                        source_frame_count - 1,
                    ),
                )
            else:
                chunk_start_image = first_frame
            item_prompts = item.get("prompts")
            for chunk_idx, frame_positions in enumerate(chunk_positions):
                flow_tensor = read_video_tensor(
                    flow_video,
                    H,
                    W,
                    video_length,
                    device,
                    frame_indices=np.minimum(frame_positions, flow_frame_count - 1),
                )
                cam_emb = build_cam_emb_from_jsonl(
                    item,
                    video_length,
                    vae_t=vae_t,
                    normalize_mode=_nm,
                    use_multiarm_prope=args.use_multiarm_prope,
                    num_arm_slots=args.num_arm_slots,
                    frame_indices=frame_positions,
                    svi_prope_reference_mode=args.svi_prope_reference_mode,
                    prope_context_frame_count=pose_count,
                )
                if isinstance(item_prompts, list) and item_prompts:
                    chunk_prompt = str(item_prompts[chunk_idx % len(item_prompts)])
                else:
                    chunk_prompt = info["prompt"]
                chunk_seed = sample_seed + chunk_idx * args.chunk_seed_stride
                print_info(
                    f"   chunk {chunk_idx + 1}/{effective_num_chunks}: seed={chunk_seed}, "
                    + ", ".join(f"{key}={tuple(value.shape)}" for key, value in cam_emb.items())
                )
                generator = torch.Generator(device=device).manual_seed(chunk_seed)
                pipeline_kwargs = dict(
                    num_frames=video_length,
                    negative_prompt=args.negative_prompt,
                    height=H,
                    width=W,
                    generator=generator,
                    guidance_scale=args.guidance_scale,
                    num_inference_steps=args.num_inference_steps,
                    start_image=chunk_start_image,
                    flow_video=flow_tensor,
                    control_camera_video=cam_emb,
                    shift=args.shift,
                )
                use_video_first_sink = (
                    args.svi_prefix_video_first_frame
                    and (
                        args.svi_conditioning_mode == "prefix_half"
                        or chunk_idx > 0
                    )
                )
                if use_video_first_sink:
                    # anchor_blend=1 performs an exact latent-0 replacement after encoding
                    # the recurrent start_image/start_latents. In mixed mode, chunk 0 already
                    # receives only first_frame and does not need a second anchor encode.
                    pipeline_kwargs["anchor_image"] = first_frame
                    pipeline_kwargs["anchor_blend"] = 1.0
                elif args.use_svi_anchor and chunk_idx > 0:
                    pipeline_kwargs["anchor_image"] = first_frame
                    pipeline_kwargs["anchor_blend"] = args.svi_anchor_blend
                if chunk_start_latents is not None:
                    pipeline_kwargs["start_image"] = None
                    pipeline_kwargs["start_latents"] = chunk_start_latents
                with torch.no_grad():
                    pipeline_output = pipeline(chunk_prompt, **pipeline_kwargs)
                chunk_sample = pipeline_output.videos

                # Chunk 0 may use only the reference image; recurrent chunks carry the complete
                # generated prefix expected by the selected checkpoint mode.
                if use_latent_prefix:
                    # Only the boundary frame goes through the pixel round trip: it must be
                    # re-encoded alone to reproduce the Wan VAE first-latent packing. The
                    # remaining prefix latents are reused from the previous chunk directly.
                    boundary_frame = (
                        chunk_sample[
                            :, :, -recurrent_condition_pixel_frames : -recurrent_condition_pixel_frames + 1
                        ]
                        .mul(2.0)
                        .sub(1.0)
                        .to(device=device, dtype=vae.dtype)
                    )
                    with torch.no_grad():
                        boundary_latent = vae.encode(boundary_frame)[0].mode()
                    reused_latents = pipeline_output.latents[
                        :, :, -(recurrent_condition_pixel_frames // vae_t) :
                    ]
                    chunk_start_latents = torch.cat(
                        [boundary_latent.to(dtype=reused_latents.dtype), reused_latents], dim=2
                    )
                else:
                    chunk_start_image = (
                        chunk_sample[:, :, -recurrent_condition_pixel_frames:]
                        .mul(2.0)
                        .sub(1.0)
                        .to(device)
                    )
                if chunk_idx == 0:
                    generated_chunks.append(chunk_sample)
                else:
                    generated_chunks.append(
                        chunk_sample[:, :, recurrent_condition_pixel_frames:]
                    )
            sample = torch.cat(generated_chunks, dim=2)
            if sample.shape[2] != padded_output_frames:
                raise RuntimeError(
                    f"SVI chunk assembly produced {sample.shape[2]} frames; "
                    f"expected {padded_output_frames}."
                )
            sample = sample[:, :, :pose_count]
            if sample.shape[2] != pose_count:
                raise RuntimeError(
                    f"SVI output contains {sample.shape[2]} frames after cropping; "
                    f"expected pose length {pose_count}."
                )
            output_frame_count = resolve_original_frame_crop(item)
            if output_frame_count is not None:
                sample = sample[:, :, :output_frame_count]
                print_info(
                    f"cropped output to original_num_frames={output_frame_count}"
                )
            save_video_tmp_then_move(sample, video_path, fps=args.fps)
            existing_videos.add(os.path.basename(video_path))
            write_jsonl_record(shard_fp, result_record)
            record_count += 1
            if record_count % SHARD_SYNC_INTERVAL == 0:
                sync_result_shard(tmp_shard_path, shard_path)
            print_info(f"saved: {video_path}")
    finally:
        shard_fp.close()
        try:
            sync_result_shard(tmp_shard_path, shard_path)
        finally:
            shutil.rmtree(tmp_shard_dir, ignore_errors=True)

    # Reached only on success: a failed worker must never publish queue completion.
    print(f"[rank {rank}] finished {work_queue.claimed_count} claimed items", flush=True)
    work_queue.finish()
    if rank == 0:
        rebuild_results_jsonl(args, all_items)


def main(args=None):
    args = parse_args() if args is None else args
    items = load_items(args)
    pipeline, device, vae = setup_models(args)
    run_inference(args, pipeline, device, vae, items=items)


if __name__ == "__main__":
    main()
