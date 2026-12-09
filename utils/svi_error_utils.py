"""Shared SVI prefix conditioning helpers used during inference."""
import torch

SVI_CONDITIONING_MODES = frozenset({"first_frame", "prefix_half"})
SVI_INFERENCE_CONDITIONING_MODES = frozenset(
    {*SVI_CONDITIONING_MODES, "first_frame_then_prefix_half"}
)


def svi_condition_latent_frames(num_latent_frames, conditioning_mode):
    """Return the number of leading latent frames treated as fixed RGB condition."""
    num_latent_frames = int(num_latent_frames)
    conditioning_mode = str(conditioning_mode).lower()
    if conditioning_mode not in SVI_CONDITIONING_MODES:
        raise ValueError(
            "SVI conditioning mode must be one of: "
            f"{sorted(SVI_CONDITIONING_MODES)}, got {conditioning_mode!r}."
        )
    if num_latent_frames <= 0:
        raise ValueError("SVI latent frame count must be positive.")
    if conditioning_mode == "first_frame":
        return 1
    if num_latent_frames < 2:
        raise ValueError("SVI prefix_half conditioning requires at least two latent frames.")
    return num_latent_frames // 2

def svi_condition_pixel_frames(
    num_pixel_frames,
    temporal_compression_ratio,
    conditioning_mode,
):
    """Return the RGB prefix length corresponding to the fixed latent prefix."""
    num_pixel_frames = int(num_pixel_frames)
    temporal_compression_ratio = int(temporal_compression_ratio)
    if num_pixel_frames <= 0:
        raise ValueError("SVI pixel frame count must be positive.")
    if temporal_compression_ratio <= 0:
        raise ValueError("SVI temporal compression ratio must be positive.")
    if (num_pixel_frames - 1) % temporal_compression_ratio:
        raise ValueError(
            "SVI pixel frame count must be aligned to the VAE temporal compression ratio: "
            f"frames={num_pixel_frames}, ratio={temporal_compression_ratio}."
        )
    latent_frames = (num_pixel_frames - 1) // temporal_compression_ratio + 1
    condition_latent_frames = svi_condition_latent_frames(
        latent_frames,
        conditioning_mode,
    )
    return 1 + (condition_latent_frames - 1) * temporal_compression_ratio

def svi_inference_condition_pixel_frames(
    num_pixel_frames,
    temporal_compression_ratio,
    conditioning_mode,
):
    """Return the initial and recurrent RGB condition lengths for inference."""
    conditioning_mode = str(conditioning_mode).lower()
    if conditioning_mode not in SVI_INFERENCE_CONDITIONING_MODES:
        raise ValueError(
            "SVI inference conditioning mode must be one of: "
            f"{sorted(SVI_INFERENCE_CONDITIONING_MODES)}, got {conditioning_mode!r}."
        )

    if conditioning_mode == "first_frame_then_prefix_half":
        return (
            svi_condition_pixel_frames(
                num_pixel_frames,
                temporal_compression_ratio,
                "first_frame",
            ),
            svi_condition_pixel_frames(
                num_pixel_frames,
                temporal_compression_ratio,
                "prefix_half",
            ),
        )

    condition_frames = svi_condition_pixel_frames(
        num_pixel_frames,
        temporal_compression_ratio,
        conditioning_mode,
    )
    return condition_frames, condition_frames

def validate_svi_inference_prefix_video_first_frame_mode(conditioning_mode):
    """Require a recurrent prefix-half condition for the video-first latent sink."""
    conditioning_mode = str(conditioning_mode).lower()
    if conditioning_mode not in SVI_INFERENCE_CONDITIONING_MODES:
        raise ValueError(
            "SVI inference conditioning mode must be one of: "
            f"{sorted(SVI_INFERENCE_CONDITIONING_MODES)}, got {conditioning_mode!r}."
        )
    if conditioning_mode == "first_frame":
        raise ValueError(
            "--svi_prefix_video_first_frame requires a recurrent prefix-half condition: "
            "use --svi_conditioning_mode=prefix_half or first_frame_then_prefix_half."
        )

def expand_svi_condition_latents(latents, condition_latents):
    """Pad a leading condition latent sequence and build its fixed-prefix denoising mask."""
    if latents.ndim != 5 or condition_latents.ndim != 5:
        raise ValueError(
            "SVI latents and condition_latents must both have shape [B,C,F,H,W], "
            f"got {tuple(latents.shape)} and {tuple(condition_latents.shape)}."
        )
    if condition_latents.shape[0] not in (1, latents.shape[0]):
        raise ValueError(
            "SVI condition batch must be one or match the latent batch: "
            f"condition={condition_latents.shape[0]}, latents={latents.shape[0]}."
        )
    if (
        condition_latents.shape[1] != latents.shape[1]
        or condition_latents.shape[3:] != latents.shape[3:]
    ):
        raise ValueError(
            "SVI condition channel/spatial shape must match latents: "
            f"condition={tuple(condition_latents.shape)}, latents={tuple(latents.shape)}."
        )
    condition_frames = int(condition_latents.shape[2])
    if condition_frames < 1 or condition_frames >= latents.shape[2]:
        raise ValueError(
            "SVI condition prefix must leave at least one prediction latent frame: "
            f"condition={condition_frames}, latents={latents.shape[2]}."
        )

    condition_latents = condition_latents.to(device=latents.device, dtype=latents.dtype)
    condition_canvas = torch.zeros_like(latents)
    condition_canvas[:, :, :condition_frames] = condition_latents
    denoise_mask = torch.ones(
        1,
        1,
        latents.shape[2],
        latents.shape[3],
        latents.shape[4],
        device=latents.device,
        dtype=latents.dtype,
    )
    denoise_mask[:, :, :condition_frames] = 0
    return condition_canvas, denoise_mask
