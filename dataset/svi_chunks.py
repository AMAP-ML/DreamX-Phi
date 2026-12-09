import math
import random

import numpy as np


SVI_PROPE_REFERENCE_MODES = frozenset({"chunk_first", "video_first"})


def get_svi_prope_reference_context(poses, available_frames, reference_mode):
    """Return the optional global pose reference/normalization context for one SVI video."""
    reference_mode = str(reference_mode).lower()
    if reference_mode not in SVI_PROPE_REFERENCE_MODES:
        raise ValueError(
            "SVI PRoPE reference mode must be one of: "
            f"{sorted(SVI_PROPE_REFERENCE_MODES)}, got {reference_mode!r}."
        )
    if reference_mode == "chunk_first":
        return None, None

    poses = np.asarray(poses, dtype=np.float32)
    available_frames = int(available_frames)
    if poses.ndim != 2 or poses.shape[0] == 0:
        raise ValueError(f"SVI PRoPE poses must be non-empty [T,D], got {poses.shape}.")
    if available_frames <= 0 or available_frames > poses.shape[0]:
        raise ValueError(
            "SVI PRoPE available_frames must be within the pose sequence: "
            f"available={available_frames}, poses={poses.shape[0]}."
        )
    normalization_poses = poses[:available_frames]
    return normalization_poses[0], normalization_poses


def build_svi_chunk_positions(
    available_frames,
    source_fps,
    target_fps,
    chunk_size,
    min_tail_frames=1,
    overlap_frames=1,
):
    """Return overlapping SVI chunk positions in source-frame coordinates.

    Full chunks overlap by ``overlap_frames``. A sequence (or final short remainder) shorter than
    one chunk is temporally interpolated across its complete available interval to ``chunk_size``.

    For the legacy one-frame overlap, ``min_tail_frames`` retains its original raw-remainder
    meaning. For a longer condition overlap, it counts newly introduced frames after that overlap.
    A single-chunk sequence is always kept regardless of the threshold.
    """
    available_frames = int(available_frames)
    source_fps = float(source_fps)
    target_fps = float(target_fps)
    chunk_size = int(chunk_size)
    min_tail_frames = int(min_tail_frames)
    overlap_frames = int(overlap_frames)
    if available_frames <= 0:
        raise ValueError("available_frames must be positive.")
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError("source_fps and target_fps must be positive.")
    if chunk_size < 2 or (chunk_size - 1) % 4 != 0:
        raise ValueError("SVI chunk_size must be 4k+1 and at least 5.")
    if min_tail_frames < 1:
        raise ValueError("min_tail_frames must be at least 1.")
    if overlap_frames < 1 or overlap_frames >= chunk_size:
        raise ValueError("overlap_frames must be in [1, chunk_size).")

    target_frame_count = max(
        1,
        int(round((available_frames - 1) * target_fps / source_fps)) + 1,
    )
    target_positions = np.linspace(
        0.0,
        float(available_frames - 1),
        target_frame_count,
        dtype=np.float64,
    )
    stride = chunk_size - overlap_frames
    num_chunks = max(
        1,
        int(math.ceil(max(target_frame_count - overlap_frames, 0) / stride)),
    )
    chunks = []
    last_tail_frame_count = chunk_size
    for chunk_idx in range(num_chunks):
        start = chunk_idx * stride
        raw_positions = target_positions[start:min(start + chunk_size, target_frame_count)]
        if chunk_idx == num_chunks - 1:
            last_tail_frame_count = (
                len(raw_positions)
                if overlap_frames == 1
                else max(0, len(raw_positions) - overlap_frames)
            )
        if len(raw_positions) < chunk_size:
            if len(raw_positions) == 1:
                positions = np.full(chunk_size, raw_positions[0], dtype=np.float64)
            else:
                positions = np.linspace(
                    raw_positions[0], raw_positions[-1], chunk_size, dtype=np.float64
                )
        else:
            positions = raw_positions
        chunks.append(positions)
    if len(chunks) > 1 and last_tail_frame_count < min_tail_frames:
        chunks.pop()
    return chunks


def build_random_svi_chunk_position(
    available_frames,
    source_fps,
    target_fps,
    chunk_size,
    rng=None,
):
    """Return one fixed-size SVI window whose first frame is sampled from the video.

    Long videos keep the target-FPS timeline intact and select any valid start position. Short
    videos retain the existing SVI behavior of interpolating the complete sequence to one chunk.
    """
    available_frames = int(available_frames)
    source_fps = float(source_fps)
    target_fps = float(target_fps)
    chunk_size = int(chunk_size)
    if available_frames <= 0:
        raise ValueError("available_frames must be positive.")
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError("source_fps and target_fps must be positive.")
    if chunk_size < 2 or (chunk_size - 1) % 4 != 0:
        raise ValueError("SVI chunk_size must be 4k+1 and at least 5.")

    target_frame_count = max(
        1,
        int(round((available_frames - 1) * target_fps / source_fps)) + 1,
    )
    target_positions = np.linspace(
        0.0,
        float(available_frames - 1),
        target_frame_count,
        dtype=np.float64,
    )
    if target_frame_count >= chunk_size:
        rng = random if rng is None else rng
        start = rng.randint(0, target_frame_count - chunk_size)
        return target_positions[start:start + chunk_size]
    if target_frame_count == 1:
        return np.full(chunk_size, target_positions[0], dtype=np.float64)
    return np.linspace(
        target_positions[0],
        target_positions[-1],
        chunk_size,
        dtype=np.float64,
    )


def build_fixed_count_chunk_positions(
    available_frames,
    num_chunks,
    chunk_size,
    overlap_frames=1,
):
    """Map a complete source sequence onto an explicitly requested SVI chunk count."""
    available_frames = int(available_frames)
    num_chunks = int(num_chunks)
    chunk_size = int(chunk_size)
    overlap_frames = int(overlap_frames)
    if available_frames <= 0 or num_chunks <= 0:
        raise ValueError("available_frames and num_chunks must be positive.")
    if overlap_frames < 1 or overlap_frames >= chunk_size:
        raise ValueError("overlap_frames must be in [1, chunk_size).")
    stride = chunk_size - overlap_frames
    total_frames = overlap_frames + num_chunks * stride
    positions = np.linspace(
        0.0, float(available_frames - 1), total_frames, dtype=np.float64
    )
    return [positions[i * stride:i * stride + chunk_size] for i in range(num_chunks)]


def build_padded_svi_chunk_positions(
    frame_count,
    chunk_size,
    overlap_frames=1,
    num_chunks=0,
):
    """Build inference chunks without stretching a partial tail in time.

    Real frame positions stay on the original integer timeline. Any unused suffix in the final
    chunk repeats the last frame, so the recurrent prefix still exactly matches the preceding
    chunk. The assembled output must be cropped back to ``frame_count`` frames.
    """
    frame_count = int(frame_count)
    chunk_size = int(chunk_size)
    overlap_frames = int(overlap_frames)
    num_chunks = int(num_chunks)
    if frame_count <= 0:
        raise ValueError("frame_count must be positive.")
    if chunk_size < 2 or (chunk_size - 1) % 4 != 0:
        raise ValueError("SVI chunk_size must be 4k+1 and at least 5.")
    if overlap_frames < 1 or overlap_frames >= chunk_size:
        raise ValueError("overlap_frames must be in [1, chunk_size).")
    if num_chunks < 0:
        raise ValueError("num_chunks must be non-negative.")

    stride = chunk_size - overlap_frames
    required_chunks = max(
        1,
        int(math.ceil(max(frame_count - overlap_frames, 0) / stride)),
    )
    if num_chunks == 0:
        num_chunks = required_chunks
    elif num_chunks < required_chunks:
        capacity = overlap_frames + num_chunks * stride
        raise ValueError(
            f"num_chunks={num_chunks} can produce only {capacity} frames, "
            f"but poses contain {frame_count}; at least {required_chunks} chunks are required."
        )

    total_frames = overlap_frames + num_chunks * stride
    positions = np.minimum(
        np.arange(total_frames, dtype=np.float64),
        float(frame_count - 1),
    )
    return [positions[i * stride:i * stride + chunk_size] for i in range(num_chunks)]


def interpolate_robotwin_poses(poses, positions):
    """Interpolate [T, 7*A] poses with translation LERP and quaternion NLERP."""
    poses = np.asarray(poses, dtype=np.float32)
    positions = np.asarray(positions, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[-1] % 7 != 0 or poses.shape[0] == 0:
        raise ValueError(f"Expected non-empty poses with shape [T, 7*A], got {poses.shape}.")
    if positions.ndim != 1 or len(positions) == 0:
        raise ValueError("positions must be a non-empty 1D array.")
    if positions.min() < 0 or positions.max() > poses.shape[0] - 1:
        raise ValueError(
            f"Pose positions [{positions.min()}, {positions.max()}] exceed length {poses.shape[0]}."
        )

    lower = np.floor(positions).astype(np.int64)
    upper = np.ceil(positions).astype(np.int64)
    alpha = (positions - lower).astype(np.float32)[:, None]
    output = np.empty((len(positions), poses.shape[-1]), dtype=np.float32)
    for arm_idx in range(poses.shape[-1] // 7):
        offset = arm_idx * 7
        lo = poses[lower, offset:offset + 7]
        hi = poses[upper, offset:offset + 7].copy()
        output[:, offset:offset + 3] = (
            (1.0 - alpha) * lo[:, :3] + alpha * hi[:, :3]
        )

        lo_quat = lo[:, 3:7]
        hi_quat = hi[:, 3:7]
        flip = np.sum(lo_quat * hi_quat, axis=1, keepdims=True) < 0
        hi_quat = np.where(flip, -hi_quat, hi_quat)
        quat = (1.0 - alpha) * lo_quat + alpha * hi_quat
        quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-8)
        output[:, offset + 3:offset + 7] = quat
    return output


def interpolate_scalar_sequence(values, positions):
    values = np.asarray(values, dtype=np.float32)
    positions = np.asarray(positions, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    lower = np.floor(positions).astype(np.int64)
    upper = np.ceil(positions).astype(np.int64)
    alpha = (positions - lower).astype(np.float32)[:, None]
    return (1.0 - alpha) * values[lower] + alpha * values[upper]
