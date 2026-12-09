"""Inference-only RoboTwin PRoPE pose transforms.

Quaternion ordering, normalization, shared reference frames and latent-frame
sampling are preserved from the training implementation.
"""
import numpy as np
import torch
from einops import rearrange


def quaternion_to_matrix(quaternions, eps: float = 1e-8):
    """
    Convert 4-dimensional quaternions to 3x3 rotation matrices.

    Reference:
        https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py
    """

    # Order changed to match scipy format: (i, j, k, r)
    i, j, k, r = torch.unbind(quaternions, dim=-1)
    two_s = 2 / ((quaternions * quaternions).sum(dim=-1) + eps)

    # Construct rotation matrix elements using quaternion algebra
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),  # R[0,0]
            two_s * (i * j - k * r),  # R[0,1]
            two_s * (i * k + j * r),  # R[0,2]
            two_s * (i * j + k * r),  # R[1,0]
            1 - two_s * (i * i + k * k),  # R[1,1]
            two_s * (j * k - i * r),  # R[1,2]
            two_s * (i * k - j * r),  # R[2,0]
            two_s * (j * k + i * r),  # R[2,1]
            1 - two_s * (i * i + j * j),  # R[2,2]
        ),
        -1,
    )
    return rearrange(o, "... (i j) -> ... i j", i=3, j=3)

def pose7_to_c2w(pose):
    """Convert [tx, ty, tz, qx, qy, qz, qw] c2w poses to 4x4 matrices."""
    if type(pose) == np.ndarray:
        pose = torch.tensor(pose)
    if len(pose.shape) == 1:
        pose = pose[None]
    c2w_matrix = torch.zeros((*list(pose.shape)[:-1], 4, 4), device=pose.device, dtype=pose.dtype)
    c2w_matrix[..., :3, 3] = pose[..., :3]
    c2w_matrix[..., :3, :3] = quaternion_to_matrix(pose[..., 3:])
    c2w_matrix[..., 3, 3] = 1.0
    return c2w_matrix

def align_to_latent_frames(data, num_original_frames, vae_downscale_t=4):
    latent_frame_count = 1 + (num_original_frames - 1) // vae_downscale_t
    max_idx = data.shape[0] - 1
    aligned_indices = [0] + [min(1 + vae_downscale_t * i, max_idx) for i in range(latent_frame_count - 1)]
    return data[aligned_indices]

def normalize_c2w_translation(c2ws, normalize_mode=None):
    if normalize_mode is None:
        return c2ws
    if normalize_mode == 'motion_amplitude':
        # multiarm-specific mode; per-arm (legacy) path has no inter-arm offset, so
        # it is equivalent to max_translation here.
        normalize_mode = 'max_translation'
    if normalize_mode == 'max_translation':
        translation_norms = c2ws[:, :3, 3].norm(dim=-1)
        max_translation = translation_norms.max()
        if max_translation > 1e-6:
            c2ws[:, :3, 3] = c2ws[:, :3, 3] / max_translation
        return c2ws
    if normalize_mode == 'camera_center':
        w2cs = _invert_SE3(c2ws)
        w2cs = camera_center_normalization(w2cs, nframe=c2ws.shape[0], camera_scale=1.0, is_w2c=True)
        return torch.linalg.inv(w2cs)
    if normalize_mode == 'soft_saturation':
        translation = c2ws[:, :3, 3]
        translation_norm_sq = (translation * translation).sum(dim=-1, keepdim=True)
        scaling_factor = 1.0 / torch.sqrt(1.0 + translation_norm_sq)
        c2ws[:, :3, 3] = translation * scaling_factor
        return c2ws
    if normalize_mode == 'log_compression':
        translation = c2ws[:, :3, 3]
        translation_norm = translation.norm(dim=-1, keepdim=True)
        scaling_factor = torch.where(
            translation_norm > 1e-6,
            torch.log1p(translation_norm) / translation_norm,
            torch.ones_like(translation_norm),
        )
        c2ws[:, :3, 3] = translation * scaling_factor
        return c2ws
    if normalize_mode == 'percentile_clamp':
        translation = c2ws[:, :3, 3]
        translation_norm = translation.norm(dim=-1)
        percentile_95 = torch.quantile(translation_norm, 0.95)
        scale = percentile_95 if percentile_95 > 1e-6 else torch.tensor(1.0, device=c2ws.device, dtype=c2ws.dtype)
        c2ws[:, :3, 3] = (translation / scale).clamp(-2.0, 2.0)
        return c2ws
    if normalize_mode == 'global_std':
        c2ws[:, :3, 3] = c2ws[:, :3, 3] / 1.45
        return c2ws
    if normalize_mode == 'global_std_soft':
        translation = c2ws[:, :3, 3] / 1.45
        translation_norm_sq = (translation * translation).sum(dim=-1, keepdim=True)
        scaling_factor = 1.0 / torch.sqrt(1.0 + 0.25 * translation_norm_sq)
        c2ws[:, :3, 3] = translation * scaling_factor
        return c2ws
    raise ValueError(f"Unknown normalize_mode: {normalize_mode}. "
                     f"Supported: None, 'max_translation', 'camera_center', "
                     f"'soft_saturation', 'log_compression', 'percentile_clamp', "
                     f"'global_std', 'global_std_soft'")

def _invert_SE3(transforms: torch.Tensor) -> torch.Tensor:
    """Invert a 4x4 SE(3) matrix."""
    assert transforms.shape[-2:] == (4, 4)
    Rinv = transforms[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(transforms)
    out[..., :3, :3] = Rinv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rinv, transforms[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out

def camera_center_normalization(w2c, nframe, camera_scale=1.0, is_w2c=False):
    # copy from SEVA, w2c: [BF, 4, 4]
    # ensure the first view is eye matrix
    w2c = w2c.float()
    c2w_view0 = w2c[::nframe].inverse()  # [B,4,4]
    c2w_view0 = c2w_view0.repeat_interleave(nframe, dim=0)  # [BF,4,4]
    if is_w2c: # BUGFIX, w2c should be right multiplied by c2w_view0
        w2c = w2c @ c2w_view0
    else: # this is a bug for 'w2c' to keep consistency with previous version
        w2c = c2w_view0 @ w2c

    # camera centering
    c2w = torch.linalg.inv(w2c)
    camera_dist_2med = torch.norm(c2w[:, :3, 3] - c2w[:, :3, 3].median(0, keepdim=True).values, dim=-1)
    valid_mask = camera_dist_2med <= torch.clamp(torch.quantile(camera_dist_2med, 0.97) * 10, max=1e6)
    c2w[:, :3, 3] -= c2w[valid_mask, :3, 3].mean(0, keepdim=True)
    w2c = torch.linalg.inv(c2w)

    # camera normalization
    camera_dists = c2w[:, :3, 3].clone()
    translation_scaling_factor = (
        camera_scale
        if torch.isclose(
            torch.norm(camera_dists[0]),
            torch.zeros(1, dtype=camera_dists.dtype, device=camera_dists.device),
            atol=1e-5,
        ).any()
        else (camera_scale / torch.norm(camera_dists[0]))
    )
    w2c[:, :3, 3] *= translation_scaling_factor
    c2w[:, :3, 3] *= translation_scaling_factor

    return w2c

def process_robotwin_dual_pose_prope(pose, video_indexs, device='cpu', dtype=torch.float32,
                                     normalize_mode=None, pose_align_mode='sample',
                                     vae_downscale_t=4, reference_pose=None,
                                     normalization_pose=None):
    """
    Build RoboTwin-style dual-arm PRoPE conditions.

    Expected pose format per frame:
      [left_tx,left_ty,left_tz,left_qx,left_qy,left_qz,left_qw,
       right_tx,right_ty,right_tz,right_qx,right_qy,right_qz,right_qw]

    The output mirrors RoboTwinDataset: viewmats is an identity fallback and
    left_viewmats/right_viewmats hold the dual-arm end-effector conditions.
    """
    if pose_align_mode is None:
        pose_align_mode = 'sample'
    if pose_align_mode != 'sample':
        raise ValueError("RoboTwin dual-arm jsonl poses only support pose_align_mode='sample'.")

    pose = np.asarray(pose, dtype=np.float32)
    if pose.ndim != 2 or pose.shape[-1] != 14:
        raise ValueError(f"RoboTwin dual-arm poses must have shape [T, 14], got {pose.shape}.")

    indices = np.asarray(list(video_indexs), dtype=np.int64)
    if len(indices) == 0:
        raise ValueError("video_indexs must not be empty.")
    if indices.min() < 0 or indices.max() >= pose.shape[0]:
        raise IndexError(
            f"video_indexs range [{indices.min()}, {indices.max()}] exceeds pose length {pose.shape[0]}."
        )

    selected_pose = torch.as_tensor(pose[indices], dtype=dtype, device=device)
    left_abs_c2ws = pose7_to_c2w(selected_pose[:, :7])
    right_abs_c2ws = pose7_to_c2w(selected_pose[:, 7:])
    if reference_pose is None:
        left_reference_w2c = _invert_SE3(left_abs_c2ws[0:1])
        right_reference_w2c = _invert_SE3(right_abs_c2ws[0:1])
    else:
        reference_pose = np.asarray(reference_pose, dtype=np.float32)
        if reference_pose.ndim == 2 and reference_pose.shape[0] == 1:
            reference_pose = reference_pose[0]
        if reference_pose.shape != (14,):
            raise ValueError(
                f"RoboTwin dual-arm reference_pose must have shape [14], got {reference_pose.shape}."
            )
        reference = torch.as_tensor(reference_pose, dtype=dtype, device=device)
        left_reference_w2c = _invert_SE3(pose7_to_c2w(reference[:7]))
        right_reference_w2c = _invert_SE3(pose7_to_c2w(reference[7:]))
    left_c2ws = left_reference_w2c @ left_abs_c2ws
    right_c2ws = right_reference_w2c @ right_abs_c2ws

    # RoboTwinDataset defaults to max_translation normalization for endpose.
    effective_normalize_mode = 'max_translation' if normalize_mode is None else normalize_mode
    if normalization_pose is not None and effective_normalize_mode in {'max_translation', 'motion_amplitude'}:
        normalization_pose = np.asarray(normalization_pose, dtype=np.float32)
        if normalization_pose.ndim != 2 or normalization_pose.shape[-1] != 14:
            raise ValueError(
                "RoboTwin dual-arm normalization_pose must have shape [T,14], "
                f"got {normalization_pose.shape}."
            )
        context = torch.as_tensor(normalization_pose, dtype=dtype, device=device)
        left_context = left_reference_w2c @ pose7_to_c2w(context[:, :7])
        right_context = right_reference_w2c @ pose7_to_c2w(context[:, 7:])
        for c2ws, context_c2ws in (
            (left_c2ws, left_context),
            (right_c2ws, right_context),
        ):
            scale = context_c2ws[:, :3, 3].norm(dim=-1).max()
            if scale > 1e-6:
                c2ws[:, :3, 3] = c2ws[:, :3, 3] / scale
    else:
        left_c2ws = normalize_c2w_translation(left_c2ws, effective_normalize_mode)
        right_c2ws = normalize_c2w_translation(right_c2ws, effective_normalize_mode)

    left_viewmats = _invert_SE3(left_c2ws)
    right_viewmats = _invert_SE3(right_c2ws)
    left_viewmats = align_to_latent_frames(left_viewmats, len(indices), vae_downscale_t)
    right_viewmats = align_to_latent_frames(right_viewmats, len(indices), vae_downscale_t)

    latent_frame_count = left_viewmats.shape[0]
    identity_viewmats = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).expand(
        latent_frame_count, -1, -1
    ).clone()
    return {
        'cam_params': [],
        'camera_condition': {
            'viewmats': identity_viewmats,
            'left_viewmats': left_viewmats,
            'right_viewmats': right_viewmats,
        },
    }

def _normalize_multiarm_translation(
    arm_c2ws,
    normalize_mode,
    normalization_arm_c2ws=None,
):
    """Translation normalization shared across arms (preserves inter-arm relative scale).

    arm_c2ws: list of [T, 4, 4]. For 'max_translation' the scale is the max translation norm
    over ALL arms jointly (not per-arm), so the relative size of each arm's motion is kept.
    normalization_arm_c2ws optionally supplies a longer sequence used only to calculate the
    shared scale. Other modes fall back to per-arm normalization (kept for compatibility)."""
    if normalize_mode is None:
        return arm_c2ws
    normalization_arm_c2ws = normalization_arm_c2ws or arm_c2ws
    if len(normalization_arm_c2ws) != len(arm_c2ws):
        raise ValueError(
            "normalization_arm_c2ws must contain the same number of arms as arm_c2ws."
        )
    if normalize_mode == 'max_translation':
        all_t = torch.cat([c[:, :3, 3] for c in normalization_arm_c2ws], dim=0)
        max_t = all_t.norm(dim=-1).max()
        if max_t > 1e-6:
            arm_c2ws = [c.clone() for c in arm_c2ws]
            for c in arm_c2ws:
                c[:, :3, 3] = c[:, :3, 3] / max_t
        return arm_c2ws
    if normalize_mode == 'motion_amplitude':
        # Scale by global motion amplitude (max |t - t[0]| across all arms) instead of absolute
        # max translation. Under the shared left-arm reference frame the right arm carries a large
        # constant base-to-base offset; absolute-max normalization lets that offset dominate the
        # denominator and compresses the right-arm motion ~2.8x. Motion-amplitude scaling restores
        # the motion to ~[0,1] while preserving the inter-arm offset (geometry).
        motions = [c[:, :3, 3] - c[:1, :3, 3] for c in normalization_arm_c2ws]
        mot_scale = max(m.norm(dim=-1).max() for m in motions)
        if mot_scale > 1e-6:
            arm_c2ws = [c.clone() for c in arm_c2ws]
            for c in arm_c2ws:
                c[:, :3, 3] = c[:, :3, 3] / mot_scale
        return arm_c2ws
    return [normalize_c2w_translation(c, normalize_mode) for c in arm_c2ws]

def process_robotwin_multiarm_pose_prope(pose, video_indexs, num_arm_slots=4, device='cpu',
                                         dtype=torch.float32, normalize_mode=None,
                                         pose_align_mode='sample', vae_downscale_t=4,
                                         grippers=None, reference_pose=None,
                                         normalization_pose=None):
    """Generic multi-arm PRoPE conditions: shared reference frame + shared scale + K slots + mask.

    pose: [T, 7*A], A arms, each 7-dim [tx,ty,tz,qx,qy,qz,qw] (A=1 single-arm, A=2 dual, A=N).
    grippers (optional): [T, A] per-arm gripper open/close scalars, aligned to the same latent
      frames as arm_viewmats and returned as arm_grippers [K, T_lat] (empty slots padded with 0).
    reference_pose (optional): [7*A] absolute pose used as the shared slot-0 reference.
    normalization_pose (optional): [T_context, 7*A] sequence used to calculate a stable scale
      shared by all chunks from the same video.

    Difference vs process_robotwin_dual_pose_prope:
      - All arms are expressed relative to ONE shared reference (slot-0 arm's first frame) and
        share a single translation scale, so the inter-arm relative geometry (and hence left/right
        identity vs. the image) is preserved, instead of each arm being normalized to its own
        first frame (which made left/right a permutation-symmetric label).
      - Output is K=num_arm_slots fixed slots + arm_mask, giving a single interface for 1/2/N arms.

    Returns camera_condition = {'arm_viewmats': [K, T_lat, 4, 4], 'arm_mask': [K],
    'arm_grippers': [K, T_lat]} (arm_grippers only when grippers is given) with empty slots
    filled by identity (mask=0).
    """
    if pose_align_mode is None:
        pose_align_mode = 'sample'
    if pose_align_mode != 'sample':
        raise ValueError("multi-arm jsonl poses only support pose_align_mode='sample'.")

    pose = np.asarray(pose, dtype=np.float32)
    if pose.ndim != 2 or pose.shape[-1] % 7 != 0:
        raise ValueError(f"multi-arm poses must have shape [T, 7*A], got {pose.shape}.")
    num_arms = pose.shape[-1] // 7
    if num_arms < 1:
        raise ValueError("multi-arm poses need at least one arm (7 dims).")
    if num_arm_slots < 1:
        raise ValueError("num_arm_slots must be >= 1.")

    indices = np.asarray(list(video_indexs), dtype=np.int64)
    if len(indices) == 0:
        raise ValueError("video_indexs must not be empty.")
    if indices.min() < 0 or indices.max() >= pose.shape[0]:
        raise IndexError(
            f"video_indexs range [{indices.min()}, {indices.max()}] exceeds pose length {pose.shape[0]}."
        )

    selected = torch.as_tensor(pose[indices], dtype=dtype, device=device)  # [T, 7*A]
    arm_c2ws = [pose7_to_c2w(selected[:, 7 * a: 7 * a + 7]) for a in range(num_arms)]  # each [T,4,4]

    # Shared reference frame: by default use this chunk's slot-0 first frame. SVI may provide
    # the whole video's first pose so every chunk stays in one coordinate system.
    if reference_pose is None:
        reference_arm0_c2w = arm_c2ws[0][0:1]
    else:
        reference_pose = np.asarray(reference_pose, dtype=np.float32)
        if reference_pose.ndim == 2 and reference_pose.shape[0] == 1:
            reference_pose = reference_pose[0]
        if reference_pose.shape != (7 * num_arms,):
            raise ValueError(
                "multi-arm reference_pose must have shape [7*A] matching pose arms, "
                f"got {reference_pose.shape} for A={num_arms}."
            )
        reference = torch.as_tensor(reference_pose, dtype=dtype, device=device)
        reference_arm0_c2w = pose7_to_c2w(reference[:7])

    shared_w2c = _invert_SE3(reference_arm0_c2w)  # [1,4,4]
    arm_c2ws = [shared_w2c @ c2w for c2w in arm_c2ws]  # broadcast [1,4,4] @ [T,4,4]

    normalization_arm_c2ws = None
    if normalization_pose is not None:
        normalization_pose = np.asarray(normalization_pose, dtype=np.float32)
        if normalization_pose.ndim != 2 or normalization_pose.shape[-1] != 7 * num_arms:
            raise ValueError(
                "multi-arm normalization_pose must have shape [T,7*A] matching pose arms, "
                f"got {normalization_pose.shape} for A={num_arms}."
            )
        normalization = torch.as_tensor(normalization_pose, dtype=dtype, device=device)
        normalization_arm_c2ws = [
            shared_w2c @ pose7_to_c2w(normalization[:, 7 * a: 7 * a + 7])
            for a in range(num_arms)
        ]
    arm_c2ws = _normalize_multiarm_translation(
        arm_c2ws,
        'max_translation' if normalize_mode is None else normalize_mode,
        normalization_arm_c2ws=normalization_arm_c2ws,
    )

    arm_viewmats = [_invert_SE3(c2w) for c2w in arm_c2ws]
    arm_viewmats = [align_to_latent_frames(v, len(indices), vae_downscale_t) for v in arm_viewmats]

    latent_frame_count = arm_viewmats[0].shape[0]
    identity = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).expand(
        latent_frame_count, -1, -1
    ).clone()

    arm_grippers = None
    if grippers is not None:
        g = np.asarray(grippers, dtype=np.float32)
        if g.ndim == 1:
            g = g[:, None]
        g_selected = torch.as_tensor(g[indices], dtype=dtype, device=device)  # [n, G]
        num_g = g_selected.shape[-1]
        g_slots = []
        for slot in range(num_arm_slots):
            if slot < num_g:
                g_slots.append(align_to_latent_frames(g_selected[:, slot], len(indices), vae_downscale_t))
            else:
                g_slots.append(torch.zeros(latent_frame_count, dtype=dtype, device=device))
        arm_grippers = torch.stack(g_slots, dim=0)  # [K, T_lat]

    slots = []
    mask = torch.zeros(num_arm_slots, dtype=dtype, device=device)
    for slot in range(num_arm_slots):
        if slot < num_arms:
            slots.append(arm_viewmats[slot])
            mask[slot] = 1.0
        else:
            slots.append(identity.clone())
    arm_viewmats_stacked = torch.stack(slots, dim=0)  # [K, T_lat, 4, 4]

    camera_condition = {
        'arm_viewmats': arm_viewmats_stacked,
        'arm_mask': mask,
    }
    if arm_grippers is not None:
        camera_condition['arm_grippers'] = arm_grippers
    return {
        'cam_params': [],
        'camera_condition': camera_condition,
    }


def process_camera_pose_prope(
    pose, intrinsic, video_indexs, *, device="cpu", dtype=torch.float32,
    normalize_mode=None, pose_align_mode="sample", cam_method="prope",
    reference_pose=None, normalization_pose=None, **unused_camera_kwargs,
):
    """Compatibility wrapper for the released dual-arm [T,14] pose path.

    Intrinsics and image geometry do not alter dual-arm end-effector conditions.
    General camera datasets and training augmentations are outside this release.
    """
    if cam_method != "prope":
        raise ValueError("Only PRoPE conditioning is supported.")
    return process_robotwin_dual_pose_prope(
        pose, video_indexs, device=device, dtype=dtype,
        normalize_mode=normalize_mode, pose_align_mode=pose_align_mode,
        vae_downscale_t=4, reference_pose=reference_pose,
        normalization_pose=normalization_pose,
    )
