import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.utils import replace_example_docstring
from einops import rearrange

from videox_fun.models.wan_dual_stream import model_fn_wan22_dual_stream
from utils.svi_error_utils import expand_svi_condition_latents

from .pipeline_wan2_2_camera_ti2v import (
    EXAMPLE_DOC_STRING,
    Wan2_2TI2VPipeline,
    WanPipelineOutput,
    retrieve_timesteps,
)
from ..utils.fm_solvers import FlowDPMSolverMultistepScheduler, get_sampling_sigmas
from ..utils.fm_solvers_unipc import FlowUniPCMultistepScheduler


class Wan2_2FlowTI2VPipeline(Wan2_2TI2VPipeline):
    """Wan2.2 TI2V pipeline with a fixed encoded-flow conditioning stream."""

    def __init__(
        self,
        tokenizer,
        text_encoder,
        vae,
        transformer,
        transformer_2=None,
        scheduler=None,
        flow_stream=None,
    ):
        super().__init__(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            transformer=transformer,
            transformer_2=transformer_2,
            scheduler=scheduler,
        )
        if flow_stream is None:
            raise ValueError("Wan2_2FlowTI2VPipeline requires flow_stream.")
        self.register_modules(flow_stream=flow_stream)

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        height: int = 480,
        width: int = 720,
        flow_video: Union[torch.FloatTensor] = None,
        start_image: Union[torch.FloatTensor] = None,
        start_latents: Optional[torch.FloatTensor] = None,
        anchor_image: Optional[Union[torch.FloatTensor]] = None,
        anchor_blend: float = 0.25,
        control_camera_video: Optional[Dict[str, torch.Tensor]] = None,
        num_frames: int = 49,
        num_inference_steps: int = 50,
        timesteps: Optional[List[int]] = None,
        guidance_scale: float = 6,
        num_videos_per_prompt: int = 1,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_prompt_embeds: Optional[torch.FloatTensor] = None,
        output_type: str = "numpy",
        return_dict: bool = False,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        ] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
        boundary: float = 0.875,
        comfyui_progressbar: bool = False,
        shift: int = 5,
    ) -> Union[WanPipelineOutput, Tuple]:
        """Function invoked when calling the pipeline for generation.

        Examples:
        """
        if flow_video is None:
            raise ValueError("flow_video is required for dual-stream flow inference.")
        if start_image is None and start_latents is None:
            raise ValueError("start_image or start_latents is required for I2V flow inference.")
        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs
        num_videos_per_prompt = 1

        self.check_inputs(
            prompt,
            height,
            width,
            negative_prompt,
            callback_on_step_end_tensor_inputs,
            prompt_embeds,
            negative_prompt_embeds,
        )
        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._interrupt = False

        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device
        weight_dtype = self.text_encoder.dtype
        do_classifier_free_guidance = guidance_scale > 1.0

        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt,
            negative_prompt,
            do_classifier_free_guidance,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )
        in_prompt_embeds = negative_prompt_embeds + prompt_embeds if do_classifier_free_guidance else prompt_embeds

        if isinstance(self.scheduler, FlowMatchEulerDiscreteScheduler):
            timesteps, num_inference_steps = retrieve_timesteps(
                self.scheduler, num_inference_steps, device, timesteps, mu=1
            )
        elif isinstance(self.scheduler, FlowUniPCMultistepScheduler):
            self.scheduler.set_timesteps(num_inference_steps, device=device, shift=shift)
            timesteps = self.scheduler.timesteps
        elif isinstance(self.scheduler, FlowDPMSolverMultistepScheduler):
            sampling_sigmas = get_sampling_sigmas(num_inference_steps, shift)
            timesteps, _ = retrieve_timesteps(self.scheduler, device=device, sigmas=sampling_sigmas)
        else:
            timesteps, num_inference_steps = retrieve_timesteps(
                self.scheduler, num_inference_steps, device, timesteps
            )
        self._num_timesteps = len(timesteps)

        if comfyui_progressbar:
            from comfy.utils import ProgressBar
            pbar = ProgressBar(num_inference_steps + 2)

        latent_channels = self.vae.config.latent_channels
        latents = self.prepare_latents(
            batch_size * num_videos_per_prompt,
            latent_channels,
            num_frames,
            height,
            width,
            weight_dtype,
            device,
            generator,
            latents,
        )
        if comfyui_progressbar:
            pbar.update(1)

        flow_length = flow_video.shape[2]
        flow_video = self.image_processor.preprocess(
            rearrange(flow_video, "b c f h w -> (b f) c h w"),
            height=height,
            width=width,
        )
        flow_video = rearrange(
            flow_video.to(dtype=torch.float32),
            "(b f) c h w -> b c f h w",
            f=flow_length,
        )
        _, flow_latents = self.prepare_control_latents(
            None,
            flow_video,
            batch_size,
            height,
            width,
            weight_dtype,
            device,
            generator,
            do_classifier_free_guidance,
        )

        if start_latents is not None:
            start_image_latents = start_latents.to(device=device, dtype=latents.dtype)
        else:
            video_length = start_image.shape[2]
            start_image = self.image_processor.preprocess(
                rearrange(start_image, "b c f h w -> (b f) c h w"),
                height=height,
                width=width,
            )
            start_image = rearrange(
                start_image.to(dtype=torch.float32),
                "(b f) c h w -> b c f h w",
                f=video_length,
            )
            _, start_image_latents = self.prepare_control_latents(
                None,
                start_image,
                batch_size,
                height,
                width,
                weight_dtype,
                device,
                generator,
                do_classifier_free_guidance,
            )
        if anchor_image is not None:
            if not 0.0 <= float(anchor_blend) <= 1.0:
                raise ValueError(f"anchor_blend must be in [0, 1], got {anchor_blend}.")
            anchor_length = anchor_image.shape[2]
            anchor_image = self.image_processor.preprocess(
                rearrange(anchor_image, "b c f h w -> (b f) c h w"),
                height=height,
                width=width,
            )
            anchor_image = rearrange(
                anchor_image.to(dtype=torch.float32),
                "(b f) c h w -> b c f h w",
                f=anchor_length,
            )
            _, anchor_image_latents = self.prepare_control_latents(
                None,
                anchor_image,
                batch_size,
                height,
                width,
                weight_dtype,
                device,
                generator,
                do_classifier_free_guidance,
            )
            if (
                start_image_latents.shape[0] != anchor_image_latents.shape[0]
                or start_image_latents.shape[1] != anchor_image_latents.shape[1]
                or start_image_latents.shape[3:] != anchor_image_latents.shape[3:]
                or anchor_image_latents.shape[2] not in (1, start_image_latents.shape[2])
            ):
                raise ValueError(
                    "anchor_image must contain one latent frame or match start_image: "
                    f"{tuple(anchor_image_latents.shape)} vs {tuple(start_image_latents.shape)}."
                )
            blend = float(anchor_blend)
            if anchor_image_latents.shape[2] == 1:
                # For prefix-half SVI, preserve motion in the remaining prefix and anchor only
                # its first latent slot. The legacy one-frame path is the same special case.
                start_image_latents = start_image_latents.clone()
                start_image_latents[:, :, :1] = (
                    (1.0 - blend) * start_image_latents[:, :, :1]
                    + blend * anchor_image_latents
                )
            else:
                start_image_latents = (
                    (1.0 - blend) * start_image_latents + blend * anchor_image_latents
                )

        start_image_latents, mask = expand_svi_condition_latents(
            latents,
            start_image_latents,
        )
        latents = (1 - mask) * start_image_latents + mask * latents

        if comfyui_progressbar:
            pbar.update(1)

        # PRoPE camera conditioning for the RGB stream (flow + prope). The encoded-flow stream
        # stays camera-free; only the RGB stream's cam_self_attn consumes y_camera. Each cam tensor
        # arrives as [T_lat, ...] and is given a batch dim here (matching the camera pipeline).
        control_camera_latents = None
        if control_camera_video is not None:
            if not isinstance(control_camera_video, dict):
                raise ValueError(
                    "Wan2_2FlowTI2VPipeline expects control_camera_video as a PRoPE cam_emb dict "
                    "(e.g. {'viewmats', 'left_viewmats', 'right_viewmats', ...})."
                )
            control_camera_latents = {
                key: value.unsqueeze(0) for key, value in control_camera_video.items()
            }

        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)
        target_shape = (
            self.vae.latent_channels,
            (num_frames - 1) // self.vae.temporal_compression_ratio + 1,
            width // self.vae.spatial_compression_ratio,
            height // self.vae.spatial_compression_ratio,
        )
        seq_len = math.ceil(
            (target_shape[2] * target_shape[3])
            / (self.transformer.config.patch_size[1] * self.transformer.config.patch_size[2])
            * target_shape[1]
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self.transformer.num_inference_steps = num_inference_steps

        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                self.transformer.current_steps = i
                if self.interrupt:
                    continue

                latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                flow_model_input = torch.cat([flow_latents] * 2) if do_classifier_free_guidance else flow_latents
                if hasattr(self.scheduler, "scale_model_input"):
                    latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

                temp_ts = ((mask[0][0][:, ::2, ::2]) * t).flatten()
                temp_ts = torch.cat([temp_ts, temp_ts.new_ones(seq_len - temp_ts.size(0)) * t])
                timestep = temp_ts.unsqueeze(0).expand(latent_model_input.shape[0], temp_ts.size(0))

                local_transformer = self.transformer
                if self.transformer_2 is not None:
                    local_transformer = (
                        self.transformer_2
                        if t >= boundary * self.scheduler.config.num_train_timesteps
                        else self.transformer
                    )

                if control_camera_latents is not None:
                    y_camera_input = {
                        key: (
                            torch.cat([value] * 2) if do_classifier_free_guidance else value
                        ).to(device, weight_dtype)
                        for key, value in control_camera_latents.items()
                    }
                else:
                    y_camera_input = None

                with torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=device):
                    noise_pred, _flow_pred = model_fn_wan22_dual_stream(
                        transformer=local_transformer,
                        flow_stream=self.flow_stream,
                        x=latent_model_input,
                        flow_x=flow_model_input,
                        t=timestep,
                        flow_t=timestep,
                        context=in_prompt_embeds,
                        seq_len=seq_len,
                        y_camera=y_camera_input,
                    )

                if do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

                latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]
                latents = (1 - mask) * start_image_latents + mask * latents

                if callback_on_step_end is not None:
                    callback_kwargs = {k: locals()[k] for k in callback_on_step_end_tensor_inputs}
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

                if i == len(timesteps) - 1 or (
                    (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()
                if comfyui_progressbar:
                    pbar.update(1)

        if output_type == "numpy":
            video = self.decode_latents(latents)
        elif output_type != "latent":
            video = self.decode_latents(latents)
            video = self.video_processor.postprocess_video(video=video, output_type=output_type)
        else:
            video = latents

        self.maybe_free_model_hooks()
        if not return_dict:
            video = torch.from_numpy(video)
        return WanPipelineOutput(videos=video, latents=latents)
