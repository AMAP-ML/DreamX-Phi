"""Inference utilities, imported only when requested."""

from importlib import import_module

_EXPORTS = {
    'cfg_skip': ('.cfg_optimization', 'cfg_skip'),
    'FlowDPMSolverMultistepScheduler': ('.fm_solvers', 'FlowDPMSolverMultistepScheduler'),
    'FlowUniPCMultistepScheduler': ('.fm_solvers_unipc', 'FlowUniPCMultistepScheduler'),
    'merge_lora': ('.lora_utils', 'merge_lora'),
    'unmerge_lora': ('.lora_utils', 'unmerge_lora'),
    'filter_kwargs': ('.utils', 'filter_kwargs'),
    'get_image_latent': ('.utils', 'get_image_latent'),
    'get_image_to_video_latent': ('.utils', 'get_image_to_video_latent'),
    'save_videos_grid': ('.utils', 'save_videos_grid'),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value
