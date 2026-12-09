"""Flow + PRoPE pipeline and its camera-conditioning parent."""

from importlib import import_module

_EXPORTS = {
    'Wan2_2FlowTI2VPipeline': ('.pipeline_wan2_2_flow_ti2v', 'Wan2_2FlowTI2VPipeline'),
    'Wan2_2TI2VPipeline': ('.pipeline_wan2_2_camera_ti2v', 'Wan2_2TI2VPipeline'),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value
