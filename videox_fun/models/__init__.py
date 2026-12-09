"""Models needed by the local flow + PRoPE inference path."""

from importlib import import_module

_EXPORTS = {
    'AutoTokenizer': ('transformers', 'AutoTokenizer'),
    'WanT5EncoderModel': ('.wan_text_encoder', 'WanT5EncoderModel'),
    'Wan2_2Transformer3DModel': ('.wan_transformer3d', 'Wan2_2Transformer3DModel'),
    'AutoencoderKLWan': ('.wan_vae', 'AutoencoderKLWan'),
    'AutoencoderKLWan2_2_': ('.wan_vae3_8', 'AutoencoderKLWan2_2_'),
    'AutoencoderKLWan3_8': ('.wan_vae3_8', 'AutoencoderKLWan3_8'),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value
