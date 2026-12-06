"""Shared staged action decoder mechanics; no trained policy or release."""
from .core import DecoderConfig, HeadSpec, OperationSpec, QueryKey, PrefixDecision, MemoryBank, SharedDecoder, frozen_reference
from .raster import RasterObservation, observe_rasters

__all__ = ['DecoderConfig', 'HeadSpec', 'OperationSpec', 'QueryKey', 'PrefixDecision', 'MemoryBank',
    'SharedDecoder', 'frozen_reference', 'RasterObservation', 'observe_rasters', 'StageSession', 'DecoderHeld']


def __getattr__(name):
    # Branch-plan types depend on core query types. Avoid eagerly importing the
    # controller while those independent plan types are still being defined.
    if name in ('StageSession', 'DecoderHeld'):
        from .session import StageSession, DecoderHeld
        globals().update(StageSession=StageSession, DecoderHeld=DecoderHeld)
        return globals()[name]
    raise AttributeError(name)
