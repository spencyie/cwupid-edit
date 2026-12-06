"""Explicit development continuation; raster work requires a closed native budget."""
__all__ = ('ContinuationHeld','AlreadyReserved','ContinuationLimits','JointAttempt',
    'ReadyStage','RasterLimits','RasterReady','VStageWork','PreparedCollection','StageDelivery','BoundaryHold','execute_lanes','execute_ready_batch',
    'TerminalHeld','TerminalSlot','TerminalReturn')


def __getattr__(name):
    # The owning packer can import terminal while it is itself initializing.
    # Core/engine imports must wait until a caller actually asks for that API.
    if name not in __all__: raise AttributeError(name)
    if name in ('TerminalHeld','TerminalSlot','TerminalReturn'):
        from . import terminal
        return getattr(terminal,name)
    from . import continuation
    return getattr(continuation,name)
