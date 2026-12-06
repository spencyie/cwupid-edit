"""Explicit diagnostic batch cache; inactive callers retain full byte checks."""
from .identity import DecoderBatchIdentity, BatchIdentityHeld, cached_fingerprint, cached_model_state, checkpoint
