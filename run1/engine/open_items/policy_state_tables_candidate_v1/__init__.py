"""Unactivated readable, lossless table encoding for repeated state fields."""
from .codec import encode_state, decode_state, TableHeld

__all__ = ['encode_state', 'decode_state', 'TableHeld']
