"""Bounded original-source replacement control plane; no policy or judge."""
from .episode import ReplacementEpisode, EpisodeClosed, EpisodePending, identity
from .durable import DurableReplacementEpisode
