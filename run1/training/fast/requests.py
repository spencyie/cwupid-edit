"""File hashing shared by the visit reader, the capture and the smoke tools.

This module used to hold the candidate-request selection of ``train.py
--request-candidates`` (one of several candidate texts per pair per pass,
chosen by weights and a seed). That option and its selection code were removed
on 25 Nov 2026 (plan of record code.request_candidates_removed; handoff item
D6): requests come only from the production visit files (visits.py), which hold
the one request already drawn for each pair and pass.
"""
from __future__ import annotations

import hashlib


def file_sha256(path):
    """Hash file bytes without requiring Python 3.11's hashlib.file_digest."""
    with open(path, 'rb') as handle:
        file_digest = getattr(hashlib, 'file_digest', None)
        if file_digest is not None:
            return file_digest(handle, 'sha256').hexdigest()
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(64 * 1024), b''):
            digest.update(chunk)
        return digest.hexdigest()
