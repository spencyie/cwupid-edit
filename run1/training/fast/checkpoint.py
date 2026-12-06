"""Atomic training checkpoints with exact resume, and the final weights export.

A checkpoint directory ``update_NNNNNN`` holds everything needed to continue
the same ordered plan from update NNNNNN:

  backbone.pt   trainable backbone tensors by name (bf16; full mode ~7 GB)
  decoder.pt    action decoder state_dict
  optimizer.pt  FP32 masters + AdamW moments (full mode ~43 GB)
  STATE.json    next update index and the plan/config it belongs to

It is written to ``.tmp`` and renamed, so a crash never leaves a partial
checkpoint that looks complete. The export (``save_final``) has no optimizer.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

PLAN_KEYS = ('records', 'passes', 'batch', 'stage', 'adaptation', 'backbone_lr', 'decoder_lr', 'rank', 'request_mix',
             'clip', 'ramp_updates', 'decay_to', 'shuffle_seed')


def _write(directory, backbone, decoder, info, optimizer=None):
    import torch
    torch.save({name: p.detach() for name, p in backbone}, directory / 'backbone.pt')
    torch.save(decoder.state_dict(), directory / 'decoder.pt')
    if optimizer is not None:
        torch.save(optimizer.state_dict(), directory / 'optimizer.pt')
    (directory / 'STATE.json').write_text(json.dumps(info, indent=1, sort_keys=True))


def save(root, *, update, backbone, decoder, optimizer, info, keep=2):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    final = root / ('update_%06d' % update)
    tmp = root / (final.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    _write(tmp, backbone, decoder, {**info, 'update': update}, optimizer)
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    for old in sorted(root.glob('update_[0-9]*'))[:-keep]:
        if old.is_dir() and not old.name.endswith('.tmp'):
            shutil.rmtree(old)
    return final


def latest(root):
    found = sorted(p for p in Path(root).glob('update_[0-9]*') if p.is_dir() and not p.name.endswith('.tmp'))
    return found[-1] if found else None


def load(path, *, backbone, decoder, optimizer, info, device):
    """Restore a checkpoint into live objects; returns the next update index."""
    import torch
    path = Path(path)
    state = json.loads((path / 'STATE.json').read_text())
    for key in PLAN_KEYS:
        if state.get(key) != info.get(key):
            raise ValueError('checkpoint belongs to a different run: %s %r != %r' % (key, state.get(key), info.get(key)))
    saved = torch.load(path / 'backbone.pt', map_location=device, mmap=True)
    names = [name for name, _ in backbone]
    if sorted(saved) != sorted(names):
        raise ValueError('checkpoint backbone tensors differ from the trainable set')
    with torch.no_grad():
        for name, parameter in backbone:
            parameter.copy_(saved[name])
    decoder.load_state_dict(torch.load(path / 'decoder.pt', map_location=device, mmap=True))
    # mmap: a full-mode optimizer state (~43 GB) is never staged whole in host RAM.
    optimizer.load_state_dict(torch.load(path / 'optimizer.pt', map_location=device, mmap=True))
    return state['update']


def save_final(directory, *, backbone, decoder, info):
    """Weights-only export: trained backbone tensors + decoder (no optimizer)."""
    directory = Path(directory)
    tmp = directory.with_name(directory.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    _write(tmp, backbone, decoder, info)
    if directory.exists():
        shutil.rmtree(directory)
    os.replace(tmp, directory)
    return directory
