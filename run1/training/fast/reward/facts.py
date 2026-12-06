"""The measured checks on real pixels, with the very code the labels were measured with.

The RL labels' measured changes (``edit_facts``) were made on 12 Nov 2026 by
``measure_final_box.measure_files`` (the untouched photo against the Lightroom
final, each in its own colour space, both at 512 pixels on the long edge) and
``measured_sheet.measure_fact``. A check must read the same measure, so those
files are vendored here byte-identical, in ``vendor/luna_reward_20261110/``, with
their source commit and SHA-256 in ``SOURCE.json``. Loading them checks the
hashes; an edited copy refuses to load.

Why vendored rather than imported from the pt_renderer checkout: that checkout
is not on the box, and the box must measure exactly what the labels measured.
The copies are verified, not trusted.

    meter = FactMeter()
    m = meter.measure(before, after, 'display_p3', 'display_p3')   # encoded pixels 0..1, same size
    meter.values(m, label.changes)        # {change id: size in the asked direction, or None}
    meter.whole_change(m)                 # for candidate rule (b)
    meter.measure_files(raw_before, raw_final)   # exactly the 12 Nov procedure on two JPEG byte strings
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .labels import Change

VENDOR = Path(__file__).with_name('vendor') / 'luna_reward_20261110'
SCOPES = ('whole', 'zones', 'bands')                 # as measure_final_box measured the RL pairs
# measure.py's names for the two colour spaces it reads; no profile is read as sRGB, as measure_final_box does.
SPACE_OF_PROFILE = {'Display P3': 'display_p3', 'sRGB': 'srgb', None: 'srgb'}
_MODULES: dict = {}


class VendorError(RuntimeError):
    """The vendored measuring code is missing or differs from its recorded source."""


def load_vendor() -> Mapping[str, Any]:
    """The vendored modules, after checking every file against SOURCE.json. Loaded once per process."""
    if _MODULES:
        return _MODULES
    source = json.loads((VENDOR / 'SOURCE.json').read_text(encoding='utf-8'))
    for name, digest in source['sha256'].items():
        path = VENDOR / name
        if not path.exists():
            raise VendorError('vendored file %s is missing' % path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise VendorError('vendored file %s differs from commit %s; it must stay byte-identical'
                              % (name, source['commit']))
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))     # measured_sheet and measure_final_box import their siblings by name
    for name in ('measure', 'fact_sheet', 'measured_sheet', 'measure_final_box'):
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != (VENDOR / (name + '.py')).resolve():
            raise VendorError('module %r resolves to %s, not the vendored copy' % (name, module.__file__))
        _MODULES[name] = module
    _MODULES['source'] = source
    return _MODULES


def space_of(profile: Optional[str]) -> str:
    if profile not in SPACE_OF_PROFILE:
        raise ValueError('unsupported colour profile %r (neither sRGB nor Display P3)' % (profile,))
    return SPACE_OF_PROFILE[profile]


class FactMeter:
    """Measures a result against the untouched photo the way the labels were measured."""

    def __init__(self):
        modules = load_vendor()
        self.measure_module, self.sheet, self.box = modules['measure'], modules['measured_sheet'], modules['measure_final_box']
        self.source = modules['source']

    def measure(self, before, after, before_space: str, after_space: str) -> Mapping[str, Any]:
        """measure.py's numbers for ``after`` against ``before``: encoded pixel values 0..1, the same size,
        each read in its own colour space ('srgb' or 'display_p3'). Masks come from ``before``."""
        session = self.measure_module.Session(before, after, before_space, None, after_space)
        return session.measure(None, (), SCOPES)

    def values(self, measurement: Mapping[str, Any], changes: Sequence[Change]) -> Mapping[str, Optional[float]]:
        """For each change, how far it went the way the person's edit went (positive = that way), in the
        change's own units; None where this measurement cannot read it (a region, too few pixels)."""
        out = {}
        for change in changes:
            block = self.sheet.measure_fact(dict(change.scope), change.attribute, measurement)
            value = block.get('value') if block.get('measurable') else None
            out[change.id] = None if value is None or isinstance(value, bool) else change.direction * float(value)
        return out

    @staticmethod
    def whole_change(measurement: Mapping[str, Any]) -> Mapping[str, Optional[float]]:
        """Size of the whole-picture change by scale kind, for candidate rule (b)."""
        whole = measurement.get('whole') or {}

        def size(*keys):
            values = [abs(whole[key]) for key in keys if whole.get(key) is not None]
            return max(values) if values else None
        return {'dL': size('dL'), 'cast': size('da', 'db'), 'chroma': size('chroma_rel'),
                'contrast': size('contrast_rel')}

    def measure_files(self, raw_before: bytes, raw_after: bytes, long_edge: int = 512) -> Mapping[str, Any]:
        """measure_final_box.measure_files itself: decode without EXIF rotation, read each embedded profile,
        shrink both to the before's frame at ``long_edge``, measure. The record's 'main' is the measurement."""
        return self.box.measure_files(raw_before, raw_after, long_edge)

    def shrink_to(self, image, shape):
        """An image brought to (height, width) the way measure_final_box shrinks: INTER_AREA when reducing."""
        import cv2
        height, width = int(shape[0]), int(shape[1])
        if tuple(image.shape[:2]) == (height, width):
            return image
        mode = cv2.INTER_AREA if image.shape[1] >= width else cv2.INTER_LINEAR
        return cv2.resize(image, (width, height), interpolation=mode)
