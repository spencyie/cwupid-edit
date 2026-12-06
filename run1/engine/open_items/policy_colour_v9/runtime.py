"""Additive original local hue/toning controls; v8 guards remain mandatory.

Core §§14.6,18.2: source positions are literal public controls, never fitted
replacement actions. Fixed archived local operators define execution; this
does not claim photographic Lightroom equivalence or training admission.
"""
import copy
import hashlib
from pathlib import Path
import numpy as np

from action_units_v2 import digest
from action_units_v2.contract import number
from policy_guarded_v8.runtime import GuardedNativeRenderer, GuardedGeometryContext, GuardedDetailContext
from policy_masks_v3 import definitions
from . import operators

VERSION = 'policy-renderer/20261025-v9-original-local-colour'
CONTRACT = 'policy-actions/20261025-v9-original-local-colour'
OPS = ('local_hue', 'local_toning')


def parameters(op, raw):
    p = copy.deepcopy(raw)
    keys = {'target', 'CorrectionAmount', 'LocalHue'} if op == 'local_hue' else {
        'target', 'CorrectionAmount', 'LocalToningHue', 'LocalToningSaturation'}
    if set(p) != keys or not isinstance(p['target'], str):
        raise ValueError('local colour requires explicit literal controls, correction amount and mask target')
    p['CorrectionAmount'] = number(p['CorrectionAmount'], 0, 2, 'CorrectionAmount')
    if op == 'local_hue': p['LocalHue'] = number(p['LocalHue'], -1, 1, 'LocalHue')
    else:
        p['LocalToningHue'] = number(p['LocalToningHue'], 0, 360, 'LocalToningHue')
        p['LocalToningSaturation'] = number(p['LocalToningSaturation'], 0, 1, 'LocalToningSaturation')
    return p


class ColourNativeRenderer(GuardedNativeRenderer):
    def __init__(self, *args, native_colour_model_dir=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.native_colour_model_dir = Path(native_colour_model_dir or Path(__file__).parents[1]/'masks_20261021')
        self.colour_model, binding = operators.load(self.native_colour_model_dir)
        self.identity.update(executor_version=VERSION, policy_contract=CONTRACT,
            native_colour={'ops': list(OPS), 'model': binding,
                'execution': 'inherited v8 calls unchanged; local hue before dehaze/clarity/detail layers; local toning last; explicit source masks and parent amounts',
                'photographic_equivalence_claimed': False,
                'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(Path(__file__).parent.glob('*.py'))}})
        self.identity['action_order_sha256'] = digest({'prior': self.identity['action_order_sha256'],
            'native_colour': self.identity['native_colour']})

    def normalize(self, calls):
        specs, body = definitions(calls)
        added = []; old = []; seen = set()
        for call in body:
            op = call['op']
            if op not in OPS: old.append(call); continue
            p = parameters(op, call['params'])
            if p['target'] not in specs: raise ValueError('local colour needs an explicit public mask')
            key = (op, p['target'])
            if key in seen: raise ValueError('duplicate absolute local colour tool/target')
            seen.add(key); added.append({'op': op, 'params': p})
        defs = [{'op': 'mask', 'params': {'name': n, 'spec': s}} for n,s in sorted(specs.items())]
        normalized = super().normalize(defs + old)
        if not added: return normalized  # Exact old canonical programs and ordering.
        hues = sorted((c for c in added if c['op'] == 'local_hue'), key=lambda c:c['params']['target'])
        toning = sorted((c for c in added if c['op'] == 'local_toning'), key=lambda c:c['params']['target'])
        late = {'dehaze','clarity','blur','nr_luminance','nr_colour','sharpen','grain'}
        split = next((i for i,c in enumerate(normalized) if c['op'] in late), len(normalized))
        result = normalized[:split] + hues + normalized[split:] + toning
        definitions(result)  # Same cumulative point/call/mask/byte limits after expansion.
        return result

    def prepare(self, source_rgb, resource_recipe=None, source_id=None):
        import recipe_renderer
        return ColourGeometryContext(self, source_rgb,
            resource_recipe or recipe_renderer.recipe_from_settings({}), source_id)


class ColourDetailContext(GuardedDetailContext):
    def _uncached_operator(self, x, call):
        if call['op'] in OPS:
            p = parameters(call['op'], call['params'])
            output = operators.apply(x, call['op'], p, self.renderer.colour_model)
            if not np.isfinite(output).all(): raise ValueError('nonfinite local colour output')
            return output, {'version': VERSION, 'op': call['op'], 'params': p,
                'fixed_model': self.identity['native_colour']['model'], 'target_pixels_used': False}
        return super()._uncached_operator(x, call)


class ColourGeometryContext(GuardedGeometryContext):
    def _detail_context(self, source, source_id):
        return ColourDetailContext(self.renderer, source, self.template, source_id)

    def render(self, *args, **kwargs):
        output, receipt = super().render(*args, **kwargs)
        receipt.update(version=VERSION, contract=CONTRACT)
        return output, receipt


# Closed metered-consumer pin; no rendering, class replacement or resource load.
def _authority_stamp(value):
    if isinstance(value,(classmethod,staticmethod)):
        return (id(value),value,_authority_stamp(value.__func__))
    if isinstance(value,property):
        return (id(value),value,tuple(None if f is None else _authority_stamp(f) for f in (value.fget,value.fset,value.fdel)))
    code=getattr(value,'__code__',None);defaults=getattr(value,'__defaults__',None);kw=getattr(value,'__kwdefaults__',None)
    return (id(value),value,id(code),code,id(defaults),defaults,id(kw),kw,
        None if kw is None else tuple((k,id(v),v) for k,v in kw.items()))

def native_meter_binding():
    _METER_GUARDIAN()
    return _METER_ORIGINALS

def _make_meter_binding():
    classes=(ColourNativeRenderer,ColourGeometryContext)
    getter=native_meter_binding
    stamp=_authority_stamp
    metadata=tuple((kind,kind.__new__,tuple((name,value,stamp(value)) for name,value in kind.__dict__.items()
        if callable(value) or isinstance(value,(property,classmethod,staticmethod)))) for kind in classes)
    source_path=Path(__file__).resolve();source_sha=hashlib.sha256(source_path.read_bytes()).hexdigest()
    def guardian():
        if (ColourNativeRenderer is not classes[0] or ColourGeometryContext is not classes[1]
                or native_meter_binding is not getter or hashlib.sha256(source_path.read_bytes()).hexdigest()!=source_sha
                or any(kind.__new__ is not constructor or any(kind.__dict__.get(name) is not value or stamp(value)!=sealed
                    for name,value,sealed in entries) for kind,constructor,entries in metadata)):
            raise ValueError('original native metered class/function/source authority changed')
    return guardian,classes

_METER_GUARDIAN,_METER_ORIGINALS=_make_meter_binding()
