"""Natural-retouching guards with explicit projection and one exact export cache."""
import copy
import hashlib
from pathlib import Path
import curves
from action_units_v2 import digest
from policy_native_v6.runtime import NativePolicyRenderer, NativeGeometryContext, NativeDetailContext
from policy_native_v6.exports import NativeBaseExport
from policy_safety_v1 import identity as safety_identity, validate_curves
from policy_projection_fast_v1 import select
from training_renderer import effective_configuration
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256

VERSION = 'policy-renderer/20261023-v8-guarded-native'
CONTRACT = 'policy-actions/20261023-v8-natural-retouching'


class GuardedNativeRenderer(NativePolicyRenderer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.projector, acceleration = select()
        self.identity.update(executor_version=VERSION, policy_contract=CONTRACT,
            training_safety=safety_identity(), projection_acceleration=acceleration,
            native_export_cache={'entries': 1, 'key': 'exact normalized calls and output grid',
                                 'scope': 'one immutable original and active geometry context'},
            guarded_code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(Path(__file__).parent.glob('*.py'))})

    def normalize(self, calls):
        result = super().normalize(calls)
        if self.identity['training_safety'] != safety_identity():
            raise ValueError('safety implementation changed; start a new worker')
        validate_curves(result, spline=curves.SPLINE)
        return result

    def prepare(self, source_rgb, resource_recipe=None, source_id=None):
        import recipe_renderer
        return GuardedGeometryContext(self, source_rgb,
            resource_recipe or recipe_renderer.recipe_from_settings({}), source_id)


class GuardedDetailContext(NativeDetailContext):
    def _native_base(self, canonical, globals_, base_receipt, output_shape):
        return NativeBaseExport(self.frame, canonical, output_shape,
            reconstruction=self.renderer.reconstruction, base_receipt=base_receipt,
            native_base=lambda: self._legacy(self.frame.source_rgb, globals_),
            projector=self.renderer.projector)


class GuardedGeometryContext(NativeGeometryContext):
    def __init__(self, *args, **kwargs):
        self._native_last = None
        self.native_cache_hits = 0
        super().__init__(*args, **kwargs)

    def _detail_context(self, source, source_id):
        return GuardedDetailContext(self.renderer, source, self.template, source_id)

    def render(self, calls, export=False, output_shape=None):
        calls = self.renderer.normalize(calls)
        shape = self.frame._shape(output_shape) if export else output_shape
        key = (digest(calls), shape)
        cached = self._native_last
        if export and cached is not None and cached[0] == key and self._active is cached[1]:
            frame = self._active.frame
            if (self.identity != self.renderer.identity or self._active.identity != self.identity
                    or effective_configuration(self.renderer.F) != self.identity['bundle_manifest']['effective_configuration']
                    or pixel_sha256(self.original) != self.original_sha256
                    or digest([self.template, self._active.template]) != cached[4]
                    or pixel_sha256(frame.source_rgb) != frame.source_sha256
                    or pixel_sha256(frame.canonical_rgb) != frame.canonical_sha256):
                raise ValueError('cached export source/executor binding changed')
            self.native_cache_hits += 1
            return cached[2].copy(), copy.deepcopy(cached[3])
        output, receipt = super().render(calls, export=export, output_shape=output_shape)
        receipt.update(version=VERSION, contract=CONTRACT,
                       training_safety_sha256=self.identity['training_safety']['sha256'])
        if export:
            saved = output.copy(); saved.setflags(write=False)
            self._native_last = (key, self._active, saved, copy.deepcopy(receipt),
                                 digest([self.template, self._active.template]))
        elif self._native_last is not None and self._native_last[1] is not self._active:
            self._native_last = None
        return output, receipt
