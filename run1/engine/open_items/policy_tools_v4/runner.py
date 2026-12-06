"""Thin shared tool execution; no second renderer or admission interpreter."""
import copy
from action_units_v2 import digest
from policy_training_v3.adapter import load as load_admitted, runtime_factory, adapter_identity
from .schema import export_contract, validate_payload, payload, code_identity

_CONSTRUCT = object()


class ToolsSession:
    def __init__(self, context, provenance, *, _construct=None):
        if _construct is not _CONSTRUCT:
            raise ValueError('use explicit diagnostic() or from_admitted() construction')
        runtime_factory(context.renderer)
        self._context = context
        self.contract = export_contract(context.renderer)
        if context.identity != self.contract['executor_identity']:
            raise ValueError('context/executor identity differs')
        self.provenance = copy.deepcopy(provenance)
        self._state = context.state()
        self.ordinary = 0
        self.reflection = 0
        self._transaction_outcome = {'status': 'not_attempted'}

    @classmethod
    def diagnostic(cls, renderer, source_rgb, *, source_id=None, reference_target=None):
        session = cls(renderer.prepare(source_rgb, source_id=source_id),
                      {'mode': 'diagnostic', 'training_admission': 'not established'}, _construct=_CONSTRUCT)
        if reference_target is not None:
            from policy_safety_v1 import ArtifactReference
            session._quality_reference = ArtifactReference(source_rgb, reference_target)
        return session

    @classmethod
    def from_admitted(cls, source_set, pair_id, renderer, destination, *, release, training_registry):
        loaded = load_admitted(source_set, pair_id, renderer, destination,
                               release=release, training_registry=training_registry)
        session = cls(loaded['context'], {'mode': 'caller_released', 'release_sha256': loaded['release_sha256'],
            'candidate_sha256': loaded['candidate']['candidate_sha256']}, _construct=_CONSTRUCT)
        session._verified_model_target = payload(loaded['model_target'])
        session._model_input = loaded['canonical_input'].copy()
        session._model_input.setflags(write=False)
        if 'training_safety' in renderer.identity:
            from policy_safety_v1 import ArtifactReference
            context = loaded['context']
            original = context.original if hasattr(context, 'original') else context.frame.source_rgb
            session._quality_reference = ArtifactReference(original, loaded['native_target'])
        return session

    def _quality(self, image):
        if 'training_safety' not in self._context.renderer.identity: return None
        reference = getattr(self, '_quality_reference', None)
        if reference is None:
            if self.provenance.get('mode') != 'diagnostic':
                raise ValueError('production safety reference is missing')
            return {'status': 'diagnostic reference unavailable; no artifact certification', 'passed': None}
        report = reference.check(image)
        if not report['passed']:
            from policy_safety_v1 import ArtifactRejected
            raise ArtifactRejected(report)
        return report

    def fresh_from_original(self):
        """Fork only source/admission references; no calls, counters or render caches.

        Core §§13.3,16 and ADOPTED_DESIGN_20261028 runtime contract: a repair
        replaces the complete program from the immutable recorded origin.
        This does not change the legacy incremental step() API or admit data.
        """
        from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
        context = self._context
        self._calls(payload([]))  # Recheck the complete pinned execution contract.
        if hasattr(context, 'original'):
            original, expected, source_id = context.original, context.original_sha256, context.source_id
        else:
            original, expected, source_id = context.frame.source_rgb, context.frame.source_sha256, context.frame.source_id
        if pixel_sha256(original) != expected:
            raise ValueError('immutable original source pixels changed')
        fresh = ToolsSession(context.renderer.prepare(original, resource_recipe=copy.deepcopy(context.template),
            source_id=source_id), self.provenance, _construct=_CONSTRUCT)
        if fresh.contract != self.contract:
            raise ValueError('fresh original session contract differs')
        for name in ('_verified_model_target', '_model_input'):
            if hasattr(self, name):
                value = copy.deepcopy(getattr(self, name))
                if name == '_model_input': value.setflags(write=False)
                setattr(fresh, name, value)
        if hasattr(self, '_quality_reference'):
            # Recreate the safety reference too; its resolution caches belong
            # to the attempt, not the episode or the preceding failed edit.
            from policy_safety_v1 import ArtifactReference
            ref = self._quality_reference
            fresh._quality_reference = ArtifactReference(ref.source, ref.target)
        return fresh

    def _calls(self, arguments):
        if (code_identity() != self.contract['tools_code_sha256']
                or adapter_identity() != self.contract['adapter_identity']
                or self._context.identity != self.contract['executor_identity']):
            raise ValueError('pinned tool/runtime code identity changed')
        from training_renderer import effective_configuration
        if effective_configuration(self._context.renderer.F) != self._context.identity['bundle_manifest']['effective_configuration']:
            # Core §§13.1,13.3: fail before policy generation/reservation as
            # well as before pixels. Exact OpenCV numerical flags are part
            # of the bound execution environment, including cached contexts.
            raise ValueError('pinned effective renderer configuration changed')
        return validate_payload(self.contract, arguments)

    def _receipt(self, receipt, mode):
        return {'tool_contract_sha256': self.contract['contract_sha256'], 'schema_sha256': self.contract['schema_sha256'],
                'executor_identity_sha256': self.contract['executor_identity_sha256'], 'mode': mode,
                'provenance': copy.deepcopy(self.provenance), 'ordinary_transactions': self.ordinary,
                'reflection_transactions': self.reflection, 'runtime': receipt}

    def sft(self, arguments, *, export=False, output_shape=None):
        calls = self._calls(arguments)
        image, receipt = self._context.render(calls, export=export, output_shape=output_shape)
        quality = self._quality(image)
        if quality is not None: receipt = {**receipt, 'artifact_guard': quality}
        return image, self._receipt(receipt, 'full-program SFT replay')

    def step(self, arguments, *, phase='ordinary', export=False, output_shape=None):
        try:
            result = self._step(arguments, phase=phase, export=export, output_shape=output_shape)
        except Exception as error:
            try: arguments_sha = digest(arguments)
            except (TypeError, ValueError): arguments_sha = None
            # Keep outcome metadata separate from persisted controls/horizon:
            # rejection is atomic but must not credit the previous valid image.
            self._transaction_outcome = {'status': 'rejected' if isinstance(error, ValueError) else 'pending',
                'arguments_sha256': arguments_sha, 'error_type': type(error).__name__, 'reason': str(error)[:500]}
            raise
        self._transaction_outcome = {'status': 'accepted', 'program_sha256': digest(self._state.calls)}
        return result

    def transaction_outcome(self):
        return copy.deepcopy(self._transaction_outcome)

    def _step(self, arguments, *, phase='ordinary', export=False, output_shape=None):
        calls = self._calls(arguments)
        if not isinstance(phase, str) or phase not in {'ordinary', 'reflection'}:
            raise ValueError('phase must be ordinary or reflection')
        if phase == 'ordinary' and (self.reflection or self.ordinary >= 4):
            raise ValueError('ordinary horizon exhausted or reflection already started')
        if phase == 'reflection' and (not self.ordinary or self.reflection >= 1):
            raise ValueError('reflection requires prior ordinary edit and one remaining reflection slot')
        # PolicyState commits only after successful execution. Our counters are
        # updated afterward, so schema/runtime/horizon failure changes neither.
        if 'training_safety' in self._context.renderer.identity:
            proposed = self._state.propose(calls)
            image, receipt = self._context.render(proposed, export=export, output_shape=output_shape)
            quality = self._quality(image)
            self._state.calls = proposed
            receipt = {**receipt, 'artifact_guard': quality}
        else:
            image, receipt = self._state.step(calls, export=export, output_shape=output_shape)
        if phase == 'ordinary': self.ordinary += 1
        else: self.reflection += 1
        return image, self._receipt(receipt, 'absolute RL transaction')

    def snapshot(self):
        return {'calls': copy.deepcopy(self._state.calls), 'ordinary_transactions': self.ordinary,
                'reflection_transactions': self.reflection, 'provenance': copy.deepcopy(self.provenance),
                'schema_sha256': self.contract['schema_sha256'], 'tool_contract_sha256': self.contract['contract_sha256']}

    def training_example(self):
        if self.provenance.get('mode') != 'caller_released':
            raise ValueError('diagnostic session is not an admitted SFT training example')
        return {'input_rgb': self._model_input.copy(),
                'tool_call': {'name': 'edit_image', 'arguments': copy.deepcopy(self._verified_model_target)},
                'schema_sha256': self.contract['schema_sha256'],
                'executor_identity_sha256': self.contract['executor_identity_sha256'],
                'admission': copy.deepcopy(self.provenance)}
