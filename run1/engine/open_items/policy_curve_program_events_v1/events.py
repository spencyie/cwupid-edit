"""Core18.2/Round13: exact mixed curve program event registry.

No renderer/model is owned. S/G/V raw collections are supplied once per stage;
actual scalar chains constrain existing normalized laws without extra forwards.
"""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
import torch
import policy_renderer_v3
from action_units_v2 import digest, canonical
from action_units_v2.contract import require_sha
from policy_decoder_v1 import DecoderConfig, HeadSpec, OperationSpec, QueryKey
from policy_edit_coverage_v1 import EditCompiler
from policy_edit_coverage_v1.compiler import CompiledEdit, OPERATIONS as COMPILER_OPERATIONS
from policy_mask_geometry_events_v1.geometry import GeometryRegistry, GeometryEvents
from policy_edit_coverage_v1.compiler import CHANNELS
from policy_curve_events_v1.events import project_curve, ordered_integer_category, POSITIONS, MINIMUM, MAXIMUM
from policy_layout_v1 import FieldSetDomain
from policy_probability_v1 import TraceSession, CensoredNormal, ConditionalCensoredNormal, completion_bound as count_bound
from policy_probability_v1.integer_transport import encode_integer_observations, restore_integer_observations
from policy_parametric_split_events_v1 import SplitRegistry, PreparedSplits, SplitNumericalHold, FIELDS as SPLIT_FIELDS, sample_split
from policy_symbols_v1 import encode_mask_symbols, restore_mask_symbols
from policy_symbols_v1.binding import ALIASES
from policy_tools_v4.validation import validate

VERSION = 'mixed-point-parametric-curve-program-events/1'
TONE_FIELDS = tuple(sorted(('ParametricDarks', 'ParametricHighlights', 'ParametricLights', 'ParametricShadows')))
FIELDS = tuple(sorted((*TONE_FIELDS, *SPLIT_FIELDS, 'curves')))
FIELD_DOMAIN = FieldSetDomain(FIELDS)
CHANNEL_VALUES = ((), *FieldSetDomain(CHANNELS).categorical_values(max_categories=15))


class CurveProgramHeld(ValueError): pass


def query(entry):
    """A detached canonical descriptor -> actual shared-decoder QueryKey."""
    value = copy.deepcopy(entry['query']); value['tree_path'] = tuple(value['tree_path'])
    return QueryKey(**value)


def _entry(stage, head, slot, **metadata):
    q = QueryKey(head, 'curves', slot,
        record_index=metadata.get('x', 0), component_index=CHANNELS.index(metadata['channel']) if 'channel' in metadata else 0)
    value = asdict(q); value['tree_path'] = list(value['tree_path'])
    return {'stage': stage, 'query': value, 'event_path': q.event_path(stage), 'target_slot': slot, **metadata}


def _native(params):
    params = copy.deepcopy(params); params.pop('target', None)
    return policy_renderer_v3._tool_params('curves', params, {})


def _code():
    import policy_curve_events_v1.events as points
    import policy_edit_coverage_v1.compiler as compiler
    import policy_parametric_split_events_v1.events as splits
    import policy_probability_v1.distributions as distributions
    import policy_probability_v1.conditional as conditional
    import policy_probability_v1.trace as trace
    import policy_probability_v1.integer_transport as integers
    import policy_symbols_v1.binding as symbols
    import policy_layout_v1.layout as layout
    import policy_tools_v4.validation as validation
    return {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in
        (points, compiler, splits, distributions, conditional, trace, integers, symbols, layout, validation, policy_renderer_v3)} | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')}


def curve_program_config(schema, **dimensions):
    registry = CurveProgramRegistry(schema)
    definition = registry.compiler.layout.operations['curves']
    return DecoderConfig(**dimensions, operations=(OperationSpec('curves', definition['global'], definition['local']),),
        heads=tuple(registry.heads.values())).checked()


class CurveProgramRegistry:
    """Full legal curve S subsets, native point events and exact split laws."""
    def __init__(self, schema):
        self.schema = copy.deepcopy(schema); self.compiler = EditCompiler(schema); self.splits = SplitRegistry(schema)
        domain = self.compiler.layout.subsets['curves']
        if domain.fields != FIELDS: raise CurveProgramHeld('actual eight top-level curve fields differ')
        self.slots = tuple(slot for op, slot in self.compiler.layout.slots if op == 'curves')
        self.heads = {
            'curves_presence': HeadSpec('curves_presence', 'presence', ('S',)),
            'curves_fields': HeadSpec('curves_fields', 'categorical', ('S',), values=FIELD_DOMAIN.categorical_values(max_categories=255)),
            'curves_channels': HeadSpec('curves_channels', 'categorical', ('S',), values=CHANNEL_VALUES),
            **{name: head for name, head in self.compiler.heads.items() if name.startswith('coverage_curve')},
        }
        for head in self.heads.values(): head.checked()
        self._split_templates = {}
        for category in range(1 << len(SPLIT_FIELDS)):
            selected = tuple(field for i, field in enumerate(SPLIT_FIELDS) if category & (1 << i))
            # Only layout/defaults enter the factor. These values are never NN
            # inputs or future teacher observations. Global template chains are
            # relabelled to the actual target slot by descriptors below.
            params = {field: self.splits.defaults[field] for field in selected}
            self._split_templates[selected] = self.splits.prepare([{'op': 'curves', 'params': params}] if params else [])
        self.identity = {'schema': VERSION, 'schema_sha256': digest(schema), 'code_sha256': _code(),
            'compiler_identity_sha256': self.compiler._identity_sha, 'split_registry_sha256': self.splits._sha,
            'head_specs': {name: asdict(head) for name, head in self.heads.items()}, 'target_slots': list(self.slots),
            'split_template_bindings': self._template_bindings(),
            'field_categories': 255, 'channel_categories_including_explicit_empty': 16,
            'S': 'presence; conditional nonempty joint top-field set; conditional joint channel subset allowing empty iff curves field selected',
            'G': 'one full256bit cardinality2..64 x vector per actual selected channel; no budget pruning',
            'V': 'tone fields; native shadow/midtone/highlight split arithmetic; per-channel actual-x nondecreasing y chains',
            'budget': 'reserve2 per unresolved channel; retain full laws and terminal count-bound stops',
            'neural_controller_or_pixel_qualification': False}
        self._sha = digest(self.identity)
        self._receiver_seal = (id(self), id(self.compiler), id(self.splits), id(self.heads), id(self._split_templates))
        self._function_seal = _function_seal()

    def _template_bindings(self):
        result = []
        for fields, template in self._split_templates.items():
            if template.registry is not self.splits: raise CurveProgramHeld('own split template registry required')
            # Registry source/default identity is verified once by the caller;
            # check every prepared layout here without repeated source hashing.
            if template._digest() != template._state_sha: raise CurveProgramHeld('prepared split template mutated')
            result.append({'fields': list(fields), 'original_sha256': template.original_sha256,
                'prepared_state_sha256': template._state_sha})
        return result

    def verify(self):
        if (type(self) is not CurveProgramRegistry
                or self._receiver_seal != (id(self), id(self.compiler), id(self.splits), id(self.heads), id(self._split_templates))
                or self._function_seal != _function_seal()
                or _has_shadow(self) or _has_shadow(self.compiler) or _has_shadow(self.splits)
                or type(self.compiler) is not EditCompiler or type(self.splits) is not SplitRegistry):
            raise CurveProgramHeld('exact registry receiver/function binding changed')
        self.compiler.verify(); self.splits.verify()
        if (digest(self.identity) != self._sha or digest(self.schema) != self.identity['schema_sha256']
                or _code() != self.identity['code_sha256']
                or {name: asdict(head) for name, head in self.heads.items()} != self.identity['head_specs']
                or list(self.slots) != self.identity['target_slots']
                or self._template_bindings() != self.identity['split_template_bindings']):
            raise CurveProgramHeld('curve program source/schema/head identity changed')

    def _slot(self, target_slot):
        if type(target_slot) is not int or target_slot not in self.slots: raise CurveProgramHeld('actual legal curve target slot required')

    def S_plan(self, target_slot):
        CurveProgramRegistry.verify(self); self._slot(target_slot)
        p = _entry('S', 'curves_presence', target_slot)
        f = _entry('S', 'curves_fields', target_slot, active_if={'path': p['event_path'], 'equals': True})
        c = _entry('S', 'curves_channels', target_slot, active_if={'path': f['event_path'], 'contains': 'curves'})
        return [p, f, c]

    def selection(self, fields=(), channels=None, *, target_slot, present=True):
        CurveProgramRegistry.verify(self); return self._selection(fields, channels, target_slot=target_slot, present=present)

    def _selection(self, fields=(), channels=None, *, target_slot, present=True):
        self._slot(target_slot)
        if type(present) is not bool: raise CurveProgramHeld('literal presence required')
        if not present:
            if fields not in ((), []) or channels is not None: raise CurveProgramHeld('absent curves call has no field/channel event')
            return {'target_slot': target_slot, 'present': False, 'fields': (), 'channels': None}
        category = FIELD_DOMAIN.encode(fields); canonical = FIELD_DOMAIN.decode(category)
        if type(fields) not in (tuple, list) or tuple(fields) != canonical: raise CurveProgramHeld('canonical complete top-field subset required')
        if 'curves' in fields:
            if type(channels) not in (tuple, list) or tuple(channels) not in CHANNEL_VALUES: raise CurveProgramHeld('complete canonical channel subset, including explicit empty, required')
            channels = tuple(channels)
        elif channels is not None: raise CurveProgramHeld('channel event forbidden when curves object omitted')
        return {'target_slot': target_slot, 'present': True, 'fields': canonical, 'channels': channels}

    def selections(self, selections):
        CurveProgramRegistry.verify(self); return self._selections(selections)

    def _selections(self, selections):
        if type(selections) not in (tuple, list): raise CurveProgramHeld('one complete sequence of target selections required')
        result = []
        for value in selections:
            if type(value) is not dict or set(value) != {'target_slot', 'present', 'fields', 'channels'}: raise CurveProgramHeld('complete curve selection descriptor required')
            result.append(self._selection(value['fields'], value['channels'], target_slot=value['target_slot'], present=value['present']))
        if len({value['target_slot'] for value in result}) != len(result): raise CurveProgramHeld('duplicate curve target slot')
        return sorted(result, key=lambda value: value['target_slot'])

    def selection_from_values(self, values, *, target_slot):
        potential = self.S_plan(target_slot); p, f, c = (entry['event_path'] for entry in potential)
        if type(values) is not dict or p not in values: raise CurveProgramHeld('actual committed presence required')
        present = values[p]
        if type(present) is not bool: raise CurveProgramHeld('literal presence required')
        expected = {p} | ({f} if present else set())
        if present and 'curves' in values.get(f, ()): expected.add(c)
        if set(values) & {p, f, c} != expected: raise CurveProgramHeld('exact active S event set required; no dropped/extra field/channel decision')
        return self.selection(values[f] if present else (), values[c] if c in expected else None, target_slot=target_slot, present=present)

    def G_plan(self, selections):
        CurveProgramRegistry.verify(self); return self._G_plan(selections)

    def _G_plan(self, selections):
        result = []
        for selected in self._selections(selections):
            for channel in selected['channels'] or ():
                result.append(_entry('G', 'coverage_curve_x', selected['target_slot'], channel=channel,
                    support={'kind': 'cardinality_bernoulli', 'positions': POSITIONS, 'minimum': MINIMUM, 'maximum': MAXIMUM}, minimum_points=MINIMUM))
        return result

    def validate_collection(self, stage, plan, raws):
        """Preflight every supplied raw head before the first stage draw."""
        return CurveRawCollection(self, stage, plan, raws)

    def validate_value_collection(self, plan, raws):
        return self.validate_collection('V', plan, raws)

    def _g(self, selections, values, *, partial=False):
        plan = self._G_plan(selections); expected = {entry['event_path'] for entry in plan}
        if type(values) is not dict or (not set(values) <= expected if partial else set(values) != expected):
            raise CurveProgramHeld('complete actual curve G vectors required; no missing/extra channel')
        for vector in values.values():
            if (type(vector) not in (tuple, list) or len(vector) != POSITIONS or any(type(bit) is not bool for bit in vector)
                    or not MINIMUM <= sum(vector) <= MAXIMUM): raise CurveProgramHeld('full native256bit cardinality2..64 x vector required')
        return plan

    def V_plan(self, selections, g_values):
        CurveProgramRegistry.verify(self); return self._V_plan(selections, g_values)

    def _V_plan(self, selections, g_values):
        selections = self._selections(selections); g_plan = self._g(selections, g_values); result = []
        for selected in selections:
            slot = selected['target_slot']; fields = selected['fields']
            for field in TONE_FIELDS:
                if field in fields: result.append(_entry('V', 'coverage_curves_'+field, slot, field=field, kind='tone'))
            previous_splits = []
            for field in SPLIT_FIELDS:
                if field in fields:
                    entry = _entry('V', 'coverage_curves_'+field, slot, field=field, kind='split',
                        previous_split_paths=copy.deepcopy(previous_splits), split_fields=tuple(f for f in SPLIT_FIELDS if f in fields))
                    result.append(entry); previous_splits.append(entry['event_path'])
            for geometry in g_plan:
                if geometry['target_slot'] != slot: continue
                previous = None
                for x, chosen in enumerate(g_values[geometry['event_path']]):
                    if chosen:
                        entry = _entry('V', 'coverage_curve_y', slot, channel=geometry['channel'], x=x,
                            kind='point_y', previous_event_path=previous, g_event_path=geometry['event_path'])
                        result.append(entry); previous = entry['event_path']
        return result

    def value_law(self, entry, raw, *, selections, g_values, previous_values):
        CurveProgramRegistry.verify(self); plan = self._V_plan(selections, g_values)
        index = next((i for i, value in enumerate(plan) if digest(value) == digest(entry)), None)
        if index is None: raise CurveProgramHeld('actual G-dependent V descriptor required')
        if type(previous_values) is not dict or set(previous_values) != {value['event_path'] for value in plan[:index]}:
            raise CurveProgramHeld('complete actual prior curve V prefix required; future values forbidden')
        return self._value_law(entry, raw, previous_values)

    def _value_law(self, entry, raw, previous_values):
        if entry['kind'] == 'point_y':
            previous = entry['previous_event_path']
            return ordered_integer_category(raw, low=0, high=POSITIONS-1, previous=previous_values[previous] if previous is not None else None)
        if entry['kind'] == 'split':
            template = self._split_templates[entry['split_fields']]; template_plan = template._entries
            prefixes = {value['event_path']: previous_values[path] for value, path in zip(template_plan, entry['previous_split_paths'])}
            return template._factor(len(prefixes), raw, prefixes)
        return self.heads[entry['query']['head']].distribution(raw)

    @staticmethod
    def sample_value(law, generator):
        if type(law) is ConditionalCensoredNormal: return sample_split(law, generator)
        if type(law) is CensoredNormal:
            # Same declared censoring/default measure and one base Gaussian
            # draw. A rounded INTERIOR default collision is not a default draw.
            from policy_probability_v1.distributions import _generator
            _generator(generator, law.mean.device)
            with torch.no_grad():
                if law.forced: return law.low
                component = int(torch.multinomial(law.log_weights.exp(), 1, generator=generator))
                if component: return law.defaults[component-1]
                latent = law.mean+law.sigma*torch.randn((), dtype=torch.float64, device=law.mean.device, generator=generator)
                if not bool(torch.isfinite(latent)):
                    raise SplitNumericalHold('nonfinite base Gaussian curve draw; no retry', evidence={
                        'phase': 'base_gaussian_draw', 'module_published_program': False})
                value = float(latent.clamp(law.low, law.high))
                if law.low < value < law.high and value in law.defaults:
                    raise SplitNumericalHold('continuous curve Gaussian draw collides with interior default atom; no reclassification/retry', evidence={
                        'phase': 'base_gaussian_draw', 'rounded_latent': value, 'selected_component': 'continuous',
                        'retained_defaults': list(law.defaults), 'module_published_program': False})
                return value
        return law.sample(generator)

    def completion_bound(self, selections, *, actual_G=None, noncurve_operation_calls=0, masks=0,
            noncurve_points=0, unresolved=(), limits=None):
        CurveProgramRegistry.verify(self); return self._completion_bound(selections, actual_G=actual_G, noncurve_operation_calls=noncurve_operation_calls,
            masks=masks, noncurve_points=noncurve_points, unresolved=unresolved, limits=limits)

    def _completion_bound(self, selections, *, actual_G=None, noncurve_operation_calls=0, masks=0,
            noncurve_points=0, unresolved=(), limits=None):
        if any(type(count) is not int or count < 0 for count in (noncurve_operation_calls, masks, noncurve_points)):
            raise CurveProgramHeld('literal nonnegative complete resource counts required')
        selections = self._selections(selections); actual_G = {} if actual_G is None else actual_G
        plan = self._g(selections, actual_G, partial=True)
        points = sum(sum(actual_G[entry['event_path']]) if entry['event_path'] in actual_G else MINIMUM for entry in plan)
        return count_bound({'calls': 128, 'points': 1024, 'masks': 16} if limits is None else limits,
            operation_calls=noncurve_operation_calls+sum(value['present'] for value in selections), masks=masks,
            fixed_points=noncurve_points+points, unresolved=unresolved)

    def materialize(self, selections, g_values, v_values):
        CurveProgramRegistry.verify(self); result = self._materialize(selections, g_values, v_values); CurveProgramRegistry.verify(self); return result

    def _materialize(self, selections, g_values, v_values):
        selections = self._selections(selections); plan = self._V_plan(selections, g_values)
        if type(v_values) is not dict or set(v_values) != {entry['event_path'] for entry in plan}:
            raise CurveProgramHeld('every actual V value required; no field/knot dropping')
        calls = []
        for selected in selections:
            if not selected['present']: continue
            params = {field: {} for field in selected['fields'] if field == 'curves'}
            if 'curves' in params: params['curves'] = {channel: [] for channel in selected['channels']}
            if selected['target_slot'] >= 0: params['target'] = ALIASES[selected['target_slot']]
            for entry in plan:
                if entry['target_slot'] != selected['target_slot']: continue
                value = copy.deepcopy(v_values[entry['event_path']])
                if entry['kind'] == 'point_y': params['curves'][entry['channel']].append([entry['x'], value])
                else: params[entry['field']] = value
            call = {'op': 'curves', 'params': params}; validate({'calls': [call]}, self.schema); _native(params)
            for points in params.get('curves', {}).values(): project_curve(points)
            calls.append(call)
        return calls

    def prepare(self, original_calls):
        CurveProgramRegistry.verify(self); before = digest(original_calls); compiled = self.compiler.compile(original_calls)
        result = PreparedCurveProgram(self, original_calls, compiled)
        if digest(original_calls) != before: raise CurveProgramHeld('source original changed during projection')
        result.verify()
        return result

    def prepare_value_context(self, selections, g_values, raws, *, max_events, max_raw_bytes, max_plan_bytes):
        return PreparedCurveValueContext(self, selections, g_values, raws, max_events=max_events,
            max_raw_bytes=max_raw_bytes, max_plan_bytes=max_plan_bytes)

    def _metadata_compile(self, calls):
        """Exact compiler construction inside the entry/final verified batch only."""
        if (type(self.compiler) is not EditCompiler or type(calls) is not list
                or tuple(self.compiler.identity['operations']) != COMPILER_OPERATIONS
                or any(type(call) is not dict or call.get('op') not in (*COMPILER_OPERATIONS, 'mask') for call in calls)):
            raise CurveProgramHeld('whole original outside exact compiler scope; no dropping')
        original_sha = digest(calls)
        transport = encode_integer_observations(calls, self.compiler.schema)
        symbols = encode_mask_symbols(transport['semantic_calls'], self.compiler.schema)
        compiled = CompiledEdit(self.compiler, transport, symbols)
        if digest(calls) != original_sha: raise CurveProgramHeld('original changed in scoped compilation')
        return compiled

    def metadata_batch(self, calls_batch, *, max_records, max_input_bytes, max_total_calls, max_total_curve_points):
        """No-callback bounded pure composition; full entry/final verification.

        This is a distinct metadata API, not a measurement of public prepare.
        No partial output escapes on a failed batch, and every original stays
        whole. The old exact compiler remains unmodified and source verified.
        """
        CurveProgramRegistry.verify(self)
        if tuple(self.compiler.identity['operations']) != COMPILER_OPERATIONS:
            raise CurveProgramHeld('source-owned whole-operation scope changed')
        ceilings = (max_records, max_input_bytes, max_total_calls, max_total_curve_points)
        if (type(calls_batch) not in (tuple, list) or any(type(value) is not int or value < 0 for value in ceilings)
                or len(calls_batch) > max_records): raise CurveProgramHeld('explicit complete metadata batch ceilings required')
        if any(type(calls) is not list or any(type(call) is not dict or type(call.get('params')) is not dict for call in calls) for calls in calls_batch):
            raise CurveProgramHeld('complete literal original call lists required')
        call_count = sum(len(calls) for calls in calls_batch)
        if any(type(call['params'].get('curves', {})) is not dict or any(type(points) is not list for points in call['params'].get('curves', {}).values())
                for calls in calls_batch for call in calls if call.get('op') == 'curves'):
            raise CurveProgramHeld('literal complete point-channel objects required')
        point_count = sum(len(points) for calls in calls_batch for call in calls if call.get('op') == 'curves'
            for points in call['params'].get('curves', {}).values())
        if call_count > max_total_calls or point_count > max_total_curve_points:
            raise CurveProgramHeld('whole batch exceeds call/curve-point ceiling before materialization')
        encoded = canonical(calls_batch)
        if len(encoded) > max_input_bytes: raise CurveProgramHeld('whole batch exceeds encoded input-byte ceiling before materialization')
        owned = copy.deepcopy(calls_batch); input_sha = digest(owned)
        results = []
        for calls in owned:
            compiled = self._metadata_compile(calls)
            prepared = object.__new__(PreparedCurveProgram)
            prepared._initialize_metadata(self, calls, compiled)
            restored = prepared._restore_original(prepared._g, prepared._v)
            prepared._verify_metadata_owned()
            reference_g = compiled._observed_G; reference_v = compiled._original_V()
            reference_g_paths = {entry['event_path'] for entry in compiled._g if 'channel' in entry}
            reference_v_paths = {entry['event_path'] for entry in compiled._v_plan(reference_g) if entry['query']['operation'] == 'curves'}
            if (set(prepared._g) != reference_g_paths or set(prepared._v) != reference_v_paths
                    or any(digest(value) != digest(reference_g[path]) for path, value in prepared._g.items())
                    or any(digest(value) != digest(reference_v[path]) for path, value in prepared._v.items())):
                raise CurveProgramHeld('batched exact compiler query/value composition differs')
            plan_g = self._G_plan(prepared._selected); plan_v = self._V_plan(prepared._selected, prepared._g)
            sidecars = {'transport': prepared._transport, 'symbols': prepared._symbols, 'bound_calls': prepared._bound}
            results.append({'original_sha256': prepared.original_sha256, 'restored_calls': restored,
                'sidecars': sidecars, 'sidecars_sha256': digest(sidecars),
                'bound_calls_sha256': digest(prepared._bound), 'selected': copy.deepcopy(prepared._selected),
                'S_values': copy.deepcopy(prepared._s), 'G_values': copy.deepcopy(prepared._g), 'V_values': copy.deepcopy(prepared._v),
                'G_plan': plan_g, 'V_plan': plan_v, 'resource_context': copy.deepcopy(prepared._fixed_counts),
                'count_bound': self._completion_bound(prepared._selected, actual_G=prepared._g, **prepared._fixed_counts),
                'existing_compiler_query_value_match': True})
        CurveProgramRegistry.verify(self)
        if tuple(self.compiler.identity['operations']) != COMPILER_OPERATIONS:
            raise CurveProgramHeld('source-owned whole-operation scope changed before publication')
        if digest(calls_batch) != input_sha or digest(owned) != input_sha:
            raise CurveProgramHeld('metadata batch original or owned input changed before publication')
        if any(digest(result['sidecars']) != result['sidecars_sha256'] or digest(result['sidecars']['bound_calls']) != result['bound_calls_sha256']
                or digest(result['restored_calls']) != result['original_sha256'] for result in results):
            raise CurveProgramHeld('complete batched original restoration changed before publication')
        return {'schema': VERSION+'/metadata_batch', 'registry_sha256': self._sha, 'input_sha256': input_sha,
            'records': results, 'records_count': len(results), 'input_bytes': len(encoded), 'calls': call_count,
            'curve_points': point_count, 'ceilings': list(ceilings), 'complete': True,
            'source_photo_calls': 0, 'renderer_calls': 0, 'neural_calls': 0}


class PreparedCurveProgram:
    def __init__(self, registry, calls, compiled):
        registry.verify(); self._initialize(registry, calls, compiled)

    def _initialize(self, registry, calls, compiled):
        # Public single preparation retains its independent transport path.
        transport = encode_integer_observations(calls, registry.schema)
        symbols = encode_mask_symbols(transport['semantic_calls'], registry.schema)
        self._initialize_sidecars(registry, compiled, transport, symbols)

    def _initialize_metadata(self, registry, calls, compiled):
        # Only the closed metadata batch reuses these already validated sidecars.
        if (type(compiled) is not CompiledEdit or compiled.compiler is not registry.compiler
                or compiled.original_sha256 != digest(calls)):
            raise CurveProgramHeld('exact source-owned compiled sidecars required')
        self._initialize_sidecars(registry, compiled, copy.deepcopy(compiled._transport), copy.deepcopy(compiled._symbols))

    def _initialize_sidecars(self, registry, compiled, transport, symbols):
        self.registry = registry; self._compiled = compiled
        self._transport = transport; self._symbols = symbols
        self._bound = copy.deepcopy(self._symbols['bound_calls']); self._selected = []; self._s = {}; self._g = {}; self._v = {}
        self._fixed_counts = {'noncurve_operation_calls': sum(call['op'] not in ('curves', 'mask') for call in self._bound),
            'masks': sum(call['op'] == 'mask' for call in self._bound),
            'noncurve_points': sum(event.packet['physical_points'] for event in compiled._masks.values())}
        self._curve_indices = {}
        for index, call in enumerate(self._bound):
            if call['op'] != 'curves': continue
            params = call['params']; _native(params); slot = -1 if 'target' not in params else ALIASES.index(params['target'])
            if slot in self._curve_indices: raise CurveProgramHeld('duplicate absolute curve/target slot')
            self._curve_indices[slot] = index
            selected = registry._selection(tuple(sorted(set(params)-{'target'})), tuple(sorted(params['curves'])) if 'curves' in params else None, target_slot=slot)
            self._selected.append(selected)
            p = _entry('S', 'curves_presence', slot); f = _entry('S', 'curves_fields', slot); c = _entry('S', 'curves_channels', slot)
            self._s[p['event_path']] = True; self._s[f['event_path']] = selected['fields']
            if 'curves' in selected['fields']: self._s[c['event_path']] = selected['channels']
            for entry in registry._G_plan([selected]): self._g[entry['event_path']] = project_curve(params['curves'][entry['channel']])['x_knots']
        self._selected = registry._selections(self._selected)
        for entry in registry._V_plan(self._selected, self._g):
            params = self._bound[self._curve_indices[entry['target_slot']]]['params']
            if entry['kind'] == 'point_y': value = next(y for x, y in params['curves'][entry['channel']] if x == entry['x'])
            else: value = params[entry['field']]
            self._v[entry['event_path']] = copy.deepcopy(value)
        if digest(self._bound) != compiled.bound_calls_sha256: raise CurveProgramHeld('independent exact compiler transport differs')
        self._sha = self._digest()
        self._receiver_seal = (id(self), id(registry), id(compiled), id(registry.compiler))

    def _digest(self):
        return digest({'transport': self._transport, 'symbols': self._symbols, 'bound': self._bound,
            'selected': self._selected, 'S': self._s, 'G': self._g, 'V': self._v,
            'fixed_counts': self._fixed_counts, 'indices': sorted(self._curve_indices.items())})

    def verify(self):
        CurveProgramRegistry.verify(self.registry); self._verify_owned()

    def _verify_owned(self):
        if (type(self) is not PreparedCurveProgram or _has_shadow(self) or self._receiver_seal != (id(self), id(self.registry), id(self._compiled), id(self.registry.compiler))
                or self._compiled.compiler is not self.registry.compiler): raise CurveProgramHeld('prepared receiver/owner changed')
        self._compiled.verify()
        if self._digest() != self._sha: raise CurveProgramHeld('complete original curve projection mutated')

    def _verify_metadata_owned(self):
        # Full registry/source verification brackets the whole batch. Recheck
        # every compiled/prepared state and mask payload before publication.
        compiled = self._compiled; registry = self.registry
        if (type(self) is not PreparedCurveProgram or _has_shadow(self)
                or self._receiver_seal != (id(self), id(registry), id(compiled), id(registry.compiler))
                or type(compiled) is not CompiledEdit or _has_shadow(compiled)
                or compiled.compiler is not registry.compiler or type(registry.compiler.geometry) is not GeometryRegistry
                or _has_shadow(registry.compiler.geometry) or compiled._state_digest() != compiled._state_sha
                or self._digest() != self._sha):
            raise CurveProgramHeld('owned metadata compiler/prepared state or receiver changed')
        mask_indices = {index for index, call in enumerate(compiled._bound) if call['op'] == 'mask'}
        if set(compiled._masks) != mask_indices: raise CurveProgramHeld('complete owned mask set changed')
        for index, event in compiled._masks.items():
            spec = compiled._bound[index]['params']['spec']; name = compiled._bound[index]['params']['name']
            if (type(event) is not GeometryEvents or _has_shadow(event) or event.registry is not registry.compiler.geometry
                    or digest(event._packet) != event._packet_sha or event.structure_sha256 != event._structure_sha
                    or event._packet['mask_slot'] != ALIASES.index(name) or event._packet['original_spec_sha256'] != digest(spec)):
                raise CurveProgramHeld('owned native mask packet/structure changed')

    @property
    def original_sha256(self): return self._transport['original_program_sha256']
    @property
    def bound_calls(self): PreparedCurveProgram.verify(self); return copy.deepcopy(self._bound)
    @property
    def transport(self): PreparedCurveProgram.verify(self); return copy.deepcopy(self._transport)
    @property
    def symbols(self): PreparedCurveProgram.verify(self); return copy.deepcopy(self._symbols)
    @property
    def resource_context(self): PreparedCurveProgram.verify(self); return copy.deepcopy(self._fixed_counts)
    @property
    def selected(self): PreparedCurveProgram.verify(self); return copy.deepcopy(self._selected)
    @property
    def original_S(self): PreparedCurveProgram.verify(self); return copy.deepcopy(self._s)
    @property
    def original_G(self): PreparedCurveProgram.verify(self); return copy.deepcopy(self._g)
    @property
    def original_V(self): PreparedCurveProgram.verify(self); return copy.deepcopy(self._v)

    def materialize(self, g_values, v_values):
        PreparedCurveProgram.verify(self); calls = self._materialize(g_values, v_values); PreparedCurveProgram.verify(self); return calls

    def _materialize(self, g_values, v_values):
        curves = self.registry._materialize(self._selected, g_values, v_values)
        calls = copy.deepcopy(self._bound)
        for call in curves:
            slot = -1 if 'target' not in call['params'] else ALIASES.index(call['params']['target'])
            calls[self._curve_indices[slot]] = call
        validate({'calls': calls}, self.registry.schema)
        return calls

    def restore_original(self, *, g_values=None, v_values=None, completed_calls=None):
        PreparedCurveProgram.verify(self)
        result = self._restore_original(self._g if g_values is None else g_values,
            self._v if v_values is None else v_values, completed_calls=completed_calls,
            explicit_g=g_values is not None, explicit_v=v_values is not None)
        PreparedCurveProgram.verify(self); return result

    def _restore_original(self, g_values, v_values, *, completed_calls=None, explicit_g=False, explicit_v=False):
        if completed_calls is not None:
            if explicit_g or explicit_v: raise CurveProgramHeld('one actual complete-program or G/V restoration route required')
            calls = copy.deepcopy(completed_calls); validate({'calls': calls}, self.registry.schema)
            for call in calls:
                if call['op'] == 'curves':
                    _native(call['params'])
                    for points in call['params'].get('curves', {}).values(): project_curve(points)
        else: calls = self._materialize(g_values, v_values)
        symbols = copy.deepcopy(self._symbols); symbols['bound_calls'] = calls
        semantic = restore_mask_symbols(symbols, self.registry.schema, original_program_sha256=symbols['original_program_sha256'])
        transport = copy.deepcopy(self._transport); transport['semantic_calls'] = semantic
        original = restore_integer_observations(transport, self.registry.schema, original_program_sha256=self.original_sha256)
        if digest(original) != self.original_sha256: raise CurveProgramHeld('actual complete curve event composition differs from original')
        return original


def _tensor_bytes(tensor):
    return hashlib.sha256(tensor.detach().to('cpu').contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _freeze_metadata(value):
    """Closed owned immutable tree; no backing mutable container escapes."""
    if type(value) is dict:
        if any(type(key) is not str for key in value): raise CurveProgramHeld('closed string-key metadata required')
        return MappingProxyType({key: _freeze_metadata(item) for key, item in value.items()})
    if type(value) in (tuple, list): return tuple(_freeze_metadata(item) for item in value)
    if value is None or type(value) in (bool, int, float, str): return value
    raise CurveProgramHeld('unknown immutable metadata type; no callback escape')


def _thaw_metadata(value):
    if type(value) is MappingProxyType: return {key: _thaw_metadata(item) for key, item in value.items()}
    if type(value) is tuple: return [_thaw_metadata(item) for item in value]
    if value is None or type(value) in (bool, int, float, str): return value
    raise CurveProgramHeld('unknown frozen metadata type')


def _law_state(value):
    """Integrity-only tensor reads; no detach enters likelihood computation."""
    if isinstance(value, torch.Tensor):
        return {'tensor': [id(value), value.data_ptr(), value._version, list(value.shape), str(value.dtype), str(value.device), _tensor_bytes(value)]}
    if type(value) is dict: return {'mapping': [[_law_state(key), _law_state(item)] for key, item in value.items()]}
    if type(value) in (tuple, list): return [_law_state(item) for item in value]
    if type(value) is bytes: return {'canonical_bytes_hex': value.hex()}
    if value is None or type(value) in (bool, int, float, str): return value
    if type(value) in (CensoredNormal, ConditionalCensoredNormal):
        return {'law': type(value).__name__, 'attributes': _law_state(value.__dict__)}
    from policy_probability_v1 import Categorical
    if type(value) is Categorical: return {'law': 'Categorical', 'attributes': _law_state(value.__dict__)}
    raise CurveProgramHeld('unknown pending V law state; no callback escape')


def _has_shadow(value):
    return bool(set(value.__dict__) & {name for name, member in type(value).__dict__.items()
        if callable(member) or isinstance(member, (staticmethod, classmethod, property))})


def _function_seal():
    """Exact runtime class/function ownership, in addition to source hashes."""
    owners = (CurveProgramRegistry, PreparedCurveProgram, CurveRawCollection, PreparedCurveValueContext,
        CompiledEdit, GeometryRegistry, GeometryEvents)
    result = [('compiler_operations', COMPILER_OPERATIONS)]
    for owner in owners:
        for name, member in owner.__dict__.items():
            if isinstance(member, property):
                result.append((owner.__name__, name, id(member.fget), id(member.fset))); continue
            if isinstance(member, (staticmethod, classmethod)): member = member.__func__
            if callable(member): result.append((owner.__name__, name, id(member)))
    import policy_edit_coverage_v1.compiler as compiler_module
    import policy_mask_geometry_events_v1.geometry as geometry_module
    result.extend((name, id(value)) for name, value in (
        ('query', query), ('_entry', _entry), ('_native', _native), ('_code', _code), ('_tensor_bytes', _tensor_bytes),
        ('_law_state', _law_state), ('_function_seal', _function_seal), ('native_params', policy_renderer_v3._tool_params),
        ('_has_shadow', _has_shadow),
        ('_freeze_metadata', _freeze_metadata), ('_thaw_metadata', _thaw_metadata),
        ('compiler_compile', EditCompiler.compile), ('compiler_verify', EditCompiler.verify),
        ('compiler_key', compiler_module._key), ('compiler_query', compiler_module._query), ('compiler_path', compiler_module._path),
        ('mask_encode', geometry_module.encode_mask_layout), ('mask_restore', geometry_module.restore_mask_layout),
        ('split_prepare', SplitRegistry.prepare), ('split_verify', SplitRegistry.verify),
        ('split_factor', PreparedSplits._factor), ('split_bounds', PreparedSplits._bounds),
        ('point_projection', project_curve), ('integer_y', ordered_integer_category), ('split_sampler', sample_split),
        ('integer_encode', encode_integer_observations), ('integer_restore', restore_integer_observations),
        ('symbol_encode', encode_mask_symbols), ('symbol_restore', restore_mask_symbols), ('schema_validate', validate)))
    return tuple(result)


class PreparedCurveValueContext:
    """Single-use, preflighted V bundle with an owned live-gradient clone.

    Entry and valid finish verify complete source/schema/state. Between them,
    scalar arithmetic verifies exact receiver/state/version/prefix seals without
    rebuilding the full plan or rehashing every dependency for every y value.
    All draws/results before finish are tentative; an error holds the context.
    """
    def __init__(self, registry, selections, g_values, raws, *, max_events, max_raw_bytes, max_plan_bytes):
        self._status = 'initializing'
        try:
            if type(registry) is not CurveProgramRegistry: raise CurveProgramHeld('exact source-bound registry receiver required')
            CurveProgramRegistry.verify(registry)
            if any(type(value) is not int or value < 0 for value in (max_events, max_raw_bytes, max_plan_bytes)):
                raise CurveProgramHeld('explicit literal V-context allocation ceilings required')
            selected = registry._selections(copy.deepcopy(selections)); geometry = copy.deepcopy(g_values)
            plan = registry._V_plan(selected, geometry)
            state = {'selections': selected, 'G': geometry, 'plan': plan}
            plan_bytes = len(canonical(state))
            if len(plan) > max_events or plan_bytes > max_plan_bytes:
                raise CurveProgramHeld('complete actual V plan exceeds registered ceiling before raw cloning')
            if type(raws) is not dict or any(type(raw) is not torch.Tensor for raw in raws.values()):
                raise CurveProgramHeld('ordinary complete raw tensors required; tensor subclasses are not callbacks')
            raw_bytes = sum(raw.numel()*raw.element_size() for raw in raws.values())
            if 2*raw_bytes > max_raw_bytes:
                raise CurveProgramHeld('original plus owned V raw buffers exceed registered byte ceiling before cloning')
            original_guard = registry.validate_value_collection(plan, raws)
            original_hashes = {path: _tensor_bytes(raw) for path, raw in raws.items()}
            owned_raws = {path: raw.clone() for path, raw in raws.items()}  # Intentionally NO detach.
            owned_guard = registry.validate_value_collection(plan, owned_raws)
            owned_hashes = {path: _tensor_bytes(raw) for path, raw in owned_raws.items()}
            if original_hashes != owned_hashes or any(raw.data_ptr() == owned_raws[path].data_ptr() for path, raw in raws.items()):
                raise CurveProgramHeld('independent own raw copy differs from entry values')
            self._registry = registry; self._selected = selected; self._g = geometry; self._plan = plan
            self._original_guard = original_guard; self._owned_guard = owned_guard
            self._version_seals = (copy.copy(original_guard._versions), copy.copy(owned_guard._versions))
            self._original_hashes = original_hashes; self._owned_hashes = owned_hashes
            self._registry_sha = registry._sha; self._registry_receiver = registry._receiver_seal
            self._functions = _function_seal(); self._cursor = 0; self._committed = {}; self._committed_sha = digest({}); self._pending = None
            self._cost = {'events': len(plan), 'serialized_plan_bytes': plan_bytes, 'original_raw_bytes': raw_bytes,
                'owned_raw_bytes': raw_bytes, 'ceilings': [max_events, max_raw_bytes, max_plan_bytes]}
            self._entry_sha = tuple(digest(entry) for entry in plan)
            self._plan_bytes = canonical(plan)
            self._selected = _freeze_metadata(self._selected); self._g = _freeze_metadata(self._g)
            self._plan = _freeze_metadata(self._plan); self._cost = _freeze_metadata(self._cost)
            self._original_hashes = _freeze_metadata(self._original_hashes); self._owned_hashes = _freeze_metadata(self._owned_hashes)
            self._guard_plan_seals = tuple((guard._plan_bytes, guard._plan_sha) for guard in (original_guard, owned_guard))
            self._state_sha = digest(self._state())
            self._state_blob = canonical(self._state())
            self._immutable_receivers = (self._selected, self._g, self._plan, self._cost, self._original_hashes,
                self._owned_hashes, self._entry_sha, self._plan_bytes, self._state_blob, self._guard_plan_seals)
            self._receiver_seal = (id(self), id(registry), id(original_guard), id(owned_guard), id(original_guard.raws), id(owned_guard.raws), id(self._plan), id(self._selected), id(self._g))
            self._status = 'open'; PreparedCurveValueContext.verify(self); CurveProgramRegistry.verify(registry)
        except BaseException:
            self._status = 'held'; raise

    @property
    def registry(self): return self._registry
    @property
    def plan(self): PreparedCurveValueContext.verify(self); return _thaw_metadata(self._plan)
    @property
    def cost(self): PreparedCurveValueContext.verify(self); return _thaw_metadata(self._cost)

    def _state(self): return {'selections': _thaw_metadata(self._selected), 'G': _thaw_metadata(self._g),
        'plan': _thaw_metadata(self._plan), 'cost': _thaw_metadata(self._cost),
        'original_raw_hashes': _thaw_metadata(self._original_hashes), 'owned_raw_hashes': _thaw_metadata(self._owned_hashes)}

    def verify(self):
        try:
            if (type(self) is not PreparedCurveValueContext or self._status != 'open'
                    or self._receiver_seal != (id(self), id(self.registry), id(self._original_guard), id(self._owned_guard), id(self._original_guard.raws), id(self._owned_guard.raws), id(self._plan), id(self._selected), id(self._g))
                    or self._registry_receiver != (id(self.registry), id(self.registry.compiler), id(self.registry.splits), id(self.registry.heads), id(self.registry._split_templates))
                    or self._registry_sha != self.registry._sha or self._functions != _function_seal()
                    or _has_shadow(self) or _has_shadow(self.registry)):
                raise CurveProgramHeld('closed or changed exact V-context receiver/function binding')
            immutable = (self._selected, self._g, self._plan, self._cost, self._original_hashes,
                self._owned_hashes, self._entry_sha, self._plan_bytes, self._state_blob, self._guard_plan_seals)
            if (any(actual is not sealed for actual, sealed in zip(immutable, self._immutable_receivers))
                    or digest(self._committed) != self._committed_sha
                    or self._cursor != len(self._committed)+int(self._pending is not None)):
                raise CurveProgramHeld('owned V plan/G/selections/committed prefix mutated')
            for guard, version_seal, plan_seal in zip((self._original_guard, self._owned_guard), self._version_seals, self._guard_plan_seals):
                if (type(guard) is not CurveRawCollection or _has_shadow(guard) or guard._versions != version_seal
                        or guard._plan_bytes is not plan_seal[0] or guard._plan_receiver is not plan_seal[0]
                        or guard._plan_sha != plan_seal[1] or guard._snapshot() != version_seal):
                    raise CurveProgramHeld('original or owned V raw tensor collection changed')
            if self._pending is not None and digest(_law_state(self._pending['law'])) != self._pending['state_sha256']:
                raise CurveProgramHeld('returned pending V law state changed')
        except BaseException:
            self._status = 'held'; raise

    def _accept_prefix(self, actual_values):
        expected = {entry['event_path'] for entry in self._plan[:self._cursor]}
        if type(actual_values) is not dict or set(actual_values) != expected:
            raise CurveProgramHeld('complete actual prior V prefix required; no reorder/future value')
        if any(digest(actual_values[path]) != digest(value) for path, value in self._committed.items()):
            raise CurveProgramHeld('a previously committed actual V value changed')
        if self._pending is not None:
            path = self._pending['path']; value = actual_values[path]
            if not bool(torch.isfinite(self._pending['law'].log_prob(value))):
                raise CurveProgramHeld('actual previous V value has no pending-factor support')
            self._committed[path] = copy.deepcopy(value); self._committed_sha = digest(self._committed); self._pending = None

    def law(self, entry, *, previous_values):
        try:
            PreparedCurveValueContext.verify(self)
            if self._cursor >= len(self._plan) or digest(entry) != self._entry_sha[self._cursor]:
                raise CurveProgramHeld('only the next exact native-order V descriptor is allowed')
            self._accept_prefix(previous_values)
            law = self.registry._value_law(self._plan[self._cursor], self._owned_guard.raws[entry['event_path']], self._committed)
            self._pending = {'path': entry['event_path'], 'law': law, 'state_sha256': digest(_law_state(law))}
            self._cursor += 1
            return law
        except BaseException:
            self._status = 'held'; raise

    def finish(self, actual_values):
        try:
            PreparedCurveValueContext.verify(self)
            if self._cursor != len(self._plan): raise CurveProgramHeld('incomplete V context cannot publish a valid receipt')
            self._accept_prefix(actual_values)
            CurveProgramRegistry.verify(self.registry)
            if (digest(self._state()) != self._state_sha or hashlib.sha256(self._state_blob).hexdigest() != self._state_sha
                    or canonical(self.registry._V_plan(_thaw_metadata(self._selected), _thaw_metadata(self._g))) != self._plan_bytes
                    or any(hashlib.sha256(guard._plan_bytes).hexdigest() != seal[1]
                        for guard, seal in zip((self._original_guard, self._owned_guard), self._guard_plan_seals))):
                raise CurveProgramHeld('actual G-dependent V plan changed before publication')
            if ({path: _tensor_bytes(raw) for path, raw in self._original_guard.raws.items()} != self._original_hashes
                    or {path: _tensor_bytes(raw) for path, raw in self._owned_guard.raws.items()} != self._owned_hashes):
                raise CurveProgramHeld('original or owned V raw bytes changed, including .data mutation')
            PreparedCurveValueContext.verify(self)
            receipt = {'schema': VERSION+'/prepared_V', 'registry_sha256': self._registry_sha, 'state_sha256': self._state_sha,
                'actual_values_sha256': digest(self._committed), 'events': self._cursor, 'cost': _thaw_metadata(self._cost),
                'original_raw_sha256': _thaw_metadata(self._original_hashes), 'owned_raw_sha256': _thaw_metadata(self._owned_hashes),
                'complete': True, 'additional_neural_forwards': 0}
            self._status = 'complete'
            return {**receipt, 'receipt_sha256': digest(receipt)}
        except BaseException:
            self._status = 'held'; raise


class CurveRawCollection:
    """Complete raw-bundle validation and ordinary tensor mutation guard."""
    def __init__(self, registry, stage, plan, raws):
        registry.verify()
        if stage not in ('S', 'G', 'V') or type(plan) not in (tuple, list) or any(entry.get('stage') != stage for entry in plan):
            raise CurveProgramHeld('one actual complete stage plan required')
        paths = [entry['event_path'] for entry in plan]
        if len(set(paths)) != len(paths) or type(raws) is not dict or set(raws) != set(paths):
            raise CurveProgramHeld('one complete raw output collection required, without missing/extra queries')
        self.registry = registry; self.stage = stage; self.raws = raws
        self._plan_bytes = canonical(plan); self._plan_receiver = self._plan_bytes
        self._plan_sha = hashlib.sha256(self._plan_bytes).hexdigest()
        for entry in plan:
            q = query(entry)
            if (q.operation != 'curves' or q.target_slot not in registry.slots or q.head not in registry.heads
                    or stage not in registry.heads[q.head].stages or q.event_path(stage) != entry['event_path']):
                raise CurveProgramHeld('actual registered stage/query descriptor required')
            raw = raws[entry['event_path']]; head = registry.heads[q.head]
            if (not isinstance(raw, torch.Tensor) or raw.ndim != 1 or raw.shape != (head.output_width,)
                    or not raw.is_floating_point() or torch.is_inference(raw) or not bool(torch.isfinite(raw).all())):
                raise CurveProgramHeld('complete finite versioned raw tensor required; copy inference outputs outside lease')
            # This validates every normal base scale, including future split
            # fields, before ANY event RNG. No prior/teacher values enter it.
            try: head.distribution(raw)
            except ValueError as error:
                if head.kind == 'normal':
                    raise SplitNumericalHold('curve V base scale unresolved before stage RNG: '+str(error), evidence={
                        'phase': 'raw_collection_validation', 'event_path': entry['event_path'],
                        'completed_events': 0, 'module_published_program': False}) from error
                raise CurveProgramHeld(str(error)) from error
        if len({(raw.device, raw.dtype) for raw in raws.values()}) > 1:
            raise CurveProgramHeld('one device/dtype required for the full stage collection')
        self._versions = self._snapshot()

    def _snapshot(self):
        return {key: (id(raw), raw.data_ptr(), raw._version, tuple(raw.shape), raw.dtype, raw.device) for key, raw in self.raws.items()}

    @property
    def plan(self): return json.loads(self._plan_bytes)

    def verify(self):
        self.registry.verify()
        if (self._plan_bytes is not self._plan_receiver or hashlib.sha256(self._plan_bytes).hexdigest() != self._plan_sha
                or self._snapshot() != self._versions):
            raise CurveProgramHeld('precomputed stage collection/plan mutated during scalar arithmetic')


def run_curve_events(registry, target_slots, collect, *, conditioning_sha256, distribution_identity_sha256,
        teacher=None, generator=None, replay=None, anchor=None, noncurve_operation_calls=None, masks=None,
        noncurve_points=None, unresolved=(), limits=None, value_context_bounds=None):
    """Pure staged arithmetic harness; collect(stage, plan) is called ONCE.

    The supplier may be mathematical or an owning neural controller, but this
    harness neither owns nor calls a model. It receives S potential queries,
    actual S-conditioned G, and actual G-conditioned V. Budget failure is a
    stopped prefix under the same original full-support law, never a redraw.
    """
    registry.verify(); require_sha(conditioning_sha256, 'actual source/context identity')
    require_sha(distribution_identity_sha256, 'actual raw-output component identity')
    if (type(target_slots) is not tuple or not target_slots or tuple(sorted(set(target_slots))) != target_slots
            or any(type(slot) is not int or slot not in registry.slots for slot in target_slots)
            or not callable(collect) or sum((teacher is not None, generator is not None, replay is not None)) != 1
            or teacher is not None and (type(teacher) is not PreparedCurveProgram or teacher.registry is not registry)):
        raise CurveProgramHeld('explicit complete target scope, one collection mode and exact source-bound teacher required')
    if teacher is not None and not {value['target_slot'] for value in teacher.selected} <= set(target_slots):
        raise CurveProgramHeld('whole teacher contains a curve target outside the declared scope')
    context = teacher.resource_context if teacher is not None else dict(noncurve_operation_calls=0, masks=0, noncurve_points=0)
    actual_counts = dict(noncurve_operation_calls=noncurve_operation_calls, masks=masks, noncurve_points=noncurve_points)
    actual_counts = {key: context[key] if value is None else value for key, value in actual_counts.items()}
    if any(type(value) is not int or value < context[key] for key, value in actual_counts.items()):
        raise CurveProgramHeld('resource context undercounts the complete teacher or uses nonliteral counts')
    noncurve_operation_calls, masks, noncurve_points = (actual_counts[key] for key in ('noncurve_operation_calls', 'masks', 'noncurve_points'))
    if any(slot >= masks for slot in target_slots if slot >= 0): raise CurveProgramHeld('actual local curve target must reference an existing mask')
    observed_s = teacher.original_S if teacher is not None else {}
    observed_g = teacher.original_G if teacher is not None else {}
    observed_v = teacher.original_V if teacher is not None else {}
    teacher_slots = {value['target_slot'] for value in teacher.selected} if teacher is not None else set()
    grammar = digest({'registry': registry.identity, 'target_slots': target_slots, 'condition': conditioning_sha256,
        'noncurve_operation_calls': noncurve_operation_calls, 'masks': masks, 'noncurve_points': noncurve_points,
        'unresolved': tuple(unresolved), 'limits': limits})
    if value_context_bounds is not None and (type(value_context_bounds) is not dict or set(value_context_bounds) != {'max_events', 'max_raw_bytes', 'max_plan_bytes'}):
        raise CurveProgramHeld('complete explicit prepared V-context bounds required')
    plans = {}; guards = []; collections = {'S': 0, 'G': 0, 'V': 0}; selections = []; g_values = {}; v_values = {}; s_values = {}; value_context = None
    def obtain(stage, plan):
        for guard in guards: guard.verify()
        plans[stage] = copy.deepcopy(plan)
        if not plan: return {}
        raws = collect(stage, copy.deepcopy(plan)); collections[stage] += 1
        guards.append(registry.validate_collection(stage, plan, raws))
        for guard in guards: guard.verify()
        return raws
    s_plan = [entry for slot in target_slots for entry in registry.S_plan(slot)]
    s_raws = obtain('S', s_plan)
    if anchor is None: anchor = next(iter(s_raws.values())).sum()*0
    if not isinstance(anchor, torch.Tensor) or anchor.ndim != 0 or not anchor.is_floating_point() or not bool(torch.isfinite(anchor)):
        raise CurveProgramHeld('finite own-device scalar graph anchor required')
    if anchor.device != next(iter(s_raws.values())).device: raise CurveProgramHeld('same raw/anchor device required')
    trace = TraceSession(grammar, distribution_identity_sha256, anchor=anchor, replay=replay['trace'] if replay is not None else None)
    def decision(entry, law, observed=None):
        if value_context is not None and entry['stage'] == 'V':
            value_context.verify()
            for guard in guards:
                if guard._snapshot() != guard._versions: raise CurveProgramHeld('prior stage raw collection mutated')
        else:
            for guard in guards: guard.verify()
        path = entry['event_path']; stage = entry['stage']
        if generator is not None:
            try: value = registry.sample_value(law, generator)
            except SplitNumericalHold as error:
                error.evidence.update(event_path=path, completed_curve_values=copy.deepcopy(v_values), module_published_program=False)
                raise
            return trace.decision(path, stage, law, teacher_forced=True, observed=value)
        return trace.decision(path, stage, law, teacher_forced=teacher is not None, observed=observed)
    def finish(stopped):
        value_receipt = value_context.finish(v_values) if value_context is not None and not stopped else None
        for guard in guards: guard.verify()
        program = None if stopped else registry.materialize(selections, g_values, v_values)
        result = {'trace': trace.finish(), 'scores': trace.scores(), 'selections': copy.deepcopy(selections),
            'S_values': s_values, 'G_values': g_values, 'V_values': v_values, 'curve_calls': program,
            'stage_plans': plans, 'raw_collections': collections, 'stopped': stopped, 'additional_neural_forwards': 0,
            'raw_supplier_calls': sum(collections.values()), 'source_photo_calls': 0, 'renderer_calls': 0,
            'neural_controller_qualified': False, 'whole_mixed_policy_probability': False,
            'prepared_V_receipt': value_receipt}
        if teacher is not None and not stopped: result['restored_original_calls'] = teacher.restore_original(g_values=g_values, v_values=v_values)
        return result
    for slot in target_slots:
        p, f, c = registry.S_plan(slot); present = slot in teacher_slots if teacher is not None else None
        s_values[p['event_path']] = decision(p, registry.heads[p['query']['head']].distribution(s_raws[p['event_path']]), present)
        if s_values[p['event_path']]:
            s_values[f['event_path']] = decision(f, registry.heads[f['query']['head']].distribution(s_raws[f['event_path']]),
                observed_s[f['event_path']] if teacher is not None else None)
            if 'curves' in s_values[f['event_path']]:
                s_values[c['event_path']] = decision(c, registry.heads[c['query']['head']].distribution(s_raws[c['event_path']]),
                    observed_s[c['event_path']] if teacher is not None else None)
        selections.append(registry.selection_from_values(s_values, target_slot=slot))
    if not trace.checkpoint('S', registry.completion_bound(selections, noncurve_operation_calls=noncurve_operation_calls,
            masks=masks, noncurve_points=noncurve_points, unresolved=unresolved, limits=limits)): return finish(True)
    g_plan = registry.G_plan(selections); g_raws = obtain('G', g_plan)
    for entry in g_plan:
        g_values[entry['event_path']] = decision(entry, registry.heads[entry['query']['head']].distribution(g_raws[entry['event_path']]),
            observed_g[entry['event_path']] if teacher is not None else None)
        if not trace.checkpoint('G', registry.completion_bound(selections, actual_G=g_values,
                noncurve_operation_calls=noncurve_operation_calls, masks=masks, noncurve_points=noncurve_points,
                unresolved=unresolved, limits=limits)): return finish(True)
    v_plan = registry.V_plan(selections, g_values); v_raws = obtain('V', v_plan)
    if value_context_bounds is not None:
        value_context = registry.prepare_value_context(selections, g_values, v_raws, **value_context_bounds)
    for entry in v_plan:
        law = (registry.value_law(entry, v_raws[entry['event_path']], selections=selections, g_values=g_values, previous_values=v_values)
            if value_context is None else value_context.law(entry, previous_values=v_values))
        v_values[entry['event_path']] = decision(entry, law, observed_v[entry['event_path']] if teacher is not None else None)
    return finish(False)
