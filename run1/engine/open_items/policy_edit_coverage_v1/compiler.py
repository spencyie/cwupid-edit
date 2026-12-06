"""Core §§3.1,18.2; adopted contract gate2 and Round13 §§2–4.

Compose native mask geometry and twenty-two mixed value operations with all
four point-curve channels, parametric controls and registered look fields.
S/T and operation/field/channel selection remain explicit LITERAL CONDITIONS.
This query compiler is not a neural whole-policy law or source admission.
"""
import copy
from dataclasses import asdict
import hashlib
from pathlib import Path
import recipe_renderer
from action_units_v2 import digest
from policy_decoder_v1 import DecoderConfig, HeadSpec, OperationSpec, QueryKey
from policy_curve_events_v1 import project_curve
from policy_curve_events_v1.events import ordered_integer_category, POSITIONS, MINIMUM, MAXIMUM
from policy_mask_geometry_events_v1 import GeometryRegistry
from policy_mixed_values_profile_v1.controller import OPERATIONS as BASE_OPERATIONS, _fields, _head, _value_head, mixed_fixed_config
from policy_probability_v1.integer_transport import encode_integer_observations, restore_integer_observations
from policy_symbols_v1 import encode_mask_symbols, restore_mask_symbols
from policy_symbols_v1.binding import ALIASES
from policy_tools_v4.validation import validate

VERSION = 'exact-mixed-native-curve-look-query-compiler/1'
OPERATIONS = tuple(sorted((*BASE_OPERATIONS, 'curves', 'look')))
CHANNELS = tuple(sorted(('ToneCurvePV2012', 'ToneCurvePV2012Red', 'ToneCurvePV2012Green', 'ToneCurvePV2012Blue')))
FLAGS = (False, True, 'False', 'True')
SPLITS = ('ParametricShadowSplit', 'ParametricMidtoneSplit', 'ParametricHighlightSplit')


class CoverageHeld(ValueError):
    """The complete original is held; no partial projection is admitted."""


def _key(query):
    if isinstance(query, QueryKey):
        result = asdict(query); result['tree_path'] = list(result['tree_path']); return result
    return copy.deepcopy(query)


def _query(value):
    value = copy.deepcopy(value); value['tree_path'] = tuple(value['tree_path']); return QueryKey(**value)


def _path(stage, query): return _query(query).event_path(stage)


def _code():
    from policy_curve_events_v1 import events
    from policy_mixed_values_profile_v1 import controller
    from policy_mask_geometry_events_v1 import geometry
    return {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
        for m in (events, controller, geometry, recipe_renderer)} | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')}


class EditCompiler:
    """Reusable source/schema-bound compiler with complete all-or-nothing scope.

    This object owns no model, photograph, renderer, optimizer or RNG. Limits
    are the native schema/runtime limits; callers must separately bind neural
    query/prefix/memory/byte bounds and full-program legality.
    """
    def __init__(self, schema):
        self.schema = copy.deepcopy(schema)
        self.layout, self.definitions, self.defaults = _fields(self.schema)
        self.geometry = GeometryRegistry(self.schema)
        alternatives = {a['properties']['op']['const']: a['properties']['params'] for a in schema['$defs']['call']['oneOf']}
        self.params = {op: copy.deepcopy(alternatives[op]) for op in OPERATIONS}
        curves = self.params['curves']['properties']; look = self.params['look']['properties']
        if (tuple(sorted(curves['curves']['properties'])) != CHANNELS
                or curves['curves'].get('required') != [] or curves['curves'].get('additionalProperties') is not False
                or self.params['look'].get('required') != ['name'] or look['name'].get('type') != 'string'
                or type(look['name'].get('enum')) is not list or not look['name']['enum']
                or look['amount'] != {'type': 'number', 'minimum': 0.0, 'maximum': 2.0}
                or look['OverrideLookVignette'] != {'oneOf': [{'type': 'boolean'}, {'enum': ['True', 'False']}]}
                or set(curves)-{'curves', 'target'} != {'ParametricDarks','ParametricHighlights','ParametricLights','ParametricShadows',*SPLITS}):
            raise CoverageHeld('actual closed curve/look schema differs; no guessed support')
        self.heads = dict(self.geometry.heads)
        for op in BASE_OPERATIONS:
            for field, spec in self.definitions[op].items():
                head = _value_head(op, field, spec, self.defaults[op][field]); self.heads[head.name] = head
        self.heads['coverage_curve_x'] = HeadSpec('coverage_curve_x', 'knot_vector', ('G',), size=POSITIONS, minimum=MINIMUM, maximum=MAXIMUM)
        self.heads['coverage_curve_y'] = HeadSpec('coverage_curve_y', 'categorical', ('V',), values=tuple(range(POSITIONS)))
        for field in sorted(set(curves)-{'curves', 'target'}):
            spec = curves[field]
            default = recipe_renderer.DEFAULTS.get(field, 0)
            self.heads['coverage_curves_'+field] = HeadSpec('coverage_curves_'+field, 'normal', ('V',),
                low=spec['minimum'], high=spec['maximum'], defaults=(default,))
        self.heads['coverage_look_name'] = HeadSpec('coverage_look_name', 'categorical', ('V',), values=tuple(look['name']['enum']))
        self.heads['coverage_look_amount'] = HeadSpec('coverage_look_amount', 'normal', ('V',), low=0., high=2., defaults=(1.,))
        self.heads['coverage_look_flag'] = HeadSpec('coverage_look_flag', 'categorical', ('V',), values=FLAGS)
        for head in self.heads.values(): head.checked()
        self.identity = {'schema': VERSION, 'schema_sha256': digest(self.schema), 'operations': list(OPERATIONS),
            'head_specs': {k: asdict(v) for k, v in sorted(self.heads.items())}, 'code_sha256': _code(),
            'selection_scope': 'literal complete S/T and operation/field/channel selections, not a probability law',
            'curve_constraints': 'x cardinality2..64; per-channel integer y chains; parametric split ordering requires whole-program validation',
            'look_scope': 'schema-registered enum and amount; executable resource/profile/pixel qualification separate',
            'full_neural_grammar_qualified': False}
        self._identity_sha = digest(self.identity)

    def verify(self):
        if (digest(self.schema) != self.identity['schema_sha256'] or digest(self.identity) != self._identity_sha
                or _code() != self.identity['code_sha256']
                or {k: asdict(v) for k, v in sorted(self.heads.items())} != self.identity['head_specs']):
            raise CoverageHeld('compiler source/schema/head identity changed')
        self.layout.verify(); self.geometry.verify()

    def compile(self, calls):
        self.verify()
        if type(calls) is not list or any(type(c) is not dict or c.get('op') not in (*OPERATIONS, 'mask') for c in calls):
            raise CoverageHeld('whole original outside mask/twenty-four-operation scope; no field dropping')
        before = digest(calls)
        transport = encode_integer_observations(calls, self.schema)
        symbols = encode_mask_symbols(transport['semantic_calls'], self.schema)
        result = CompiledEdit(self, transport, symbols)
        if digest(calls) != before: raise CoverageHeld('original changed during exact compilation')
        return result


def mixed_curve_config(schema, *, memory_width, memory_layers, width, layers, attention_heads, feedforward_width):
    """Compatible shared G/V registry; literal S/T heads are never scored.

    Native parametric split ordering and look-resource validity still require
    the complete executor guard. This does not instantiate a neural controller.
    """
    dims = dict(memory_width=memory_width, memory_layers=memory_layers, width=width,
        layers=layers, attention_heads=attention_heads, feedforward_width=feedforward_width)
    base = mixed_fixed_config(schema, **dims); compiler = EditCompiler(schema)
    heads = {h.name: h for h in base.heads}; heads.update(compiler.heads)
    for op in ('curves', 'look'):
        heads['fixed_'+op+'_presence'] = HeadSpec('fixed_'+op+'_presence', 'presence', ('S',))
    operations = list(base.operations)
    for op in ('curves', 'look'):
        definition = compiler.layout.operations[op]
        operations.append(OperationSpec(op, definition['global'], definition['local']))
    return DecoderConfig(**dims, operations=tuple(operations), heads=tuple(heads.values())).checked()


class CompiledEdit:
    def __init__(self, compiler, transport, symbols):
        self.compiler = compiler
        self._transport = copy.deepcopy(transport); self._symbols = copy.deepcopy(symbols)
        calls = symbols['bound_calls']; self._bound = copy.deepcopy(calls)
        self._masks = {}; self._curves = {}; self._numeric = []; self._g = []; self._observed_G = {}; self._observed_V = {}
        selection = []
        for index, call in enumerate(calls):
            op = call['op']; params = call['params']; slot = ALIASES.index(params['name']) if op == 'mask' else (-1 if 'target' not in params else ALIASES.index(params['target']))
            if (op, slot) not in compiler.layout.slots: raise CoverageHeld('operation/target slot outside actual native domain')
            selected = {'operation': op, 'target_slot': slot, 'call_index': index, 'fields': sorted(set(params)-{'target'})}
            if op == 'mask':
                event = compiler.geometry.prepare(params['spec'], mask_slot=slot); self._masks[index] = event
                packet = event.packet
                selected['mask_structure'] = {k: copy.deepcopy(packet[k]) for k in ('template', 'nodes', 'physical_points')}
                for position, entry in enumerate(packet['queries']):
                    query = _key(entry['query']); row = {'stage': 'G', 'query': query, 'event_path': _path('G', query),
                        'call_index': index, 'field_path': ['spec', *entry['json_path']], 'mask_query_index': position,
                        'support': copy.deepcopy(entry['support'])}
                    if 'constraint' in entry: row['constraint'] = copy.deepcopy(entry['constraint'])
                    self._g.append(row); self._observed_G[row['event_path']] = copy.deepcopy(entry['value'])
            elif op == 'curves':
                selected['curve_object_present'] = 'curves' in params
                selected['channels'] = sorted(params.get('curves', {}))
                for channel, points in params.get('curves', {}).items():
                    packet = project_curve(points); self._curves[(index, channel)] = packet
                    query = _key(QueryKey('coverage_curve_x', op, slot, component_index=CHANNELS.index(channel)))
                    row = {'stage': 'G', 'query': query, 'event_path': _path('G', query), 'call_index': index,
                        'channel': channel, 'support': {'kind': 'cardinality_bernoulli', 'positions': POSITIONS, 'minimum': MINIMUM, 'maximum': MAXIMUM}}
                    self._g.append(row); self._observed_G[row['event_path']] = copy.deepcopy(packet['x_knots'])
                for field in sorted(set(params)-{'target', 'curves'}):
                    self._add_numeric(index, op, slot, field, 'coverage_curves_'+field, params[field])
            else:
                for field in sorted(set(params)-{'target'}):
                    if op == 'look':
                        head = {'name': 'coverage_look_name', 'amount': 'coverage_look_amount', 'OverrideLookVignette': 'coverage_look_flag'}[field]
                    else:
                        if field not in compiler.definitions[op]: raise CoverageHeld('unmapped native field; whole original held')
                        head = _head(op, field)
                    self._add_numeric(index, op, slot, field, head, params[field])
            selection.append(selected)
        self._g.sort(key=lambda x: (x['call_index'], x['event_path']))
        if len({e['event_path'] for e in self._g}) != len(self._g): raise CoverageHeld('geometry query collision')
        self._condition = {'compiler_identity_sha256': compiler._identity_sha, 'selection': selection,
            'scope': 'fixed literal S/T and operation/field/channel selection; G and V observations are separate',
            'native_call_order': list(range(len(calls))), 'mask_alias_order': list(ALIASES[:len(self._masks)])}
        self._state_sha = self._state_digest()

    def _add_numeric(self, index, op, slot, field, head, value):
        query = _key(QueryKey(head, op, slot)); path = _path('V', query)
        self._numeric.append({'stage': 'V', 'query': query, 'event_path': path, 'call_index': index, 'field_path': [field]})
        if path in self._observed_V: raise CoverageHeld('native value query collision')
        self._observed_V[path] = copy.deepcopy(value)

    def _state_digest(self):
        return digest({'transport': self._transport, 'symbols': self._symbols, 'bound': self._bound,
            'G': self._g, 'observed_G': self._observed_G, 'numeric': self._numeric, 'observed_V': self._observed_V,
            'curves': [[list(k), v] for k, v in self._curves.items()], 'condition': self._condition})

    def verify(self):
        self.compiler.verify()
        if self._state_digest() != self._state_sha: raise CoverageHeld('compiled original or query plan mutated')
        for event in self._masks.values(): event.verify()

    @property
    def original_sha256(self): return self._transport['original_program_sha256']
    @property
    def condition(self): self.verify(); return copy.deepcopy(self._condition)
    @property
    def G_plan(self): self.verify(); return copy.deepcopy(self._g)
    @property
    def original_G(self): self.verify(); return copy.deepcopy(self._observed_G)
    @property
    def bound_calls_sha256(self): return digest(self._bound)

    def _g_values(self, values):
        if type(values) is not dict or set(values) != {e['event_path'] for e in self._g}:
            raise CoverageHeld('one complete G bundle required; no truncation')
        return copy.deepcopy(values)

    def v_plan(self, g_values):
        """Build V addresses AFTER actual G x-knots; no original y enters plan."""
        self.verify(); return self._v_plan(g_values)

    def _v_plan(self, g_values):
        g_values = self._g_values(g_values); rows = copy.deepcopy(self._numeric)
        for entry in self._g:
            if 'channel' not in entry: continue
            xs = g_values[entry['event_path']]
            if (type(xs) not in (list, tuple) or len(xs) != POSITIONS or any(type(x) is not bool for x in xs)
                    or not MINIMUM <= sum(xs) <= MAXIMUM):
                raise CoverageHeld('complete actual cardinality-constrained x vector required')
            previous = None
            for x, present in enumerate(xs):
                if not present: continue
                query = copy.deepcopy(entry['query']); query['head'] = 'coverage_curve_y'; query['record_index'] = x
                path = _path('V', query)
                rows.append({'stage': 'V', 'query': query, 'event_path': path, 'call_index': entry['call_index'],
                    'channel': entry['channel'], 'x': x,
                    'constraint': {'kind': 'ordered_integer_category', 'previous_event_path': previous, 'low': 0, 'high': POSITIONS-1}})
                previous = path
        if len({e['event_path'] for e in rows}) != len(rows): raise CoverageHeld('value query collision')
        return rows

    @property
    def original_V(self):
        self.verify(); return self._original_V()

    def _original_V(self):
        result = copy.deepcopy(self._observed_V)
        for entry in self._v_plan(self._observed_G):
            if 'channel' in entry:
                packet = self._curves[(entry['call_index'], entry['channel'])]
                xs = [x for x, chosen in enumerate(packet['x_knots']) if chosen]
                result[entry['event_path']] = packet['y_values'][xs.index(entry['x'])]
        return result

    def value_law(self, entry, raw, *, g_values, previous_values):
        """Use each channel's own actual predecessor; reset between channels."""
        self.verify()
        if not any(digest(entry) == digest(actual) for actual in self.v_plan(g_values)):
            raise CoverageHeld('descriptor is not in the actual G-conditioned V plan')
        if entry.get('stage') != 'V': raise CoverageHeld('actual V descriptor required')
        query = _query(entry['query']); head = self.compiler.heads[query.head]
        if 'channel' not in entry: return head.distribution(raw)
        constraint = entry['constraint']; previous = constraint['previous_event_path']
        if previous is not None and previous not in previous_values: raise CoverageHeld('actual earlier same-channel y required')
        return ordered_integer_category(raw, low=constraint['low'], high=constraint['high'],
            previous=previous_values[previous] if previous is not None else None)

    def materialize(self, g_values, v_values):
        """Complete native alias program from actual G/V, preserving fixed fields."""
        self.verify(); return self._materialize(g_values, v_values)

    def _materialize(self, g_values, v_values):
        g_values = self._g_values(g_values); plan = self._v_plan(g_values)
        if type(v_values) is not dict or set(v_values) != {e['event_path'] for e in plan}:
            raise CoverageHeld('one complete actual V bundle required; no omitted field repair')
        calls = copy.deepcopy(self._bound)
        for index, events in self._masks.items():
            entries = sorted((e for e in self._g if e['call_index'] == index), key=lambda e: e['mask_query_index'])
            calls[index]['params']['spec'] = events.materialize([g_values[e['event_path']] for e in entries])
        for (index, channel) in self._curves: calls[index]['params']['curves'][channel] = []
        for entry in plan:
            params = calls[entry['call_index']]['params']; value = copy.deepcopy(v_values[entry['event_path']])
            if 'channel' in entry: params['curves'][entry['channel']].append([entry['x'], value])
            else: params[entry['field_path'][0]] = value
        validate({'calls': calls}, self.compiler.schema)
        # Match the declared curve y chain too; schema alone does not enforce it.
        for index, channel in self._curves: project_curve(calls[index]['params']['curves'][channel])
        return calls

    def restore_original(self):
        return self.restore_original_with_summary()[0]

    def restore_original_with_summary(self):
        """Verify once around a complete composition; return exact calls and counts.

        Internal methods share this verification scope. Public entry points
        still verify independently, avoiding repeated whole-schema hashing
        during a single indivisible metadata operation.
        """
        self.verify(); calls = self._materialize(self._observed_G, self._original_V())
        if digest(calls) != digest(self._bound): raise CoverageHeld('complete numeric composition changed original bound program')
        symbols = copy.deepcopy(self._symbols); symbols['bound_calls'] = calls
        semantic = restore_mask_symbols(symbols, self.compiler.schema, original_program_sha256=symbols['original_program_sha256'])
        transport = copy.deepcopy(self._transport); transport['semantic_calls'] = semantic
        restored = restore_integer_observations(transport, self.compiler.schema, original_program_sha256=self.original_sha256)
        if digest(restored) != self.original_sha256: raise CoverageHeld('exact original restoration differs')
        g = self._g; v = self._v_plan(self._observed_G)
        summary = {'G_queries': len(g), 'V_queries': len(v),
            'mask_G_queries': sum('mask_query_index' in e for e in g),
            'curve_G_vectors': sum('channel' in e for e in g),
            'curve_y_V_queries': sum('channel' in e for e in v),
            'native_V_queries': sum('channel' not in e for e in v),
            'mask_definitions': len(self._masks),
            'mask_physical_points': sum(e.packet['physical_points'] for e in self._masks.values()),
            'curve_physical_points': sum(len(p['y_values']) for p in self._curves.values()),
            'bound_calls_sha256': digest(self._bound)}
        if self._state_digest() != self._state_sha:
            raise CoverageHeld('compiled original changed during full restoration')
        return restored, summary
