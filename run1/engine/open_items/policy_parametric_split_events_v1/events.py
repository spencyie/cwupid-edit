"""Round13 §3; core §§3.1,18.2: exact strict native split conditional law.

One supplied bundle of V outputs defines all selected split parameters. Their
conditional measures use actual earlier values and future OMITTED defaults;
no neural forward, rejection sampling, integer grid or output repair occurs.
S/field/target selection and all other controls remain literal conditions.
"""
import copy
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import torch
import recipe_renderer
import policy_renderer_v3
from action_units_v2 import digest
from action_units_v2.contract import require_sha
from policy_decoder_v1 import HeadSpec, QueryKey
from policy_probability_v1 import CensoredNormal, ConditionalCensoredNormal, TraceSession
from policy_probability_v1.integer_transport import encode_integer_observations, restore_integer_observations
from policy_symbols_v1 import encode_mask_symbols, restore_mask_symbols
from policy_symbols_v1.binding import ALIASES
from policy_tools_v4.validation import validate

VERSION = 'native-parametric-split-conditional-events/1'
# Actual native parser requires this order, with native recipe defaults25/50/75.
FIELDS = ('ParametricShadowSplit', 'ParametricMidtoneSplit', 'ParametricHighlightSplit')


class SplitHeld(ValueError):
    """Incompatible source, support or unresolved numerics; no hidden retry."""


class SplitNumericalHold(SplitHeld):
    """Infrastructure/numerical hold, never a normal candidate outcome.

    No complete program/trace is published. A containing controller must freeze
    and retain the failed packet under its registered infrastructure policy;
    this module never retries a draw or renormalizes a policy after failure.
    """
    terminal = 'numerical_hold'
    retry_within_module = False

    def __init__(self, message, *, evidence=None):
        super().__init__(message); self.evidence = copy.deepcopy(evidence or {})


def _code():
    import policy_probability_v1.distributions as distributions
    import policy_probability_v1.conditional as conditional
    import policy_probability_v1.trace as trace
    import policy_probability_v1.integer_transport as transport
    import policy_symbols_v1.binding as symbols
    import policy_tools_v4.validation as validation
    return {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
        for m in (distributions, conditional, trace, transport, symbols, validation, recipe_renderer, policy_renderer_v3)} | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')}


def _query(field, target): return QueryKey('coverage_curves_'+field, 'curves', target)


def _native(params):
    params = copy.deepcopy(params); params.pop('target', None)
    # Owning parser only; this creates no renderer, source photograph or pixels.
    return policy_renderer_v3._tool_params('curves', params, {})


def sample_split(law, generator):
    """Qualified mixed measure, with strict binary64 quantile collision guards.

    The component and inverse-CDF arithmetic match the owning strict primitive.
    A continuous quantile that rounds to ANY retained atom is an explicit
    numerical hold. It is never reclassified as an atom, clamped, or redrawn.
    """
    from policy_probability_v1.distributions import _generator
    if type(law) is not ConditionalCensoredNormal:
        raise SplitHeld('actual qualified strict-neighbour measure required')
    _generator(generator, law.base.mean.device)
    with torch.no_grad():
        index = 0 if len(law._components) == 1 else int(torch.multinomial(
            torch.softmax(law._masses, dim=0), 1, generator=generator))
        atom, _ = law._components[index]
        if atom is not None: return atom
        u = torch.randint(1, 2**53, (), device=law.base.mean.device, generator=generator).to(torch.float64)/(2**53)
        log_u = u.log(); left, right = law.low, law.high
        try:
            total = law.base.normal_interval_log_mass(law.low, law.high)
            for _ in range(64):
                middle = left+(right-left)/2
                if middle in (left, right): break
                log_cdf = law.base.normal_interval_log_mass(law.low, middle)-total
                if bool(log_cdf < log_u): left = middle
                else: right = middle
        except ValueError as error:
            raise SplitNumericalHold('split inverse-CDF mass unresolved: '+str(error),
                evidence={'phase': 'inverse_cdf', 'bounds': [law.low, law.high]}) from error
        value = left+(right-left)/2
        if (not law.low < value < law.high or not law.previous < value < law.following
                or value in law.atoms):
            raise SplitNumericalHold('continuous split quantile collides with boundary/default atom at binary64 precision; no clamp or resampling',
                evidence={'phase': 'inverse_cdf', 'bounds': [law.low, law.high], 'retained_atoms': list(law.atoms),
                    'uniform_float64': float(u), 'rounded_quantile': value, 'selected_component': 'continuous',
                    'ideal_continuous_probability_of_atom': 0, 'finite_sampler_collision': True})
        return value


class SplitRegistry:
    """Frozen exact schema/default/head contract for the three split fields."""
    def __init__(self, schema):
        self.schema = copy.deepcopy(schema)
        self.params = copy.deepcopy(next(a for a in schema['$defs']['call']['oneOf']
            if a['properties']['op']['const'] == 'curves')['properties']['params'])
        self.defaults = {field: recipe_renderer.DEFAULTS[field] for field in FIELDS}
        self.low = 1.; self.high = 99.
        if (any(self.params['properties'].get(field) != {'type': 'number', 'minimum': 1, 'maximum': 99} for field in FIELDS)
                or tuple(self.defaults.values()) != (25, 50, 75)
                or any(policy_renderer_v3.parameter_bounds(field) != (1, 99) for field in FIELDS)):
            raise SplitHeld('actual continuous native[1,99] schema/default/bounds differ')
        self.heads = tuple(HeadSpec('coverage_curves_'+field, 'normal', ('V',),
            low=self.low, high=self.high, defaults=(self.defaults[field],)).checked() for field in FIELDS)
        self.identity = {'schema': VERSION, 'schema_sha256': digest(schema), 'fields': list(FIELDS),
            'defaults': copy.deepcopy(self.defaults), 'heads': [asdict(h) for h in self.heads], 'code_sha256': _code(),
            'ordering': 'native shadow<midtone<highlight, omitted values use native defaults',
            'joint_law': 'left-to-right product of original-unit strict-neighbour-conditioned censored normal/default mixtures',
            'future_anchor': 'nearest future omitted default; otherwise exclude99 while a later selected field remains, final field may include99',
            'scale_floor': 'existing1e-3 of original98-unit field range; never narrowed-neighbour range',
            'numerical_failures': 'strict inverse-CDF numerical holds plus local continuous/default-atom collision guard; no rounding/resampling',
            'selection_probability_implemented': False, 'whole_policy_qualified': False}
        self._sha = digest(self.identity)

    def verify(self):
        if (digest(self.identity) != self._sha or list(FIELDS) != self.identity['fields'] or digest(self.schema) != self.identity['schema_sha256']
                or self.defaults != self.identity['defaults'] or [asdict(h) for h in self.heads] != self.identity['heads']
                or _code() != self.identity['code_sha256'] or (self.low, self.high) != (1., 99.)
                or any(recipe_renderer.DEFAULTS[field] != self.defaults[field] for field in FIELDS)
                or self.params != next(a for a in self.schema['$defs']['call']['oneOf']
                    if a['properties']['op']['const'] == 'curves')['properties']['params']):
            raise SplitHeld('native split schema/default/head/source identity changed')

    def prepare(self, calls):
        self.verify(); before = digest(calls)
        transport = encode_integer_observations(calls, self.schema)
        symbols = encode_mask_symbols(transport['semantic_calls'], self.schema)
        prepared = PreparedSplits(self, transport, symbols)
        if digest(calls) != before: raise SplitHeld('original changed during read-only split preparation')
        return prepared


class PreparedSplits:
    """Conditional event layout over every curve call in one exact program.

    Original fieldsets, target/mask names, literal number types, call order and
    every unrelated control survive. Other values are not scored by this law.
    """
    def __init__(self, registry, transport, symbols):
        self.registry = registry
        self._transport = copy.deepcopy(transport); self._symbols = copy.deepcopy(symbols)
        self._calls = copy.deepcopy(symbols['bound_calls']); self._records = []; self._entries = []; self._original_values = {}
        for index, call in enumerate(self._calls):
            if call['op'] != 'curves': continue
            params = call['params']; _native(params)
            selected = tuple(field for field in FIELDS if field in params)
            target = -1 if 'target' not in params else ALIASES.index(params['target'])
            record = {'call_index': index, 'target_slot': target, 'selected': selected,
                'omitted': {field: registry.defaults[field] for field in FIELDS if field not in selected}}
            self._records.append(record)
            for field in selected:
                query = _query(field, target); path = query.event_path('V')
                if path in self._original_values: raise SplitHeld('duplicate absolute split/target event')
                self._entries.append({'call_index': index, 'target_slot': target, 'field': field,
                    'query': asdict(query), 'event_path': path})
                self._original_values[path] = copy.deepcopy(params[field])
        self._condition = {'registry_sha256': registry._sha, 'records': copy.deepcopy(self._records),
            'scope': 'conditional V split law only; all selections and other controls unscored'}
        self._state_sha = self._digest()

    def _digest(self):
        return digest({'transport': self._transport, 'symbols': self._symbols, 'calls': self._calls,
            'records': self._records, 'entries': self._entries, 'original_values': self._original_values,
            'condition': self._condition})

    def verify(self):
        self.registry.verify()
        if self._digest() != self._state_sha: raise SplitHeld('prepared original or split layout changed')

    @property
    def original_sha256(self): return self._transport['original_program_sha256']
    @property
    def condition(self): self.verify(); return copy.deepcopy(self._condition)
    @property
    def query_plan(self): self.verify(); return copy.deepcopy(self._entries)
    @property
    def original_values(self): self.verify(); return copy.deepcopy(self._original_values)

    def _raws(self, raws):
        if type(raws) is not dict or set(raws) != {entry['event_path'] for entry in self._entries}:
            raise SplitHeld('one complete precomputed V output collection required; no missing/extra head')
        if any(not isinstance(raw, torch.Tensor) or raw.ndim != 1 or raw.shape != (4,)
                or not raw.is_floating_point() or not bool(torch.isfinite(raw).all()) for raw in raws.values()):
            raise SplitHeld('complete finite mean/logscale/normal+default logits required before RNG')
        if any(torch.is_inference(raw) for raw in raws.values()):
            raise SplitHeld('V outputs must be copied outside their inference lease before guarded use')
        if len({(raw.device, raw.dtype) for raw in raws.values()}) > 1:
            raise SplitHeld('one numerical device/dtype required for the complete V collection')
        # Validate every base field scale before any sequential event/RNG,
        # including a finite log-scale whose exponential would overflow.
        for entry in self._entries:
            raw = raws[entry['event_path']]
            try:
                CensoredNormal(self.registry.low, self.registry.high, raw[0], raw[1],
                    defaults=(self.registry.defaults[entry['field']],), atom_logits=raw[2:])
            except ValueError as error:
                raise SplitNumericalHold('split base law unresolved: '+str(error),
                    evidence={'phase': 'raw_bundle_validation', 'event_path': entry['event_path'],
                        'completed_events': 0, 'module_published_program': False}) from error
        return raws

    def _bounds(self, index, previous_values):
        if type(index) is not int or not 0 <= index < len(self._entries): raise SplitHeld('actual selected split event index required')
        expected = {entry['event_path'] for entry in self._entries[:index]}
        if type(previous_values) is not dict or set(previous_values) != expected:
            raise SplitHeld('only the complete actual prior split prefix is allowed; no future teacher values')
        entry = self._entries[index]; field_index = FIELDS.index(entry['field'])
        record = next(r for r in self._records if r['call_index'] == entry['call_index'])
        if field_index == 0: previous = self.registry.low-1.
        else:
            field = FIELDS[field_index-1]
            previous = previous_values[_query(field, entry['target_slot']).event_path('V')] if field in record['selected'] else self.registry.defaults[field]
        following = next((self.registry.defaults[field] for field in FIELDS[field_index+1:] if field not in record['selected']), None)
        if following is None:
            # Native99 may be the final highlight atom. A preceding selected
            # split cannot equal99 because another strict successor must fit.
            following = self.registry.high if any(field in record['selected'] for field in FIELDS[field_index+1:]) else self.registry.high+1.
        if (type(previous) not in (int, float) or not math.isfinite(previous)
                or field_index and not self.registry.low <= previous < min(following, self.registry.high)):
            raise SplitHeld('actual previous split cannot extend to a legal native suffix')
        return previous, following

    def factor(self, index, raw, *, previous_values):
        """A qualified existing primitive; actual prefix only, no new forward."""
        self.verify()
        if (not isinstance(raw, torch.Tensor) or raw.shape != (4,) or not raw.is_floating_point()
                or not bool(torch.isfinite(raw).all())):
            raise SplitHeld('one complete finite four-parameter split head required')
        return self._factor(index, raw, previous_values)

    def _factor(self, index, raw, previous_values):
        previous, following = self._bounds(index, previous_values)
        default = self.registry.defaults[self._entries[index]['field']]
        try:
            base = CensoredNormal(self.registry.low, self.registry.high, raw[0], raw[1],
                defaults=(default,), atom_logits=raw[2:])
            return ConditionalCensoredNormal(base, previous, following)
        except ValueError as error:
            raise SplitNumericalHold('strict split conditional mass unresolved: '+str(error),
                evidence={'phase': 'conditional_normalization', 'previous': previous, 'following': following}) from error

    def log_prob(self, values, raws, *, normalized=False):
        """Whole conditional product under original-unit mixed measure."""
        self.verify(); self._raws(raws)
        if type(normalized) is not bool or type(values) is not dict or set(values) != set(raws):
            raise SplitHeld('one complete observed split vector and explicit coordinate convention required')
        zero = next(iter(raws.values())).sum()*0 if raws else torch.tensor(0., dtype=torch.float64)
        result = zero; previous = {}
        for index, entry in enumerate(self._entries):
            path = entry['event_path']; law = self._factor(index, raws[path], previous)
            lp = law.log_prob(values[path], normalized=normalized)
            if not bool(torch.isfinite(lp)):
                if bool(torch.isneginf(lp)): return zero-float('inf')
                raise SplitHeld('nonfinite split probability; no dropped event')
            result = result+lp; previous[path] = copy.deepcopy(values[path])
        if self._digest() != self._state_sha: raise SplitHeld('original changed during joint split scoring')
        return result

    def materialize(self, values):
        self.verify()
        if type(values) is not dict or set(values) != {entry['event_path'] for entry in self._entries}:
            raise SplitHeld('every selected field required; omissions cannot be repaired')
        calls = copy.deepcopy(self._calls)
        for entry in self._entries: calls[entry['call_index']]['params'][entry['field']] = copy.deepcopy(values[entry['event_path']])
        validate({'calls': calls}, self.registry.schema)
        for record in self._records: _native(calls[record['call_index']]['params'])
        return calls

    def restore_original(self, *, values=None):
        self.verify(); calls = self.materialize(self._original_values if values is None else values)
        symbols = copy.deepcopy(self._symbols); symbols['bound_calls'] = calls
        semantic = restore_mask_symbols(symbols, self.registry.schema, original_program_sha256=symbols['original_program_sha256'])
        transport = copy.deepcopy(self._transport); transport['semantic_calls'] = semantic
        original = restore_integer_observations(transport, self.registry.schema, original_program_sha256=self.original_sha256)
        if digest(original) != self.original_sha256: raise SplitHeld('exact original split transport differs')
        return original

    def run(self, raws, *, conditioning_sha256, distribution_identity_sha256,
            teacher_forced=False, generator=None, replay=None, anchor=None):
        """Sequential scalar arithmetic over ONE already collected neural bundle."""
        self.verify(); self._raws(raws)
        require_sha(conditioning_sha256, 'actual source/context condition')
        require_sha(distribution_identity_sha256, 'actual raw-head/model component identity')
        if type(teacher_forced) is not bool or sum((teacher_forced, generator is not None, replay is not None)) != 1:
            raise SplitHeld('one original teacher, fresh RNG, or immutable reference replay mode required')
        if anchor is None: anchor = next(iter(raws.values())).sum()*0 if raws else torch.tensor(0., dtype=torch.float64)
        if (not isinstance(anchor, torch.Tensor) or anchor.ndim != 0 or not anchor.is_floating_point()
                or not bool(torch.isfinite(anchor)) or raws and anchor.device != next(iter(raws.values())).device):
            raise SplitHeld('finite floating own-device scalar graph anchor required before RNG')
        grammar = digest({'condition': self._condition, 'context_sha256': conditioning_sha256, 'registry': self.registry.identity})
        trace = TraceSession(grammar, distribution_identity_sha256, anchor=anchor,
            replay=replay['trace'] if replay is not None else None)
        raw_identity = {key: (id(raw), raw._version, raw.shape, raw.dtype, raw.device) for key, raw in raws.items()}
        def guard_raws():
            if {key: (id(raw), raw._version, raw.shape, raw.dtype, raw.device) for key, raw in raws.items()} != raw_identity:
                raise SplitHeld('precomputed V collection changed during sequential arithmetic')
        values = {}; factors = []
        for index, entry in enumerate(self._entries):
            guard_raws()
            path = entry['event_path']
            try:
                law = self._factor(index, raws[path], values)
            except SplitNumericalHold as error:
                error.evidence.update(event_path=path, completed_events=len(values), committed_values=copy.deepcopy(values), module_published_program=False)
                raise
            factors.append({'event_path': path, 'previous': law.previous, 'following': law.following,
                'retained_atoms': list(law.atoms), 'log_normalizer': float(law.log_normalizer.detach())})
            if generator is not None:
                # TraceSession's observed-value route scores this internally
                # generated value under the SAME qualified measure. It is not
                # an original demonstration or a fabricated teacher label.
                try:
                    sampled = sample_split(law, generator)
                except SplitNumericalHold as error:
                    error.evidence.update(event_path=path, completed_events=len(values), committed_values=copy.deepcopy(values), module_published_program=False)
                    raise
                values[path] = trace.decision(path, 'V', law, teacher_forced=True, observed=sampled)
            else:
                values[path] = trace.decision(path, 'V', law, teacher_forced=teacher_forced,
                    observed=self._original_values[path] if teacher_forced else None)
        guard_raws()
        receipt = trace.finish(); scores = trace.scores(); program = self.materialize(values)
        self.verify()
        return {'trace': receipt, 'scores': scores, 'values': values, 'program': program,
            'restored_original_calls': self.restore_original(values=values) if teacher_forced else None,
            'condition_sha256': digest(self._condition), 'grammar_sha256': grammar, 'factor_support': factors,
            'V_queries': len(self._entries), 'provided_V_output_collections': 1,
            'collection_mode': 'original_teacher' if teacher_forced else 'sampled' if generator is not None else 'reference_replay',
            'additional_neural_forwards': 0, 'conditional_split_probability_implemented': True,
            'selection_probability_implemented': False, 'full_policy_qualified': False,
            'native_split_order_checked': True, 'normalization': 'product of individually normalized strict-neighbour mixed measures',
            'full_program_legality_checked': False, 'source_photo_calls': 0, 'renderer_calls': 0,
            'neural_calls': 0, 'training_updates': 0, 'optimizer_steps': 0, 'production_labels': 0}
