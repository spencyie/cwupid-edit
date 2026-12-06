"""Single-attempt stage lifecycle and exact neural-head event replay.

Round 13 §§2–4: at most seven shared passes; no hidden regeneration; actor and
reference score the same literal tape. This is not the full grammar compiler,
source-admission authority or durable whole-batch training controller.
"""
import copy
from functools import wraps
import hashlib
import inspect
from pathlib import Path
import torch
from action_units_v2 import digest
from action_units_v2.contract import require_sha
from policy_probability_v1 import TraceSession
from policy_probability_v1.trace import STAGES, completion_bound
from .core import SharedDecoder, MemoryBank, PrefixDecision
from .raster import RasterObservation
from policy_branching_v1 import Branch, BranchPlan
from policy_curve_events_v1 import ordered_integer_category


class DecoderHeld(RuntimeError): pass


def _guard(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        try: return method(self, *args, **kwargs)
        except BaseException as error:
            if self._status != 'held':
                self._status = 'held'; self._held_reason = type(error).__name__+': '+str(error)
            raise
    return guarded


def _versions(model):
    return (digest(model.config.to_dict()), model.role, tuple(sorted(model._heads.items())), tuple(sorted(model._operations.items())),
        tuple((n, id(t), t.data_ptr(), t._version, t.requires_grad) for n, t in model.named_parameters()),
        tuple((n, id(m), m.training) for n, m in model.named_modules()))


def _code():
    result = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}
    result.update({'branching/'+p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(inspect.getfile(BranchPlan)).parent.glob('*.py'))})
    result.update({'curve_events/'+p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(inspect.getfile(ordered_integer_category)).parent.glob('*.py'))})
    return result


class StageSession:
    def __init__(self, decoder, memory, *, expected_decoder_sha256, expected_backbone_component_sha256,
                 expected_context_sha256, renderer_sha256, grammar_sha256, distribution_identity_sha256,
                 max_fingerprint_bytes, replay=None, replay_plans=None):
        if type(decoder) is not SharedDecoder or type(memory) is not MemoryBank or memory.hidden_states[0].shape[0] != 1:
            raise ValueError('one actual shared-decoder attempt and its own backbone memory required')
        for name, value in (('decoder', expected_decoder_sha256), ('backbone', expected_backbone_component_sha256),
                ('context', expected_context_sha256), ('renderer', renderer_sha256)):
            require_sha(value, name)
        memory.verify()
        if (decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes) != expected_decoder_sha256
                or memory.role != decoder.role or memory.component_sha256 != expected_backbone_component_sha256
                or memory.context_sha256 != expected_context_sha256):
            raise ValueError('actual decoder/backbone/context binding differs')
        self._decoder = decoder; self._memory = memory; self._renderer_sha = renderer_sha256
        self._decoder_sha = expected_decoder_sha256
        self._version = _versions(decoder); self._code = _code()
        self._trace = TraceSession(grammar_sha256, distribution_identity_sha256,
            anchor=decoder.query_head.weight.reshape(-1)[0], replay=replay)
        self._status = 'open'; self._held_reason = None; self._pending = None
        self._position = -1; self._prefix = (); self._neural_passes = 0; self._replay = replay is not None
        self._stages = []; self._last_bound = None; self._plans = []; self._declared_paths = set()
        self._replay_plans = copy.deepcopy(replay_plans)
        if replay is not None and replay_plans is None:
            raise ValueError('neural replay requires the complete actual actor stage-plan receipt')
        if replay_plans is not None:
            body = {k: v for k, v in replay_plans.items() if k != 'plans_sha256'}
            if (replay is None or set(replay_plans) != {'schema', 'plans', 'trace_sha256', 'plans_sha256'}
                    or replay_plans['schema'] != 'neural-stage-plans/1' or digest(body) != replay_plans['plans_sha256']
                    or replay_plans['trace_sha256'] != replay['trace_sha256']
                    or not 1 <= len(replay_plans['plans']) <= len(STAGES)
                    or [p['stage'] for p in replay_plans['plans']] != list(STAGES[:len(replay_plans['plans'])])):
                raise ValueError('replay stage plans are not bound to the complete actual actor tape')

    @property
    def status(self): return self._status

    @property
    def prefix(self): return copy.deepcopy(self._prefix)

    @property
    def neural_passes(self): return self._neural_passes

    def _check(self):
        if self._status != 'open': raise DecoderHeld('attempt is '+self._status+': '+str(self._held_reason))
        self._memory.verify()
        if _versions(self._decoder) != self._version or _code() != self._code:
            raise DecoderHeld('decoder weights/configuration/mode/code changed during the attempt')

    @_guard
    def begin(self, stage, queries, *, raster=None, structural_program_sha256=None, branch_plan=None):
        self._check()
        if self._pending is not None or stage not in STAGES or STAGES.index(stage) != self._position+1:
            raise ValueError('each stage must follow exactly one committed previous stage')
        queries = tuple(queries)
        prior_paths = tuple(sorted(self._declared_paths))
        if branch_plan is None: branch_plan = BranchPlan(stage, tuple(Branch(q) for q in queries), previous_paths=prior_paths)
        if (type(branch_plan) is not BranchPlan or branch_plan.stage != stage
                or tuple(b.query for b in branch_plan.branches) != queries or branch_plan.previous_paths != prior_paths):
            raise ValueError('branch plan must bind every potential query and declared earlier-stage path')
        branch_plan.verify()
        if self._replay and any(b.conditions for b in branch_plan.branches) and self._replay_plans is None:
            raise ValueError('conditional replay requires the actual actor stage-plan receipt')
        if self._replay_plans is not None:
            if (len(self._plans) >= len(self._replay_plans['plans'])
                    or digest(branch_plan.packet) != digest(self._replay_plans['plans'][len(self._plans)])):
                raise ValueError('actor/reference potential-query domain or activation plan differs')
        if stage == 'V':
            if type(raster) is not RasterObservation: raise ValueError('actual sampled mask observation required before V')
            observation = raster.verify(source_sha256=self._memory.source_sha256[0],
                structural_program_sha256=structural_program_sha256)
            if observation['renderer_sha256'] != self._renderer_sha:
                raise ValueError('raster came from a different runtime identity')
        elif raster is not None or structural_program_sha256 is not None:
            raise ValueError('raster/structural observation cannot enter an earlier stage')
        for query in queries: self._decoder.check_query(query, stage)
        for branch in branch_plan.branches:
            if branch.integer_chain is not None:
                branch.integer_chain.check_head(stage, self._decoder.config.heads[self._decoder._heads[branch.query.head]])
            if branch.luminance_chain is not None:
                branch.luminance_chain.check_head(stage, self._decoder.config.heads[self._decoder._heads[branch.query.head]])
        if len({q.event_path(stage) for q in queries}) != len(queries): raise ValueError('duplicate event query')
        if queries:
            self._neural_passes += 1  # Count the invocation even when the forward fails.
            result = self._decoder(stage, (queries,), self._memory, prefixes=(self._prefix,),
                **({'rasters': (raster,), 'structural_program_sha256': (structural_program_sha256,)} if stage == 'V' else {}))[0]
        else: result = ()  # Explicitly skipped stage; no network invocation.
        self._check()
        self._pending = (stage, queries, result, copy.deepcopy(branch_plan))
        return {'stage': stage, 'queries': [q.event_path(stage) for q in queries],
            'neural_passes': self._neural_passes, 'skipped_empty_stage': not bool(queries)}

    @_guard
    def commit(self, *, generator=None, teacher_forced=False, observations=None, completion=None):
        self._check()
        if self._pending is None or type(teacher_forced) is not bool: raise ValueError('one pending pass and explicit collection mode required')
        stage, queries, raw_outputs, branch_plan = self._pending
        paths = {q.event_path(stage) for q in queries}
        if self._replay:
            if generator is not None or teacher_forced or observations is not None:
                raise ValueError('reference/replay consumes only the frozen literal tape')
        elif teacher_forced:
            if generator is not None or type(observations) is not dict or not set(observations) <= paths:
                raise ValueError('only exact original/fixture active observations are allowed')
        elif observations is not None or queries and generator is None:
            raise ValueError('actual sampling requires the explicit generator; no implicit targets')
        records = []; delivered = set(); raw_by_path = dict(zip((q.event_path(stage) for q in queries), raw_outputs))
        cursor = branch_plan.cursor(previous_values={p.query.event_path(p.stage): p.value for p in self._prefix})
        while (query := cursor.next()) is not None:
            raw = raw_by_path[query.event_path(stage)]
            spec = self._decoder.config.heads[self._decoder._heads[query.head]]
            path = query.event_path(stage)
            delivered.add(path)
            if teacher_forced and path not in observations: raise ValueError('missing actual active original/fixture observation')
            options = {} if self._replay else ({'teacher_forced': True, 'observed': observations[path]} if teacher_forced else {'generator': generator})
            value = self._trace.decision(path, stage, cursor.distribution(query, spec, raw), **options)
            cursor.accept(query, value)
        selected = cursor.finish(); records = list(selected['records'])
        if teacher_forced and set(observations) != delivered: raise ValueError('inactive descendants must not supply original/fixture targets')
        prefix = self._prefix+tuple(records)
        if stage != 'V':
            if not callable(completion): raise ValueError('schema-owned completion callback required after every S/T/G stage')
            packet = completion(stage, copy.deepcopy(prefix))
            check = completion_bound(packet['limits'], **{k: packet[k] for k in
                ('operation_calls', 'masks', 'fixed_points', 'unresolved', 'warp')})
            if digest(packet) != digest(check): raise ValueError('completion callback supplied inconsistent bounds')
            if records:
                if not self._trace.checkpoint(stage, packet): self._status = 'stopped'
            elif (not packet['necessary_count_bounds_fit']
                    or self._last_bound is not None and digest(packet) != digest(self._last_bound)
                    or self._last_bound is None and any((packet['operation_calls'], packet['masks'],
                        packet['fixed_points'], packet['unresolved'], packet['warp']))):
                # Empty stages introduce no new decisions/counts. A changed
                # stopping result here indicates a broken compiler callback.
                raise ValueError('empty stage cannot introduce an unrecorded stopping decision')
        elif completion is not None: raise ValueError('full-program legality is separate from prefix count checks')
        self._check_unless_stopped()
        self._prefix = prefix; self._position = STAGES.index(stage); self._pending = None
        if stage != 'V': self._last_bound = copy.deepcopy(packet)
        self._plans.append(branch_plan.packet); self._declared_paths.update(paths)
        self._stages.append({'stage': stage, 'query_count': len(queries), 'scored_or_forced_events': len(records),
            'inactive_paths': selected['inactive_paths'], 'plan_sha256': selected['plan_sha256'], 'neural_pass': bool(queries)})
        if stage == 'V': self._status = 'complete'
        return tuple(copy.deepcopy(r.value) for r in records)

    def _check_unless_stopped(self):
        if self._status == 'stopped':
            self._memory.verify()
            if _versions(self._decoder) != self._version or _code() != self._code:
                self._status = 'held'; raise DecoderHeld('decoder changed while stopping')
        else: self._check()

    @_guard
    def finish(self):
        if self._status not in ('complete', 'stopped') or self._pending is not None:
            raise ValueError('only complete/stopped attempts publish neural likelihoods')
        self._memory.verify()
        if _versions(self._decoder) != self._version or _code() != self._code:
            raise DecoderHeld('decoder changed before likelihood publication')
        trace = self._trace.finish(); scores = self._trace.scores()
        plan_body = {'schema': 'neural-stage-plans/1', 'plans': copy.deepcopy(self._plans), 'trace_sha256': trace['trace_sha256']}
        if self._replay_plans is not None and digest(plan_body) != digest({k: v for k, v in self._replay_plans.items() if k != 'plans_sha256'}):
            raise ValueError('missing or changed actor/reference stage plan')
        return {'trace': trace, 'scores': scores, 'neural_passes': self._neural_passes,
            'stages': copy.deepcopy(self._stages), 'context_sha256': self._memory.context_sha256,
            'backbone_component_sha256': self._memory.component_sha256, 'renderer_sha256': self._renderer_sha,
            'decoder_sha256': self._decoder_sha,
            'plan_receipt': {**plan_body, 'plans_sha256': digest(plan_body)}}
