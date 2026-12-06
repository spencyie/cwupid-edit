"""Adopted core §§13.3,16: one edit plus at most one complete replacement.

Caller-supplied assessor/comparison identities must be qualified separately.
Their receipts are bound here, never invented or inferred from target distance.
No model inference, reward, admission, retry loop or semantic judge lives here.
"""
import copy
import hashlib
import math
from pathlib import Path
import threading
import uuid

import numpy as np
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_tools_v4 import ToolsSession, payload
from policy_safety_v1 import ArtifactRejected

VERSION = 'original-source-replacement/20261029-v1'


def identity():
    return {'version': VERSION, 'files': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('__init__.py', 'episode.py', 'journal.py', 'durable.py')}}


class EpisodeClosed(ValueError):
    pass


class EpisodePending(RuntimeError):
    """Infrastructure/binding fault: retain incumbent and stop this episode."""


class _InvalidProgram(ValueError):
    pass


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _source(session):
    context = session._context
    if hasattr(context, 'original'):
        source, expected = context.original, context.original_sha256
    else:
        source, expected = context.frame.source_rgb, context.frame.source_sha256
    if pixel_sha256(source) != expected:
        raise EpisodePending('immutable source changed')
    return source, expected


class ReplacementEpisode:
    """Serialized, bounded execution over exact ToolsSession instances.

    All submitted programs consume an attempt, including invalid programs.
    Infrastructure faults hold the episode; no new generation or hidden retry
    is allowed here. Legacy step() retains its separate four-plus-one behavior.
    """
    def __init__(self, session, *, request_sha256, requirement_ids,
                 assessor_identity_sha256, comparison_identity_sha256):
        import training_executor
        shared = session if type(session) is training_executor.PolicyExecution else None
        if shared is not None:
            shared._current()
            session = shared._session
            if session.provenance.get('mode') != 'caller_released':
                raise ValueError('shared execution must retain caller admission')
        if type(session) is not ToolsSession:
            raise ValueError('exact ToolsSession or admitted PolicyExecution required')
        if any(not _sha(v) for v in (request_sha256, assessor_identity_sha256, comparison_identity_sha256)):
            raise ValueError('explicit frozen request/assessor/comparison SHA256 identities required')
        if assessor_identity_sha256 == comparison_identity_sha256:
            raise ValueError('repair assessor cannot certify its own comparison evidence')
        if (not isinstance(requirement_ids, (tuple, list)) or not requirement_ids
                or any(not isinstance(v, str) or not v for v in requirement_ids)
                or len(set(requirement_ids)) != len(requirement_ids)):
            raise ValueError('explicit unique required evidence IDs required')
        if (session._state.calls or session.ordinary or session.reflection
                or session.transaction_outcome()['status'] != 'not_attempted'):
            raise ValueError('episode requires a fresh source session')
        self._seed = session.fresh_from_original()
        self._shared_execution = shared
        source, source_sha = _source(self._seed)
        self._original = source.copy(); self._original.setflags(write=False)
        self._binding = {'episode_nonce': str(uuid.uuid4()),
            'request_sha256': request_sha256, 'requirement_ids': list(requirement_ids),
            'assessor_identity_sha256': assessor_identity_sha256, 'comparison_identity_sha256': comparison_identity_sha256,
            'source_sha256': source_sha, 'source_id': getattr(self._seed._context, 'source_id', self._seed._context.frame.source_id),
            'source_recipe_sha256': digest(self._seed._context.template),
            'provenance_sha256': digest(self._seed.provenance),
            'shared_executor_binding': None if shared is None else copy.deepcopy(shared._binding),
            'shared_bootstrap_snapshot': None if shared is None else shared.snapshot(),
            'shared_bootstrap_outcome': None if shared is None else shared.transaction_outcome(),
            'tool_contract_sha256': self._seed.contract['contract_sha256'], 'episode_identity': identity()}
        self.episode_id = digest(self._binding)
        self._attempts = []; self._executions = {}; self._images = {}; self._snapshots = {}
        self._selected = 'original'; self._current = 'original'; self._status = 'ready'
        self._decision = None; self._lock = threading.RLock()

    def _check(self):
        if self._status in ('closed', 'infrastructure_hold'):
            raise EpisodeClosed(self._status)
        try:
            if identity() != self._binding['episode_identity']:
                raise EpisodePending('episode code changed')
            if self._shared_execution is not None:
                self._shared_execution._current()
                if self._shared_execution._binding != self._binding['shared_executor_binding']:
                    raise EpisodePending('admitted shared executor binding changed')
                if self._shared_execution.snapshot() != self._binding['shared_bootstrap_snapshot']:
                    raise EpisodePending('bootstrap execution was used outside its replacement episode')
                if self._shared_execution.transaction_outcome() != self._binding['shared_bootstrap_outcome']:
                    raise EpisodePending('bootstrap execution attempted an outside transaction')
            if _source(self._seed)[1] != self._binding['source_sha256']:
                raise EpisodePending('source binding changed')
            if (digest(self._seed._context.template) != self._binding['source_recipe_sha256']
                    or digest(self._seed.provenance) != self._binding['provenance_sha256']):
                raise EpisodePending('source recipe/admission binding changed')
            self._seed._calls(payload([]))
            for key, execution in self._executions.items():
                if (execution.snapshot() != self._snapshots[key]
                        or execution.transaction_outcome() != self._attempt(key)['transaction_outcome']
                        or pixel_sha256(self._images[key]) != self._attempt(key)['output_sha256']
                        or digest(execution._context.template) != self._binding['source_recipe_sha256']):
                    raise EpisodePending('borrowed execution or saved output changed')
                execution._calls(payload([]))
                if _source(execution)[1] != self._binding['source_sha256']:
                    raise EpisodePending('candidate source changed')
        except Exception as error:
            self._status = 'infrastructure_hold'
            raise EpisodePending(str(error)) from error

    def _attempt(self, key):
        return next(row for row in self._attempts if row['attempt_id'] == key)

    def _trigger(self, trigger):
        first = self._attempts[0]
        if first['status'] == 'invalid':
            if trigger is not None: raise ValueError('invalid initial program already supplies the repair trigger')
            return {'reason': 'policy_invalid', 'attempt_id': first['attempt_id']}
        if not isinstance(trigger, dict): raise ValueError('bound assessment required before repair')
        flags = trigger.get('flags')
        if (trigger.get('episode_id') != self.episode_id
                or trigger.get('attempt_id') != first['attempt_id']
                or trigger.get('output_sha256') != first['output_sha256']
                or trigger.get('assessor_identity_sha256') != self._binding['assessor_identity_sha256']
                or not isinstance(flags, list) or not flags
                or any(v not in {'fail', 'partial', 'protection', 'damage'} for v in flags)
                or not _sha(trigger.get('evidence_sha256'))):
            raise ValueError('repair trigger is missing bound failure evidence')
        return copy.deepcopy(trigger)

    @staticmethod
    def _validate_scored_failure(receipt, binding, episode_id, ordinal):
        """Validate retained scalar/trace evidence; never create an image/score.

        Core §§13.3,14: a stopped policy attempt consumes its slot and keeps its
        whole attempted-prefix probability. Independent reference probabilities
        can differ from the actor; no equality or reward assertion lives here.
        """
        required = {'schema','episode_id','reservation_id','ordinal','native_ordinal','role',
            'source_sha256','policy_identity_sha256','actor_component_sha256','reference_component_sha256',
            'behavior_decoder_fingerprint','actor_result_seal','reference_result_seal',
            'terminal','invalid_reason','condition','trace','trace_sha256','actor_scores','reference_scores',
            'receipt_sha256'}
        if type(receipt) is dict and 'generated_origin' in receipt:required.add('generated_origin')
        if (type(receipt) is not dict or set(receipt) != required
                or receipt['schema'] != 'native-scored-policy-failure/1'
                or receipt['episode_id'] != episode_id or receipt['source_sha256'] != binding['source_sha256']
                or receipt['policy_identity_sha256'] != binding.get('policy_identity_sha256')
                or type(receipt['ordinal']) is not int or receipt['ordinal'] != ordinal
                or ordinal not in (1,2) or type(receipt['native_ordinal']) is not int
                or receipt['native_ordinal'] != ordinal-1 or receipt['role'] != 'editor'
                or receipt['terminal'] not in ('stopped','invalid')
                or any(not _sha(receipt[name]) for name in ('reservation_id','actor_component_sha256',
                    'reference_component_sha256','behavior_decoder_fingerprint','actor_result_seal',
                    'reference_result_seal','trace_sha256','receipt_sha256'))
                or receipt['actor_component_sha256'] == receipt['reference_component_sha256']
                or digest({k:v for k,v in receipt.items() if k != 'receipt_sha256'}) != receipt['receipt_sha256']):
            raise ValueError('exact source-bound scored policy failure receipt required')
        if 'generated_origin' in receipt:
            generated=receipt['generated_origin']
            if type(generated) is not dict or set(generated)!={'actor','reference'}:
                raise ValueError('exact generated actor/reference origin packet required')
            fields={'schema','manifest_sha256','group_id','source_id','pair_id','family_id',
                'source_record_sha256','source_qualification_receipt_sha256','source_sha256','request_sha256',
                'source_kind','candidate_index','candidate_id','native_ordinal','durable_ordinal','episode_id',
                'reservation_id','role','component_sha256','context_sha256','upstream_receipt_sha256'}
            for side,role,component in (('actor','editor','actor_component_sha256'),('reference','reference','reference_component_sha256')):
                value=generated[side]
                if (type(value) is not dict or set(value)!=fields or value['schema']!='generated-observation-origin/1'
                        or value['role']!=role or value['component_sha256']!=receipt[component]
                        or value['episode_id']!=episode_id or value['reservation_id']!=receipt['reservation_id']
                        or value['source_sha256']!=binding['source_sha256'] or value['request_sha256']!=binding['request_sha256']
                        or value['source_id']!=binding['source_id'] or value['native_ordinal']!=ordinal-1
                        or value['durable_ordinal']!=ordinal or type(value['candidate_index']) is not int
                        or not 0<=value['candidate_index']<4
                        or value['source_kind'] not in ('qualified_rl_request','mathematical_transport_only')
                        or any(type(value[k]) is not str or not value[k] for k in ('group_id','pair_id','family_id','candidate_id'))
                        or any(not _sha(value[k]) for k in ('manifest_sha256','source_record_sha256',
                            'source_qualification_receipt_sha256','context_sha256','upstream_receipt_sha256'))):
                    raise ValueError('actual generated source/request/candidate/reservation origin differs')
            if any(generated['actor'][k]!=generated['reference'][k] for k in fields-{'role','component_sha256','upstream_receipt_sha256'}):
                raise ValueError('independent replay must retain same generated origin and conditioning')
        trace = receipt['trace']
        if (type(trace) is not dict or trace.get('trace_sha256') != receipt['trace_sha256']
                or digest({k:v for k,v in trace.items() if k != 'trace_sha256'}) != trace['trace_sha256']
                or trace.get('status') != ('stopped' if receipt['terminal']=='stopped' else 'complete')
                or type(trace.get('steps')) is not list):
            raise ValueError('complete exact stopped/invalid trace receipt required')
        counts = {}
        for step in trace['steps']:
            if step.get('kind') == 'event' and step.get('scored') is True:
                stage = step.get('stage')
                if stage not in ('S','T1','T2','T3','T4','G','V'):
                    raise ValueError('actual scored event stage required')
                key = 'T' if stage.startswith('T') else stage
                counts[key] = counts.get(key,0)+1
        for side in ('actor_scores','reference_scores'):
            scores = receipt[side]
            if (type(scores) is not dict or set(scores) != {'whole_log_prob','sft_loss','stage_nll',
                    'stage_event_counts','scored_events','distribution_identity_sha256','trace_sha256','stopped'}
                    or type(scores['stage_nll']) is not dict or set(scores['stage_nll']) != set(counts)
                    or scores['stage_event_counts'] != counts or type(scores['scored_events']) is not int
                    or scores['scored_events'] != sum(counts.values())
                    or scores['trace_sha256'] != receipt['trace_sha256']
                    or scores['stopped'] is not (receipt['terminal']=='stopped')
                    or not _sha(scores['distribution_identity_sha256'])):
                raise ValueError('actual whole/staged scores for this attempted prefix required')
            for scalar in (scores['whole_log_prob'],scores['sft_loss'],*scores['stage_nll'].values()):
                if (type(scalar) is not dict or set(scalar) != {'value','float64_hex','dtype'}
                        or type(scalar['value']) is not float or not math.isfinite(scalar['value'])
                        or scalar['float64_hex'] != scalar['value'].hex()
                        or type(scalar['dtype']) is not str):
                    raise ValueError('finite exact scalar failure evidence required')

    def _record_scored_failure(self, receipt, *, repair_trigger, export):
        """Consume one proven policy failure without rendering a placeholder.

        The durable/native authority verifies the actual exact completed owner.
        This internal transition keeps original/current/selected images intact.
        """
        with self._lock:
            self._check()
            ordinal = len(self._attempts)+1
            self._validate_scored_failure(receipt,self._binding,self.episode_id,ordinal)
            if len(self._attempts) >= 2: raise EpisodeClosed('two policy attempts exhausted')
            if type(export) is not bool or ordinal==2 and export != self._attempts[0]['export']:
                raise ValueError('episode output mode must remain fixed')
            if ordinal==1 and repair_trigger is not None:
                raise ValueError('initial attempt cannot have a repair trigger')
            trigger = self._trigger(repair_trigger) if ordinal==2 else None
            row = {'ordinal':ordinal,'arguments_sha256':None,'trigger':trigger,
                'submitted_trigger_sha256':digest(repair_trigger),'status':'pending','export':export,
                'scored_failure_receipt_sha256':receipt['receipt_sha256']}
            row['attempt_id'] = digest({'episode_id':self.episode_id,**row})
            row.update(status='invalid',stage='sampled_trace',error_type='ScoredPolicyFailure',
                reason=receipt['terminal'],scored_failure=copy.deepcopy(receipt))
            self._attempts.append(row)
            self._status = 'invalid_initial' if ordinal==1 else 'repair_invalid'
            return copy.deepcopy(row)

    def submit(self, arguments, *, repair_trigger=None, export=False):
        """Execute one complete program, never merge it with the incumbent.

        export=False is canonical; export=True requests native output. Actual
        output shape/hash and full applied action/mask receipt are retained.
        """
        with self._lock:
            self._check()
            # Adopted design runtime: at most two policy attempts, invalids count.
            if len(self._attempts) >= 2: raise EpisodeClosed('two policy attempts exhausted')
            try: arguments_sha = digest(arguments)
            except (TypeError, ValueError): arguments_sha = None
            try: trigger_sha = digest(repair_trigger)
            except (TypeError, ValueError): trigger_sha = None
            row = {'ordinal': len(self._attempts)+1, 'arguments_sha256': arguments_sha,
                'trigger': None, 'submitted_trigger_sha256': trigger_sha, 'status': 'pending',
                'export': export if type(export) is bool else None}
            row['attempt_id'] = digest({'episode_id': self.episode_id, **row})
            self._attempts.append(row)  # Reserve before validation/execution; no hidden retries.
            stage = 'controller_binding'
            try:
                if type(export) is not bool: raise ValueError('export must be boolean')
                if row['ordinal'] == 2 and export != self._attempts[0]['export']:
                    raise ValueError('episode output mode must remain fixed')
                if row['ordinal'] == 1 and repair_trigger is not None:
                    raise ValueError('initial attempt cannot have a repair trigger')
                row['trigger'] = self._trigger(repair_trigger) if row['ordinal'] == 2 else None
                stage = 'fresh_context'
                execution = self._seed.fresh_from_original()
                stage = 'program_validation'
                try:
                    calls = execution._context.renderer.normalize(execution._calls(arguments))
                except ValueError as error:
                    # Distinguish an invalid candidate from a changed runtime/contract.
                    execution._calls(payload([]))
                    raise _InvalidProgram(str(error)) from error
                stage = 'render'
                output, receipt = execution.step(payload(calls), export=export)
                stage = 'applied_readback'
                snapshot = execution.snapshot(); runtime = receipt['runtime']
                specs = {c['params']['name']: c['params']['spec'] for c in calls if c['op'] == 'mask'}
                masks = runtime.get('masks', {})
                frame = execution._context.frame
                if (not isinstance(masks, dict) or set(masks) != set(specs)
                        or any(masks[name].get('definition') != spec
                            or masks[name].get('spec_sha256') != digest(spec)
                            or masks[name].get('source_sha256') != frame.source_sha256
                            or masks[name].get('native_shape') != list(frame.source_rgb.shape[:2])
                            or masks[name].get('canonical_shape') != list(frame.canonical_rgb.shape[:2])
                            or not _sha(masks[name].get('native_mask_sha256'))
                            or not _sha(masks[name].get('canonical_mask_sha256'))
                            for name, spec in specs.items())):
                    raise EpisodePending('applied source-bound mask readback differs')
                if (snapshot['calls'] != calls or runtime.get('model_calls') != calls
                        or runtime.get('program_sha256') != digest(calls)
                        or runtime.get('output_sha256') != pixel_sha256(output)
                        or output.shape != (frame.source_rgb.shape if export else frame.canonical_rgb.shape)
                        or (runtime.get('export') is not None) != export
                        or receipt['tool_contract_sha256'] != self._binding['tool_contract_sha256']
                        or _source(execution)[1] != self._binding['source_sha256']
                        or not np.isfinite(output).all()):
                    raise EpisodePending('applied program/output/source readback differs')
                image = np.array(output, copy=True); image.setflags(write=False)
                row.update(status='valid', calls=copy.deepcopy(calls), program_sha256=digest(calls),
                    output_sha256=pixel_sha256(image), output_shape=list(image.shape), receipt=copy.deepcopy(receipt),
                    transaction_outcome=execution.transaction_outcome())
                key = row['attempt_id']; self._executions[key] = execution
                self._images[key] = image; self._snapshots[key] = snapshot; self._current = key
                if row['ordinal'] == 1: self._selected = key
                self._status = 'awaiting_comparison' if row['ordinal'] == 2 else 'initial_complete'
            except Exception as error:
                invalid = isinstance(error, (_InvalidProgram, ArtifactRejected))
                row.update(status='invalid' if invalid else 'infrastructure_pending',
                    stage=stage, error_type=type(error).__name__, reason=str(error)[:500])
                if isinstance(error, ArtifactRejected): row['artifact_guard'] = copy.deepcopy(error.report)
                self._status = ('invalid_initial' if row['ordinal'] == 1 else 'repair_invalid') if invalid else 'infrastructure_hold'
                if not invalid: raise EpisodePending(str(error)) from error
            return copy.deepcopy(row)

    def select_repair(self, evidence):
        """Promote only bound independent evidence with every requirement passed.

        Qualification of the comparison identity/measurements is external. A
        self-assessor receipt or scalar target-distance result cannot satisfy
        this interface. Missing/unknown/failed checks retain the incumbent.
        """
        with self._lock:
            self._check()
            if len(self._attempts) != 2 or self._attempts[1]['status'] != 'valid':
                raise ValueError('a valid second attempt is required')
            repair = self._attempts[1]
            incumbent_sha = (self._binding['source_sha256'] if self._selected == 'original'
                             else self._attempt(self._selected)['output_sha256'])
            if (not isinstance(evidence, dict) or evidence.get('episode_id') != self.episode_id
                    or evidence.get('comparison_identity_sha256') != self._binding['comparison_identity_sha256']
                    or evidence.get('incumbent_output_sha256') != incumbent_sha
                    or evidence.get('candidate_attempt_id') != repair['attempt_id']
                    or evidence.get('candidate_output_sha256') != repair['output_sha256']
                    or not _sha(evidence.get('evidence_sha256'))):
                raise ValueError('comparison evidence is missing or bound to another candidate/incumbent')
            checks = evidence.get('requirements', {})
            passed = (isinstance(checks, dict) and set(checks) == set(self._binding['requirement_ids'])
                      and all(v is True for v in checks.values()) and evidence.get('improvement') == 'better')
            if passed: self._selected = repair['attempt_id']
            self._decision = {'status': 'repair_selected' if passed else 'incumbent_retained_unresolved',
                'evidence': copy.deepcopy(evidence)}
            self._status = 'closed'
            return self.snapshot()

    def retain_incumbent(self, reason):
        with self._lock:
            self._check()
            if not isinstance(reason, str) or not reason: raise ValueError('explicit unresolved/unsupported reason required')
            self._decision = {'status': 'incumbent_retained_unresolved', 'reason': reason}
            self._status = 'closed'
            return self.snapshot()

    def execution(self, attempt_id):
        """Borrow exact execution for read-only assess_current(); mutation holds episode."""
        with self._lock:
            self._check()
            return self._executions[attempt_id]

    def image(self, which='selected'):
        with self._lock:
            if which not in ('original', 'current', 'selected'): raise ValueError('unknown image state')
            key = 'original' if which == 'original' else getattr(self, '_'+which)
            return (self._original if key == 'original' else self._images[key]).copy()

    def snapshot(self):
        with self._lock:
            return copy.deepcopy({'version': VERSION, 'episode_id': self.episode_id, 'binding': self._binding,
                'attempts_used': len(self._attempts), 'attempts': self._attempts, 'status': self._status,
                'current': self._current, 'selected': self._selected, 'decision': self._decision,
                'authority': 'caller identities require separate qualification; no training admission or semantic certification'})
