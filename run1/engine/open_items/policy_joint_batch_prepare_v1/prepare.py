"""Adopted design §Architecture/runtime and §Specificity/remix: batch mechanics.

This closes metadata-to-ragged-S/T/G preparation, not joint-controller scheduling.
Work describes one ALREADY READY stage per independent whole-program attempt.
No current-stage teacher target, probability, RNG, raster or optimizer is owned.
"""
import copy
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
import time
import sys
import threading

import torch
from torch import nn
from torch.nn import functional as F

from action_units_v2 import canonical, digest
from action_units_v2.contract import require_sha
from policy_decoder_v1 import DecoderConfig, HeadSpec, OperationSpec, QueryKey, PrefixDecision, MemoryBank, SharedDecoder, RasterObservation
from policy_decoder_v1.core import Block
from policy_masks_v3 import MAX_MASKS, MAX_POINTS, MAX_DEPTH
from policy_original_batch_plan_v1 import planner
from policy_probability_v1.trace import STAGES
from policy_generated_group_v1 import transport as _generated
_GENERATED_BINDING = _generated.source_binding
_GENERATED_API = _GENERATED_BINDING()
from policy_joint_continuation_v1 import terminal as _terminal
from policy_joint_continuation_v1.terminal import (TerminalSlot, TerminalReturn,
    validate_terminal_slot, make_terminal_return)
_TERMINAL_FUNCTION = _terminal.function_binding
_TERMINAL_BINDING = _TERMINAL_FUNCTION()
_COLLECTION_READER = _terminal._collection_binding
_RASTER_LITERAL_BOUND = _terminal._literal_bound
_RASTER_CLASS = RasterObservation
_RASTER_FUNCTIONS = (RasterObservation.__new__, RasterObservation.__init__, RasterObservation.verify,
    RasterObservation.body.fget, RasterObservation.sha256.fget)
_STAGE_LOCK_FACTORY = threading.Lock
_STAGE_LOCK_TYPE = type(_STAGE_LOCK_FACTORY())

VERSION = 'independent-joint-stage-batch-preparation/1'
SUPPORTED_STAGES = tuple(s for s in STAGES if s != 'V')
_CONSTRUCT = object()


class BatchPrepareHeld(ValueError):
    pass


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''): value.update(chunk)
    return value.hexdigest()


def _code():
    root = Path(__file__).parent.parent
    packages = ('action_units_v2', 'policy_decoder_v1', 'policy_probability_v1',
        'policy_original_batch_plan_v1', 'policy_branching_v1', 'policy_curve_events_v1',
        'policy_joint_batch_prepare_v1', 'policy_joint_continuation_v1', 'policy_generated_group_v1')
    paths = [root/'policy_masks_v3.py']
    for package in packages:
        paths.extend(p for p in (root/package).glob('*.py') if not p.name.startswith('test_'))
    return {str(p.relative_to(root)): _sha(p) for p in sorted(paths)}


def _plain(value):
    if type(value) in (str, int, bool, type(None)): return
    if type(value) is float and math.isfinite(value): return
    if type(value) in (tuple, list):
        for part in value: _plain(part)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for part in value.values(): _plain(part)
        return
    raise BatchPrepareHeld('finite plain literal metadata required; no tensors/callbacks')


def _bound(owner, name, function):
    method = getattr(owner, name, None)
    return getattr(method, '__self__', None) is owner and getattr(method, '__func__', None) is function


_MEMORY_FUNCTIONS = {name: getattr(MemoryBank, name) for name in ('verify', '_snapshot')}
_DECODER_FUNCTIONS = {name: getattr(SharedDecoder, name) for name in
    ('forward', 'check_query', '_query', '_queries', '_prior', 'fingerprint', '_identity_api', 'integrity_checkpoint')}
_PLAN_FUNCTIONS = (planner.BatchPlan.verify, planner.ManifestIndex.verify)
_MODULE_TYPES = (SharedDecoder, Block, nn.Linear, nn.Embedding, nn.ModuleList,
    nn.Sequential, nn.LayerNorm, nn.MultiheadAttention, nn.GELU, nn.Identity,
    nn.modules.linear.NonDynamicallyQuantizableLinear)
_MODULE_FORWARDS = {kind: kind.forward for kind in _MODULE_TYPES}


@dataclass(frozen=True)
class PreparationLimits:
    max_manifest_bytes: int
    max_scan_bytes: int
    max_row_bytes: int
    max_batch_records: int
    max_batch_json_bytes: int
    max_program_calls: int
    max_groups: int
    max_queries_per_record: int
    max_total_queries: int
    max_prefix_events: int
    max_prefix_json_bytes: int
    max_input_tensor_bytes: int
    max_packed_tensor_bytes: int
    max_output_tensor_bytes: int
    max_decoder_tensor_bytes: int
    deadline_unix: int

    def checked(self):
        if any(type(value) is not int or value <= 0 for value in asdict(self).values()):
            raise BatchPrepareHeld('all literal positive allocation/scan/time bounds are explicit')
        if time.time() >= self.deadline_unix: raise BatchPrepareHeld('preparation deadline expired')
        return self


def _plan_verify(plan, limits):
    limits.checked()
    if (type(plan) is not planner.BatchPlan or type(plan.index) is not planner.ManifestIndex
            or not _bound(plan, 'verify', _PLAN_FUNCTIONS[0])
            or not _bound(plan.index, 'verify', _PLAN_FUNCTIONS[1])
            or Path(plan.index.path).stat().st_size > limits.max_manifest_bytes):
        raise BatchPrepareHeld('exact bounded unchanged first-pass plan/index required')
    planner.BatchPlan.verify(plan)


def _generated_api():
    if _generated.source_binding is not _GENERATED_BINDING:
        raise BatchPrepareHeld('original generated transport getter changed before callback')
    if _GENERATED_BINDING()!=_GENERATED_API:
        raise BatchPrepareHeld('original generated source classes/functions changed')
    return _GENERATED_API


def _generated_owner(batch,row,owner):
    api=_generated_api();body=api[3](owner)
    if batch._generated_source is None:
        if body is not None:raise BatchPrepareHeld('generated origin cannot enter original-action transport')
        return None
    origin=batch._generated_source[row]
    if owner._generated_origin is not origin:
        raise BatchPrepareHeld('generated candidate/ordinal/role moved to another physical position')
    api[1].verify(origin,owner)
    if body!=api[1].receipt(origin):raise BatchPrepareHeld('actual generated owner origin differs from batch')
    return body


@dataclass(frozen=True)
class _GeneratedRecord:
    pair_id:str
    family_id:str
    source_record_sha256:str
    group_id:str
    candidate_id:str
    candidate_index:int
    row_sha256:str
    program_sha256:object=None
    training_admitted:bool=False


class PhysicalBatch:
    """Whole original rows in planner order, with source admission left unchanged."""
    def __init__(self, plan, ordinal, rows, records, limits, code, scan, *, _construct=None, cache_source=None, expectations=(), generated_source=None):
        if _construct is not _CONSTRUCT: raise BatchPrepareHeld('load complete source rows through the closed loader')
        self._plan = plan; self._ordinal = ordinal; self._rows = copy.deepcopy(rows)
        self._cache_source = cache_source; self._expectations = copy.deepcopy(expectations)
        self._generated_source = generated_source
        self._records = records; self._limits = limits; self._code = code; self._scan = copy.deepcopy(scan)
        self._sha = digest(self._body())

    def _body(self):
        if self._generated_source is not None:
            return {'version':VERSION,'source_kind':'generated_group_request','ordinal':self._ordinal,
                'rows':self._rows,'records':[asdict(r) for r in self._records],
                'limits':asdict(self._limits),'scan':self._scan,
                'generated_origins':[_generated_api()[1].receipt(o) for o in self._generated_source]}
        body = {'version': VERSION, 'plan_sha256': self._plan.plan_sha256 if self._cache_source is None else self._scan['plan_sha256'],
            'ordinal': self._ordinal, 'rows': self._rows,
            'records': [asdict(record) for record in self._records], 'limits': asdict(self._limits), 'scan': self._scan}
        if self._cache_source is not None:
            body['cache_source_sha256'] = self._cache_source._sha
            body['expected_observations'] = [asdict(value) for value in self._expectations]
        return body

    def verify(self):
        if self._generated_source is not None:
            self._limits.checked();_generated_api()
            if type(self._generated_source) is not tuple or len(self._generated_source)!=len(self._records):
                raise BatchPrepareHeld('exact generated observation tuple required')
            for origin in self._generated_source:_GENERATED_API[1].verify(origin)
        elif self._cache_source is None: _plan_verify(self._plan, self._limits)
        else:
            self._limits.checked()
            _verify_cache_source(self._cache_source)
        if self._code != _code() or digest(self._body()) != self._sha:
            raise BatchPrepareHeld('physical batch source/original/order/limit binding changed')

    @property
    def rows(self):
        PhysicalBatch.verify(self); return copy.deepcopy(self._rows)

    @property
    def pair_ids(self):
        PhysicalBatch.verify(self); return tuple(record.pair_id for record in self._records)

    def receipt(self):
        PhysicalBatch.verify(self)
        if self._generated_source is not None:
            return {'version':VERSION,'batch_sha256':self._sha,'source_kind':'generated_group_request',
                'batch_ordinal':self._ordinal,'pair_ids':[r.pair_id for r in self._records],
                'family_ids':[r.family_id for r in self._records],
                'generated_origins':[_GENERATED_API[1].receipt(o) for o in self._generated_source],
                'root_population':4,'training_admitted':False,'training_started':False,
                'original_human_program_present':False,'padding_records':0,'dropped_records':0}
        receipt = {'version': VERSION, 'batch_sha256': self._sha, 'plan_sha256': self._plan.plan_sha256 if self._cache_source is None else self._scan['plan_sha256'],
            'batch_ordinal': self._ordinal, 'pair_ids': [r.pair_id for r in self._records],
            'family_ids': [r.family_id for r in self._records],
            'source_admission_flags': [r.training_admitted for r in self._records],
            'loader_scan': copy.deepcopy(self._scan),
            'whole_originals_preserved': True, 'training_admitted': False,
            'training_started': False, 'padding_records': 0, 'dropped_records': 0}
        if self._cache_source is not None:
            receipt.update(source_kind='approved_row_cache', cache_lease_finalized=False,
                cache_sha256=self._scan['cache_sha256'], source_manifest_sha256=self._scan['source_manifest_sha256'],
                source_batch_sha256=self._scan['source_batch_sha256'],
                upstream_observation_receipt_sha256=[value.upstream_receipt_sha256 for value in self._expectations])
        return receipt


def load_physical_batch(plan, ordinal, *, limits):
    """Rehydrate selected complete rows; bound scanning and publish no partial batch."""
    if type(limits) is not PreparationLimits: raise BatchPrepareHeld('exact explicit preparation limits required')
    _plan_verify(plan, limits); code = _code()
    if type(ordinal) is not int or ordinal < 0: raise BatchPrepareHeld('literal physical batch ordinal required')
    begin = ordinal*plan.physical_batch; indices = plan.order[begin:begin+plan.physical_batch]
    if not indices or len(indices) > limits.max_batch_records: raise BatchPrepareHeld('complete actual physical batch outside bound')
    records = tuple(plan.index.records[index] for index in indices)
    if any(type(record) is not planner.Record for record in records): raise BatchPrepareHeld('exact original record references required')
    wanted = {record.line: (position, record) for position, record in enumerate(records)}
    rows = [None]*len(records); scanned = size = calls = 0
    opener = gzip.open if Path(plan.index.path).suffix == '.gz' else open
    with opener(plan.index.path, 'rb') as stream:
        for line in range(1, max(wanted)+1):
            raw = stream.readline(limits.max_row_bytes+1); scanned += len(raw)
            if not raw or len(raw) > limits.max_row_bytes or scanned > limits.max_scan_bytes:
                raise BatchPrepareHeld('complete selected rows exceed registered scan/row bound')
            if line not in wanted: continue
            position, record = wanted[line]; row = json.loads(raw); _plain(row)
            if (digest(row) != record.row_sha256 or row.get('pair_id') != record.pair_id
                    or row.get('family_id') != record.family_id
                    or row.get('source_record_sha256') != record.source_record_sha256
                    or type(row.get('training_admitted')) is not bool
                    or row['training_admitted'] is not record.training_admitted
                    or row['original_program']['program_sha256'] != record.program_sha256
                    or digest(row['original_program']['calls']) != record.program_sha256):
                raise BatchPrepareHeld('exact whole source/original/admission binding differs')
            size += len(canonical(row)); calls += len(row['original_program']['calls'])
            if size > limits.max_batch_json_bytes or calls > limits.max_program_calls:
                raise BatchPrepareHeld('complete original batch exceeds JSON/call bound')
            rows[position] = row
    _plan_verify(plan, limits)
    if any(row is None for row in rows) or code != _code(): raise BatchPrepareHeld('incomplete or source-changed batch')
    scan = {'expanded_bytes_scanned': scanned, 'rows_scanned': max(wanted),
        'selected_rows': len(records), 'selected_json_bytes': size, 'selected_program_calls': calls,
        'compressed_manifest_bytes': Path(plan.index.path).stat().st_size,
        'method': 'fresh bounded stream from row1 to max selected line; full source hash checks also apply'}
    return PhysicalBatch(plan, ordinal, tuple(rows), records, limits, code, scan, _construct=_CONSTRUCT)


@dataclass(frozen=True)
class ExpectedObservation:
    """Separately supplied observation expectation, copied before any StageWork.

    This matches caller-held processor/source receipts; authentication of that
    upstream receipt remains an independent gate, never inferred from actions.
    """
    pair_id: str
    row_sha256: str
    original_program_sha256: str
    source_record_sha256: str
    memory_source_sha256: str
    context_sha256: str
    component_sha256: str
    role: str
    upstream_receipt_sha256: str


def _verify_cache_source(source):
    from policy_original_row_cache_v1.cache import CacheBatchSource, _SOURCE_METHODS
    if (type(source) is not CacheBatchSource or any(not _bound(source, name, fn) for name, fn in _SOURCE_METHODS)):
        raise BatchPrepareHeld('exact approved cache source/receiver functions required')
    CacheBatchSource.verify(source)


def load_cached_physical_batch(source, expected_observations, *, limits):
    """Owning token stays here; cache owns exact row/order and complete-pass lease."""
    from policy_original_row_cache_v1.cache import CacheBatchSource
    if type(limits) is not PreparationLimits: raise BatchPrepareHeld('exact explicit preparation limits required')
    limits.checked(); _verify_cache_source(source); code = _code()
    if (type(expected_observations) is not tuple or any(type(value) is not ExpectedObservation for value in expected_observations)
            or len(expected_observations) != len(source._records) or len(expected_observations) > limits.max_batch_records):
        raise BatchPrepareHeld('one independently supplied closed expected observation per whole original')
    # Validate ALL lanes and bounds before claiming/publishing any usable packet.
    size = calls = 0
    for raw, record, expected in zip(source._raws, source._records, expected_observations):
        if (expected.pair_id != record.pair_id or expected.row_sha256 != record.row_sha256
                or expected.original_program_sha256 != record.program_sha256
                or expected.source_record_sha256 != record.source_record_sha256 or expected.role not in ('editor', 'reference')):
            raise BatchPrepareHeld('independent observation expectation differs from exact original/source/order')
        for name in ('row_sha256','original_program_sha256','source_record_sha256','memory_source_sha256',
                'context_sha256','component_sha256','upstream_receipt_sha256'):
            require_sha(getattr(expected, name), name)
        if len(raw) > limits.max_row_bytes: raise BatchPrepareHeld('complete exact row exceeds its byte bound')
        row=json.loads(raw); _plain(row); size+=len(canonical(row)); calls+=len(row['original_program']['calls'])
    receipt=source._receipt
    if (size > limits.max_batch_json_bytes or calls > limits.max_program_calls
            or receipt['bytes_read'] > limits.max_scan_bytes or receipt['compressed_manifest_bytes'] > limits.max_manifest_bytes):
        raise BatchPrepareHeld('complete cached batch/row/source allocation bound exceeded')
    rows, records, receipt = CacheBatchSource.claim(source)
    scan = {'expanded_bytes_scanned': 0, 'rows_scanned': 0, 'selected_rows': len(records),
        'selected_json_bytes': size, 'selected_program_calls': calls,
        'compressed_manifest_bytes': receipt['compressed_manifest_bytes'],
        'method': 'sealed exact cache rows; no repeated gzip or full-corpus planner verification',
        'source_kind': 'approved_row_cache', 'cache_sha256': receipt['cache_sha256'],
        'source_manifest_sha256': receipt['source_manifest_sha256'], 'plan_sha256': receipt['plan_sha256'],
        'source_batch_sha256': receipt['source_batch_sha256'], 'source_capability_sha256': source._sha,
        'requested_cache_row_bytes': receipt['bytes_read'], 'cache_raw_row_sha256': receipt['raw_sha256'], 'lease_finalized': False,
        'finalization_gate': 'join exact cache/plan identity with separately verified complete CacheLease.finish receipt'}
    _verify_cache_source(source)
    if code != _code(): raise BatchPrepareHeld('source changed during complete cached batch preparation')
    return PhysicalBatch(None,receipt['ordinal'],rows,records,limits,code,scan,
        _construct=_CONSTRUCT,cache_source=source,expectations=expected_observations)


def load_generated_physical_batch(observations,*,limits):
    """Closed direct request transport; no SFT source/planner/cache is invoked."""
    api=_generated_api()
    if type(limits) is not PreparationLimits or type(observations) is not tuple or not observations:
        raise BatchPrepareHeld('exact explicit generated batch/limits required')
    limits.checked()
    if len(observations)>limits.max_batch_records or any(type(o) is not api[1] for o in observations):
        raise BatchPrepareHeld('bounded complete generated observation population required')
    for origin in observations:api[1].verify(origin)
    group=observations[0]._group;first=api[1].receipt(observations[0]);rows=tuple(api[1].receipt(o) for o in observations)
    expected=list(range(4)) if first['native_ordinal']==0 else group.receipt()['repair_subset']
    if (expected is None or [r['candidate_index'] for r in rows]!=expected
            or any(o._group is not group for o in observations)
            or any(r['role']!=first['role'] or r['native_ordinal']!=first['native_ordinal'] for r in rows)):
        raise BatchPrepareHeld('all four ordered roots or exact declared ordered repair subset required')
    size=len(canonical(rows))
    if size>limits.max_batch_json_bytes or any(len(canonical(r))>limits.max_row_bytes for r in rows):
        raise BatchPrepareHeld('generated complete observation batch/row bytes exceeded')
    records=tuple(_GeneratedRecord(r['pair_id'],r['family_id'],r['source_record_sha256'],r['group_id'],
        r['candidate_id'],r['candidate_index'],digest(r)) for r in rows)
    scan={'method':'direct authenticated generated group request observations; no original program',
        'manifest_sha256':first['manifest_sha256'],'selected_json_bytes':size,'selected_rows':len(rows),
        'root_population':4,'native_ordinal':first['native_ordinal'],'source_kind':'generated_group_request'}
    return PhysicalBatch(None,first['native_ordinal'],rows,records,limits,_code(),scan,
        _construct=_CONSTRUCT,generated_source=observations)


@dataclass(frozen=True)
class StageWork:
    pair_id: str
    original_program_sha256: str
    stage: str
    queries: tuple
    prefixes: tuple
    memory: object
    expected_source_sha256: str
    expected_context_sha256: str
    status: str = 'ready'
    reason: object = None
    generated_origin: object = None


def _query(config, query, stage):
    heads = {head.name: head for head in config.heads}; operations = {op.name: op for op in config.operations}
    if type(query) is not QueryKey or query.head not in heads or query.operation not in operations:
        raise BatchPrepareHeld('exact registered query required')
    head = heads[query.head]; op = operations[query.operation]
    if (stage not in head.stages or type(query.target_slot) is not int or not -1 <= query.target_slot < MAX_MASKS
            or query.target_slot == -1 and not op.global_allowed or query.target_slot >= 0 and not op.local_allowed
            or type(query.tree_path) is not tuple or len(query.tree_path) > MAX_DEPTH
            or any(type(i) is not int or not 0 <= i < MAX_MASKS for i in query.tree_path)
            or type(query.record_index) is not int or not 0 <= query.record_index < MAX_POINTS
            or type(query.component_index) is not int or not 0 <= query.component_index < 4
            or stage.startswith('T') and len(query.tree_path) != int(stage[1:])
            or stage == 'S' and query.tree_path):
        raise BatchPrepareHeld('literal query outside stage/operation/target/tree domain')
    return head


def _collection_refs():
    # Reader itself is pinned by the ordinary pipeline guardian; its closure
    # retains original core authority before any exported class is considered.
    if _terminal._collection_binding is not _COLLECTION_READER:
        raise BatchPrepareHeld('closed owning collection reader changed')
    return _COLLECTION_READER()


def _collection_verify(collection, batch, config, limits, binding):
    current = _collection_refs()
    if current != binding or type(collection) is not binding[1]:
        raise BatchPrepareHeld('exact unchanged source-owned observed collection required')
    verify = binding[4][0]
    if not _bound(collection,'verify',verify) or not _bound(collection,'claim',binding[4][1]) or not _bound(collection,'close',binding[4][2]):
        raise BatchPrepareHeld('closed collection receiver/function binding changed')
    verify(collection,batch,config,limits)


def _raster_seal(value, source_sha256, structural_sha256, max_payload_bytes):
    if (type(value) is not _RASTER_CLASS or RasterObservation is not _RASTER_CLASS
            or _DECODER_FUNCTIONS['forward'].__globals__.get('RasterObservation') is not _RASTER_CLASS
            or (_RASTER_CLASS.__new__, _RASTER_CLASS.__init__, _RASTER_CLASS.verify,
                _RASTER_CLASS.body.fget, _RASTER_CLASS.sha256.fget) != _RASTER_FUNCTIONS
            or not _bound(value,'verify',_RASTER_FUNCTIONS[2])
            or any(name in value.__dict__ for name in ('verify','body','sha256'))):
        raise BatchPrepareHeld('exact original actual raster observation receiver required')
    # Conservative literal serialization bound before native verify copies its
    # packet. This does not cover preceding raster/image/autograd allocation.
    if type(max_payload_bytes) is not int or max_payload_bytes <= 0:
        raise BatchPrepareHeld('positive remaining actual raster literal bound required')
    payload_bytes = _RASTER_LITERAL_BOUND(value._body,max_payload_bytes)
    body = _RASTER_FUNCTIONS[2](value,source_sha256=source_sha256,
        structural_program_sha256=structural_sha256)
    return {'identity':id(value),'sha256':_RASTER_FUNCTIONS[4](value),
        'source_sha256':source_sha256,'structural_program_sha256':structural_sha256,
        'slots':tuple(row['slot'] for row in body['masks']),'payload_bytes':payload_bytes}


def _collection_views(collection, batch, config, limits, binding):
    _collection_verify(collection,batch,config,limits,binding)
    raster_limits = binding[12](collection)
    if type(raster_limits) is not binding[13] or not _bound(raster_limits,'checked',binding[14]):
        raise BatchPrepareHeld('exact unchanged native collection raster ceilings required')
    binding[14](raster_limits)
    original = binding[5](collection)
    if type(original) is not tuple or len(original) != len(batch._records):
        raise BatchPrepareHeld('one complete collection work per actual original position required')
    works = []; rasters = {}; seals = {}; payload_bytes = 0
    for index,work in enumerate(original):
        if type(work) is binding[6]:
            if not _bound(work,'verify',binding[9]): raise BatchPrepareHeld('original V work receiver required')
            binding[9](work)
            values = {name:getter(work) for name,getter in zip(binding[10],binding[11])}
            if values['stage'] != 'V' or values['status'] != 'ready' or values['reason'] is not None:
                raise BatchPrepareHeld('closed V view must be actual ready V work')
            # Source-owned ordinary views reuse the existing S/T/G validation
            # body; only the closed collection can enable this V branch.
            view = _STAGE_WORK_NEW(_STAGE_WORK_CLASS)
            _STAGE_WORK_INIT(view,**{name:values[name] for name in _STAGE_WORK_FIELDS})
            value, structural = values['raster_value'], values['structural_program_sha256']
            if view.queries:
                seal = _raster_seal(value,view.expected_source_sha256,structural,
                    min(raster_limits.max_raster_payload_bytes, raster_limits.max_collection_payload_bytes-payload_bytes))
                if any(query.target_slot >= 0 and query.target_slot not in seal['slots'] for query in view.queries):
                    raise BatchPrepareHeld('V query target absent from its actual sampled raster')
                payload_bytes += seal['payload_bytes']
                seals[index]=seal; rasters[index]=(value,structural)
            elif value is not None or structural is not None:
                raise BatchPrepareHeld('empty V row must have no fabricated raster or structural receipt')
            works.append(view)
        elif type(work) is TerminalSlot or type(work) is StageWork and work.stage in SUPPORTED_STAGES:
            works.append(work)
        else: raise BatchPrepareHeld('no injected or partial collection work envelopes')
    _collection_verify(collection,batch,config,limits,binding)
    return original,tuple(works),rasters,seals,payload_bytes,raster_limits


def _work_meta(work):
    _pipeline_verify()
    if type(work) is TerminalSlot: return TerminalSlot.metadata(work)
    body = {'pair_id': work.pair_id, 'original_program_sha256': work.original_program_sha256,
        'stage': work.stage, 'queries': [asdict(q) for q in work.queries],
        'prefixes': [asdict(p) for p in work.prefixes], 'status': work.status, 'reason': work.reason,
        'expected_source_sha256': work.expected_source_sha256, 'expected_context_sha256': work.expected_context_sha256}
    if work.generated_origin is not None:body['generated_origin']=copy.deepcopy(work.generated_origin)
    return body


def _tensor_bytes(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _bank_info(bank, config, max_bytes):
    if type(bank) is not MemoryBank or any(not _bound(bank, name, function) for name, function in _MEMORY_FUNCTIONS.items()):
        raise BatchPrepareHeld('exact own-memory receiver/functions required')
    tensors = (*bank.hidden_states, bank.attention_mask)
    if (any(type(t) is not torch.Tensor for t in tensors) or len(bank.source_sha256) != 1
            or max(config.memory_layers) >= len(bank.hidden_states)):
        raise BatchPrepareHeld('one complete ordinary backbone record per ready work item required')
    size = sum(t.numel()*t.element_size() for t in tensors)
    if size > max_bytes: raise BatchPrepareHeld('complete input tensor byte ceiling exceeded before finite scans/copies')
    MemoryBank.verify(bank)
    first = bank.hidden_states[0]
    if first.ndim != 3 or first.shape[0] != 1 or first.shape[1] <= 0 or first.shape[2] != config.memory_width:
        raise BatchPrepareHeld('complete nonempty one-row backbone shape required')
    if (not first.is_floating_point() or any(tuple(t.shape) != tuple(first.shape) or t.dtype != first.dtype
            or t.device != first.device or not bool(torch.isfinite(t).all()) for t in bank.hidden_states)
            or bank.attention_mask.dtype != torch.bool or bank.attention_mask.device != first.device
            or tuple(bank.attention_mask.shape) != (1, first.shape[1]) or not bool(bank.attention_mask.any())
            or bank.role == 'reference' and any(t.requires_grad for t in bank.hidden_states)):
        raise BatchPrepareHeld('finite consistent own-role tensors and actual nonempty attention mask required')
    return {'role': bank.role, 'component': bank.component_sha256, 'depth': len(bank.hidden_states),
        'tokens': first.shape[1], 'width': first.shape[2], 'device': str(first.device), 'dtype': str(first.dtype),
        'element_bytes': first.element_size(), 'bytes': size,
        'context': bank.context_sha256, 'source': bank.source_sha256[0]}


def _bank_seal(bank):
    MemoryBank.verify(bank)
    return {'identity': bank._identity, 'versions': bank._snapshot(),
        'bytes': tuple(_tensor_bytes(t) for t in (*bank.hidden_states, bank.attention_mask))}


def _decoder_guard(decoder, config):
    cached_config = (type(decoder) is SharedDecoder
        and _DECODER_FUNCTIONS['_identity_api'](decoder)[5](decoder, config))
    if (type(decoder) is not SharedDecoder or decoder.training or not cached_config and digest(decoder.config.to_dict()) != digest(config.to_dict())
            or any(not _bound(decoder, name, function) for name, function in _DECODER_FUNCTIONS.items())
            or decoder.role == 'reference' and any(p.requires_grad for p in decoder.parameters())):
        raise BatchPrepareHeld('exact eval shared decoder/config/method binding required')
    for module in decoder.modules():
        if (type(module) not in _MODULE_FORWARDS or not _bound(module, 'forward', _MODULE_FORWARDS[type(module)])
                or any(getattr(module, name) for name in ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks'))):
            raise BatchPrepareHeld('closed exact module methods without callbacks required')


def _validate_outputs(config, queries, rows, anchor):
    if type(rows) is not tuple or len(rows) != len(queries): raise BatchPrepareHeld('complete actual decoder group rows required')
    heads = {head.name: head for head in config.heads}
    for keys, raws in zip(queries, rows):
        if type(raws) is not tuple or len(raws) != len(keys): raise BatchPrepareHeld('complete actual ragged query row required')
        for query, raw in zip(keys, raws):
            if (type(raw) is not torch.Tensor or tuple(raw.shape) != (heads[query.head].output_width,)
                    or raw.dtype != anchor.dtype or raw.device != anchor.device or not raw.is_floating_point()
                    or torch.is_inference(raw) or not bool(torch.isfinite(raw).all())):
                raise BatchPrepareHeld('finite exact-width/device/dtype ordinary raw outputs required before publication')


class PreparedStageBatch:
    def __init__(self, batch, works, config, limits, *, _collection=None, _collection_binding=None, _construct=None, _generated_closed=False):
        _pipeline_verify()
        self._status = 'initializing'; self._batch = batch; self._limits = limits
        self._execution_lock = _STAGE_LOCK_FACTORY(); self._execution_lock_id = id(self._execution_lock)
        if type(batch) is not PhysicalBatch or type(config) is not DecoderConfig or type(limits) is not PreparationLimits:
            raise BatchPrepareHeld('exact physical batch/config/limits required')
        PhysicalBatch.verify(batch); limits.checked()
        if (limits != batch._limits or type(config.heads) is not tuple or type(config.operations) is not tuple
                or any(type(head) is not HeadSpec for head in config.heads)
                or any(type(op) is not OperationSpec for op in config.operations)):
            raise BatchPrepareHeld('one unchanged budget and exact closed configuration domains required')
        config_body = config.to_dict(); _plain(config_body)
        if (len(canonical(config_body)) > limits.max_batch_json_bytes
                or sum(head.output_width+head.feature_width for head in config.heads)*8 > limits.max_output_tensor_bytes):
            raise BatchPrepareHeld('complete config/head temporary allocation bound exceeded before checking')
        config.checked()
        self._collection = _collection; self._collection_binding = _collection_binding
        self._collection_config = config; self._collection_works = None
        self._rasters = {}; self._raster_seals = {}; self._raster_limits = None; raster_payload_bytes = 0
        if _collection is not None:
            if _construct is not _CONSTRUCT:
                raise BatchPrepareHeld('V preparation only through owning closed collection entry')
            original,views,rasters,seals,raster_payload_bytes,raster_limits = _collection_views(
                _collection,batch,config,limits,_collection_binding)
            if works is not original: raise BatchPrepareHeld('collection work tuple was replaced')
            self._collection_works=original; works=views
            self._rasters=rasters; self._raster_seals=seals; self._raster_limits=raster_limits
        elif batch._generated_source is not None:
            caller=sys._getframe(1)
            if (_construct is not _CONSTRUCT or _generated_closed is not True
                    or caller.f_globals is not globals() or caller.f_code is not _prepare_closed_generated_batch.__code__):
                raise BatchPrepareHeld('generated work only through actual source-owned continuation collection')
        elif _collection_binding is not None or _construct is not None or _generated_closed is not False:
            raise BatchPrepareHeld('no partial collection authority accepted')
        if type(works) is not tuple or len(works) != len(batch._records) or any(type(w) not in (StageWork, TerminalSlot) for w in works):
            raise BatchPrepareHeld('one complete work envelope per original record, in planner order')
        self._config = copy.deepcopy(config); self._code = _code(); self._works = works
        self._meta = []; total_queries = total_prefixes = prefix_bytes = input_bytes = output_bytes = raw_output_bytes = terminal_output_bytes = 0
        infos = []; held = []
        for record, work in zip(batch._records, works):
            if type(work) is TerminalSlot:
                info = validate_terminal_slot(work, batch, len(infos), config,
                    limits.max_input_tensor_bytes-input_bytes, require_reserved=True)
                infos.append(info); input_bytes += info['bytes']
                terminal_bytes = TerminalSlot.output_bytes(work)
                terminal_output_bytes += terminal_bytes; output_bytes += terminal_bytes
                meta = _work_meta(work); _plain(meta); self._meta.append(copy.deepcopy(meta))
                prefix_bytes += len(canonical(meta))  # Historical metadata, no new policy event.
                continue
            if (work.pair_id != record.pair_id or work.original_program_sha256 != record.program_sha256
                    or type(work.queries) is not tuple or type(work.prefixes) is not tuple
                    or work.status not in ('ready', 'held', 'invalid', 'stopped')):
                raise BatchPrepareHeld('work must retain exact whole original/order and literal status')
            if batch._generated_source is None and work.generated_origin is not None:
                raise BatchPrepareHeld('original-action work cannot claim generated origin metadata')
            if batch._generated_source is not None:
                expected_origin=_GENERATED_API[1].receipt(batch._generated_source[len(infos)])
                if work.generated_origin!=expected_origin:
                    raise BatchPrepareHeld('actual generated stage metadata differs from exact origin position')
            if batch._cache_source is not None:
                expected = batch._expectations[len(infos)]
                if (work.expected_source_sha256 != expected.memory_source_sha256
                        or work.expected_context_sha256 != expected.context_sha256):
                    raise BatchPrepareHeld('work differs from observation expectation bound before work existed')
            require_sha(work.expected_source_sha256, 'independently expected original source')
            require_sha(work.expected_context_sha256, 'independently expected observation context')
            if work.stage not in SUPPORTED_STAGES and not (work.stage == 'V' and self._collection is not None):
                raise BatchPrepareHeld('public preparation remains S/T/G; V requires source-owned observed collection')
            if work.status != 'ready':
                if type(work.reason) is not str or not work.reason or work.queries or work.prefixes:
                    raise BatchPrepareHeld('held whole work needs a reason and no executable event claims')
                held.append({'pair_id': work.pair_id, 'status': work.status, 'reason': work.reason}); infos.append(None)
            else:
                if work.reason is not None: raise BatchPrepareHeld('ready work cannot carry an unresolved reason')
                keys = [q.event_path(work.stage) for q in work.queries if type(q) is QueryKey]
                if len(keys) != len(work.queries) or len(set(keys)) != len(keys): raise BatchPrepareHeld('no missing/duplicate query events')
                for q in work.queries: _query(config, q, work.stage)
                prior_keys = []
                for prior in work.prefixes:
                    if type(prior) is not PrefixDecision or prior.stage not in STAGES or STAGES.index(prior.stage) >= STAGES.index(work.stage):
                        raise BatchPrepareHeld('only literal already committed earlier-stage prefixes allowed')
                    _plain(prior.value); head = _query(config, prior.query, prior.stage)
                    head.value_features(prior.value, torch.zeros(1, dtype=torch.float64))
                    prior_keys.append(prior.query.event_path(prior.stage))
                if len(set(prior_keys)) != len(prior_keys): raise BatchPrepareHeld('duplicate committed prefix event')
                info = _bank_info(work.memory, config, limits.max_input_tensor_bytes-input_bytes); infos.append(info); input_bytes += info['bytes']
                if batch._generated_source is not None and (info['source'],info['context'],info['role'],info['component'])!=(expected_origin['source_sha256'],expected_origin['context_sha256'],expected_origin['role'],expected_origin['component_sha256']):
                    raise BatchPrepareHeld('actual generated stage own bank differs from origin')
                if batch._cache_source is not None and (info['role'] != expected.role or info['component'] != expected.component_sha256):
                    raise BatchPrepareHeld('actual bank role/component differs from independently bound expectation')
                if info['source'] != work.expected_source_sha256 or info['context'] != work.expected_context_sha256:
                    raise BatchPrepareHeld('actual memory differs from independently expected source/context receipt hashes')
                raw_bytes = sum(_query(config, q, work.stage).output_width for q in work.queries)*info['element_bytes']
                raw_output_bytes += raw_bytes; output_bytes += 2*raw_bytes  # Stored outputs + one readback clone.
            meta = _work_meta(work); _plain(meta); self._meta.append(copy.deepcopy(meta))
            total_queries += len(work.queries); total_prefixes += len(work.prefixes); prefix_bytes += len(canonical(meta['prefixes']))
            if len(work.queries) > limits.max_queries_per_record: raise BatchPrepareHeld('complete row query bound exceeded')
        if (total_queries > limits.max_total_queries or total_prefixes > limits.max_prefix_events
                or prefix_bytes > limits.max_prefix_json_bytes or input_bytes > limits.max_input_tensor_bytes
                or output_bytes > limits.max_output_tensor_bytes):
            raise BatchPrepareHeld('complete batch query/prefix/tensor bound exceeded before packing')
        self._held = held; self._infos = infos; self._groups = []; self._input_seals = []
        if not held:
            signatures = {(v['role'], v['component'], v['depth'], v['width'], v['device'], v['dtype']) for v in infos}
            if len(signatures) != 1: raise BatchPrepareHeld('one own component/role/tensor configuration per physical batch required')
            stages = tuple(dict.fromkeys(work.stage for work in works if type(work) is StageWork and not (work.stage == 'V' and not work.queries))); packed_bytes = 0
            if len(stages) > limits.max_groups: raise BatchPrepareHeld('complete stage group bound exceeded')
            for stage in stages:
                indices = tuple(i for i, work in enumerate(works) if type(work) is StageWork and work.stage == stage and not (stage == 'V' and not work.queries))
                length = max(infos[i]['tokens'] for i in indices); info = infos[indices[0]]
                packed_bytes += len(indices)*length*(info['depth']*info['width']*info['element_bytes']+1)
            if packed_bytes > limits.max_packed_tensor_bytes: raise BatchPrepareHeld('complete padded tensor bound exceeded before cloning')
            self._input_seals = [_bank_seal(work.memory) for work in works]
            for stage in stages:
                indices = tuple(i for i, work in enumerate(works) if type(work) is StageWork and work.stage == stage and not (stage == 'V' and not work.queries))
                length = max(infos[i]['tokens'] for i in indices)
                # Core already masks padded positions. Owned cat/pad preserves
                # every original tensor graph; no detach or cross-record attention.
                states = tuple(torch.cat(tuple(F.pad(works[i].memory.hidden_states[layer],
                    (0, 0, 0, length-infos[i]['tokens'])) for i in indices), dim=0) for layer in range(infos[0]['depth']))
                mask = torch.cat(tuple(F.pad(works[i].memory.attention_mask,
                    (0, length-infos[i]['tokens']), value=False) for i in indices), dim=0)
                contexts = [{'pair_id': works[i].pair_id, 'context': infos[i]['context'], 'source': infos[i]['source']} for i in indices]
                bank = MemoryBank(states, mask, role=infos[0]['role'], component_sha256=infos[0]['component'],
                    context_sha256=digest({'recipe': VERSION, 'independent_contexts': contexts}), source_sha256=tuple(infos[i]['source'] for i in indices))
                self._groups.append({'stage': stage, 'indices': indices, 'bank': bank, 'seal': _bank_seal(bank),
                    'queries': tuple(copy.deepcopy(works[i].queries) for i in indices),
                    'prefixes': tuple(copy.deepcopy(works[i].prefixes) for i in indices), 'contexts': contexts})
        self._counts = {'records': len(works), 'terminal_lanes': sum(type(w) is TerminalSlot for w in works),
            'active_lanes': sum(type(w) is StageWork for w in works), 'groups': len(self._groups), 'queries': total_queries,
            'prefixes': total_prefixes, 'raster_payload_bytes':raster_payload_bytes,
            'empty_V_lanes':sum(type(work) is StageWork and work.stage == 'V' and not work.queries for work in works),
            'input_tensor_bytes': input_bytes,
            'packed_tensor_bytes': 0 if held else packed_bytes, 'raw_output_tensor_bytes': raw_output_bytes, 'terminal_owned_and_readback_tensor_bytes': terminal_output_bytes,
            'owned_and_readback_output_tensor_bytes': output_bytes, 'output_tensor_bytes': output_bytes}
        self._metadata_sha = digest(self._body()); self._status = 'held' if held else 'open'
        if not held: self._verify()

    def _body(self):
        return {'closed_collection_identity':None if self._collection is None else id(self._collection),
            'actual_raster_seals':[(index,seal) for index,seal in sorted(self._raster_seals.items())], 'execution_lock_identity': self._execution_lock_id, 'batch_sha256': self._batch._sha, 'config': self._config.to_dict(), 'work': self._meta,
            'held': self._held, 'infos': self._infos, 'limits': asdict(self._limits), 'counts': self._counts,
            'original_memory_seals': self._input_seals,
            'groups': [{'stage': g['stage'], 'indices': g['indices'], 'queries': [[asdict(q) for q in row] for row in g['queries']],
                'prefixes': [[asdict(p) for p in row] for row in g['prefixes']], 'contexts': g['contexts'],
                'owned_memory_seal': g['seal']} for g in self._groups]}

    def _verify(self):
        _pipeline_verify(); _verify_owned_lock(self._execution_lock, self._execution_lock_id)
        self._limits.checked(); PhysicalBatch.verify(self._batch)
        if self._collection is not None:
            _collection_verify(self._collection,self._batch,self._collection_config,self._limits,self._collection_binding)
            if self._collection_binding[5](self._collection) is not self._collection_works:
                raise BatchPrepareHeld('owned collection original work tuple changed')
            if self._collection_binding[12](self._collection) is not self._raster_limits:
                raise BatchPrepareHeld('owning raster limits object changed')
            self._collection_binding[14](self._raster_limits)
            for index,(value,structural) in self._rasters.items():
                if _raster_seal(value,self._works[index].expected_source_sha256,structural,
                        self._raster_limits.max_raster_payload_bytes) != self._raster_seals[index]:
                    raise BatchPrepareHeld('actual sampled raster/structural receipt changed before neural work')
        if (type(self) is not PreparedStageBatch or self._status not in ('open', 'running')
                or self._code != _code() or digest(self._body()) != self._metadata_sha
                or [_work_meta(work) for work in self._works] != self._meta):
            raise BatchPrepareHeld('stage preparation source/metadata/original work changed')
        if any(_bank_seal(work.memory) != seal for work, seal in zip(self._works, self._input_seals)):
            raise BatchPrepareHeld('original memory changed, including raw data writes')
        if any(_bank_seal(group['bank']) != group['seal'] for group in self._groups):
            raise BatchPrepareHeld('owned padded memory/mask changed')

    def receipt(self):
        PhysicalBatch.verify(self._batch); self._limits.checked()
        if self._code != _code() or digest(self._body()) != self._metadata_sha: raise BatchPrepareHeld('preparation receipt changed')
        return {**self._batch.receipt(), 'stage_preparation_sha256': self._metadata_sha,
            'stage_status': self._status, 'held_work': copy.deepcopy(self._held), 'counts': copy.deepcopy(self._counts),
            'groups': [{'stage': g['stage'], 'original_row_indices': list(g['indices']),
                'source_contexts': copy.deepcopy(g['contexts']), 'query_counts': [len(row) for row in g['queries']]} for g in self._groups],
            'scope': ('qualification-only independent source-owned observed S/T/G/V rows; no training admission'
                if self._collection is not None else 'qualification-only independent ready S/T/G rows; no controller advancement or training admission'),
            'actual_raster_rows':len(self._rasters), 'packer_native_calls':0,
            'raster_calls': 0, 'optimizer_updates': 0}

    def execute(self, decoder):
        _pipeline_verify(); _verify_owned_lock(self._execution_lock, self._execution_lock_id)
        with self._execution_lock:
            if self._status != 'open': raise BatchPrepareHeld('single-use stage execution already reserved/consumed/held')
            self._status = 'running'  # Claim before validation/neural work; losers own no cleanup.
        try:
            self._verify(); _decoder_guard(decoder, self._config)
            if decoder.role != self._infos[0]['role']: raise BatchPrepareHeld('own decoder/memory role mismatch')
            anchor = decoder.query_head.weight
            if str(anchor.device) != self._infos[0]['device'] or str(anchor.dtype) != self._infos[0]['dtype']:
                raise BatchPrepareHeld('exact decoder/input device and dtype required')
            fingerprint = decoder.fingerprint(max_tensor_bytes=self._limits.max_decoder_tensor_bytes)
            flags = tuple(p.requires_grad for p in decoder.parameters()); self._status = 'running'
            outputs = [make_terminal_return(work, self._batch._sha, index) if type(work) is TerminalSlot else
                (() if work.stage == 'V' and not work.queries else None)
                for index, work in enumerate(self._works)]; calls = 0
            for group in self._groups:
                self._verify(); _decoder_guard(decoder, self._config)
                if any(group['queries']):
                    _DECODER_FUNCTIONS['integrity_checkpoint'](decoder)
                    if group['stage'] == 'V':
                        # Every member is nonempty and was validated against its
                        # own actual G packet before the decoder touches memory.
                        rows = _DECODER_FUNCTIONS['forward'](decoder,'V',group['queries'],group['bank'],
                            prefixes=group['prefixes'],rasters=tuple(self._rasters[i][0] for i in group['indices']),
                            structural_program_sha256=tuple(self._rasters[i][1] for i in group['indices']))
                    else:
                        rows = _DECODER_FUNCTIONS['forward'](decoder, group['stage'], group['queries'], group['bank'], prefixes=group['prefixes'])
                    _DECODER_FUNCTIONS['integrity_checkpoint'](decoder)
                    calls += 1
                else: rows = tuple(() for _ in group['indices'])
                _validate_outputs(self._config, group['queries'], rows, anchor)
                for index, queries, raw in zip(group['indices'], group['queries'], rows):
                    if len(raw) != len(queries): raise BatchPrepareHeld('decoder returned incomplete actual ragged row')
                    outputs[index] = raw
            self._verify(); _decoder_guard(decoder, self._config)
            _DECODER_FUNCTIONS['integrity_checkpoint'](decoder)
            if (decoder.fingerprint(max_tensor_bytes=self._limits.max_decoder_tensor_bytes) != fingerprint
                    or tuple(p.requires_grad for p in decoder.parameters()) != flags or any(row is None for row in outputs)):
                raise BatchPrepareHeld('decoder weights/flags changed or incomplete scatter; no partial publication')
            self._status = 'complete'
            receipt = {**self.receipt(), 'decoder_sha256': fingerprint, 'decoder_calls': calls,
                'event_paths': [({'terminal_trace_sha256': work._trace_sha, 'scored_history_events': work._metadata['scored_events']}
                    if type(work) is TerminalSlot else [q.event_path(work.stage) for q in work.queries]) for work in self._works],
                'lane_kinds': ['terminal' if type(work) is TerminalSlot else 'ready' for work in self._works],
                'complete': True, 'training_admitted': False}
            return _construct_stage_result(tuple(outputs), receipt, self._code, self._limits)
        except BaseException:
            self._status = 'held'
            if self._collection is not None: self._collection_binding[4][2](self._collection)
            raise


class StageBatchResult:
    """One guarded graph-preserving readback; no padding output becomes an event."""
    def __init__(self, rows, receipt, code, limits, *, _construct=None):
        _pipeline_verify()
        if _construct is not _CONSTRUCT: raise BatchPrepareHeld('publish result only through complete guarded execution')
        self._readback_lock = _STAGE_LOCK_FACTORY(); self._readback_lock_id = id(self._readback_lock); self._readback_state = 'fresh'
        self._rows = rows; self._receipt = copy.deepcopy(receipt); self._code = code; self._limits = limits
        self._sha = digest(receipt); self._used = False; self._limits_sha = digest(asdict(limits))
        self._seals = StageBatchResult._snapshot(self)

    def _snapshot(self):
        _pipeline_verify()
        return tuple(TerminalReturn.snapshot(row) if type(row) is TerminalReturn else tuple((id(raw), raw.data_ptr(), tuple(raw.shape), str(raw.dtype), str(raw.device),
            raw._version, raw.requires_grad, _tensor_bytes(raw)) for raw in row) for row in self._rows)

    def readback(self):
        _pipeline_verify(); _verify_owned_lock(self._readback_lock, self._readback_lock_id)
        with self._readback_lock:
            if self._used or self._readback_state != 'fresh':
                raise BatchPrepareHeld('single-use stage result already reserved/consumed/held')
            self._readback_state = 'reserved'  # Claim before hashes/clones; losers cannot poison winner.
        try:
            self._limits.checked()
            if (self._code != _code() or digest(self._receipt) != self._sha
                    or digest(asdict(self._limits)) != self._limits_sha):
                raise BatchPrepareHeld('unchanged stage result required')
            if StageBatchResult._snapshot(self) != self._seals:
                raise BatchPrepareHeld('owned outputs changed before readback')
            result = tuple(TerminalReturn.clone(row) if type(row) is TerminalReturn else tuple(raw.clone() for raw in row) for row in self._rows)
            self._limits.checked(); _pipeline_verify()
            if (self._code != _code() or digest(self._receipt) != self._sha
                    or digest(asdict(self._limits)) != self._limits_sha
                    or StageBatchResult._snapshot(self) != self._seals):
                raise BatchPrepareHeld('stage result changed during readback; no partial publication')
            with self._readback_lock: self._used = True; self._readback_state = 'consumed'
            return result, copy.deepcopy(self._receipt)
        except BaseException:
            with self._readback_lock: self._used = True; self._readback_state = 'held'
            raise


def prepare_stage_batch(batch, works, config, *, limits):
    _pipeline_verify(); result = _PREPARED_NEW(_PREPARED_CLASS)
    _PREPARED_INIT(result, batch, works, config, limits)
    return result



def _prepare_closed_generated_batch(batch,works,lanes,config,*,limits):
    """Actual original S/T/G owning lanes; arbitrary public StageWork is refused."""
    _pipeline_verify();_generated_api();core=_generated._core()[0];caller=sys._getframe(1)
    if (caller.f_globals is not core.__dict__ or caller.f_code is not core.execute_lanes.__code__
            or type(batch) is not PhysicalBatch or batch._generated_source is None
            or type(works) is not tuple or type(lanes) is not tuple or len(works)!=len(batch._records)
            or len(lanes)!=len(works)):
        raise BatchPrepareHeld('actual original generated execute_lanes frame and complete own lanes required')
    PhysicalBatch.verify(batch)
    for row,(lane,work) in enumerate(zip(lanes,works)):
        if type(lane) not in (core.ReadyStage,TerminalSlot):raise BatchPrepareHeld('exact generated S/T/G or real terminal lane required')
        _generated_owner(batch,row,lane._owner)
        if lane._state!='reserved' or lane._reservation!=(batch._sha,row):
            raise BatchPrepareHeld('actual generated lane reservation/position differs')
        if type(lane) is TerminalSlot:
            if work is not lane:raise BatchPrepareHeld('actual original generated terminal slot required')
            TerminalSlot.verify(lane)
        else:
            core.ReadyStage.verify(lane)
            if type(work) is not StageWork or work.memory is not lane._owner.memory or _work_meta(work)!=_work_meta(core.ReadyStage.work(lane)):
                raise BatchPrepareHeld('actual generated ready-stage view differs from owning lane')
    result=_PREPARED_NEW(_PREPARED_CLASS)
    _PREPARED_INIT(result,batch,works,config,limits,_construct=_CONSTRUCT,_generated_closed=True)
    return result


def prepare_continuation_stage_batch(batch, collection, config, *, limits):
    """Explicit closed V route; ordinary prepare_stage_batch keeps its V ban.

    Core owns all-row native permission preflight and actual raster production.
    This entry owns one atomic collection claim and the existing ragged packer.
    """
    _pipeline_verify(); binding = _collection_refs()
    if type(collection) is not binding[1] or not _bound(collection,'claim',binding[4][1]):
        raise BatchPrepareHeld('exact owning one-use prepared collection required')
    binding[4][1](collection)  # Losing duplicate is outside owned cleanup.
    try:
        _collection_verify(collection,batch,config,limits,binding)
        works = binding[5](collection)
        result = _PREPARED_NEW(_PREPARED_CLASS)
        _PREPARED_INIT(result,batch,works,config,limits,_collection=collection,
            _collection_binding=binding,_construct=_CONSTRUCT)
        return result
    except BaseException:
        binding[4][2](collection); raise


def _construct_stage_result(rows, receipt, code, limits):
    _pipeline_verify(); result = _RESULT_NEW(_RESULT_CLASS)
    _RESULT_INIT(result, rows, receipt, code, limits, _construct=_CONSTRUCT)
    return result


def _verify_owned_lock(lock, identity):
    if type(lock) is not _STAGE_LOCK_TYPE or id(lock) != identity:
        raise BatchPrepareHeld('exact unchanged owned stage lock required')


def _pipeline_bindings():
    kinds = (PhysicalBatch, ExpectedObservation, StageWork, PreparedStageBatch, StageBatchResult, _GeneratedRecord)
    if any(type(kind) is not type for kind in kinds): raise BatchPrepareHeld('exact ordinary pipeline classes required')
    return (tuple(id(kind) for kind in kinds), id(threading.Lock), id(_STAGE_LOCK_FACTORY), _STAGE_LOCK_TYPE,
        tuple((id(kind), name, id(member.fget if isinstance(member, property) else member))
            for kind in kinds for name, member in kind.__dict__.items() if callable(member) or isinstance(member, property)),
        tuple((id(kind), id(kind.__new__)) for kind in kinds),
        tuple((name, id(globals()[name])) for name in ('_sha', '_code', '_plain', '_bound', '_work_meta', '_bank_info',
            '_bank_seal', '_tensor_bytes', '_decoder_guard', '_validate_outputs', '_construct_stage_result',
            '_pipeline_verify', '_pipeline_bindings', '_verify_owned_lock', 'prepare_stage_batch',
            'prepare_continuation_stage_batch', '_collection_refs', '_collection_verify', '_collection_views', '_raster_seal',
            '_COLLECTION_READER', '_RASTER_LITERAL_BOUND', '_RASTER_CLASS', '_RASTER_FUNCTIONS', '_STAGE_WORK_CLASS', '_STAGE_WORK_NEW', '_STAGE_WORK_INIT', '_STAGE_WORK_FIELDS',
            'load_cached_physical_batch', 'load_generated_physical_batch', '_prepare_closed_generated_batch', '_generated_api', '_generated_owner', '_GENERATED_BINDING', '_GENERATED_API', '_PREPARED_CLASS', '_PREPARED_NEW', '_PREPARED_INIT',
            '_RESULT_CLASS', '_RESULT_NEW', '_RESULT_INIT', 'TerminalSlot', 'TerminalReturn',
            'validate_terminal_slot', 'make_terminal_return', '_TERMINAL_FUNCTION')))


def _pipeline_verify():
    if (_PACKER_SOURCE_SHA != _sha(__file__) or _PIPELINE_BINDINGS != _pipeline_bindings()
            or _terminal.function_binding is not _TERMINAL_FUNCTION or _TERMINAL_BINDING != _TERMINAL_FUNCTION()):
        raise BatchPrepareHeld('pipeline source/class/constructor/function/terminal/lock binding changed')


_STAGE_WORK_CLASS = StageWork
_STAGE_WORK_NEW = StageWork.__new__
_STAGE_WORK_INIT = StageWork.__init__
_STAGE_WORK_FIELDS = tuple(StageWork.__dataclass_fields__)
_PREPARED_CLASS = PreparedStageBatch
_PREPARED_NEW = PreparedStageBatch.__new__
_PREPARED_INIT = PreparedStageBatch.__init__
_RESULT_CLASS = StageBatchResult
_RESULT_NEW = StageBatchResult.__new__
_RESULT_INIT = StageBatchResult.__init__
_PACKER_SOURCE_SHA = _sha(__file__)
_PIPELINE_BINDINGS = _pipeline_bindings()
