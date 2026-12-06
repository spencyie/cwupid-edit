"""Closed real stopped/completed histories for adopted design Architecture/runtime.

Development API only: V is development-only and requires the separate closed native route; no graph-peak/admission claim.
Imports of the owning continuation and packer are deliberately lazy.
"""
import copy
import hashlib
import math
from pathlib import Path
import threading
import sys
import types
import torch
from action_units_v2 import canonical, digest
from action_units_v2.contract import require_sha

_SLOT_TOKEN = object()
_RETURN_TOKEN = object()
_LOCK_FACTORY = threading.Lock
_LOCK_TYPE = type(_LOCK_FACTORY())
_CORE_LOCK = _LOCK_FACTORY()


class TerminalHeld(ValueError):
    pass


class TerminalAlreadyReserved(TerminalHeld):
    """A losing contender must not invalidate the winning reservation."""


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(65536), b''): value.update(part)
    return value.hexdigest()


def _literal_bound(value, cap):
    """Conservative native-literal bound BEFORE canonical/copy allocation.

    This bounds serialization, not Python heap, autograd or allocator peaks.
    """
    total = nodes = 0; active = set()
    def walk(item, depth):
        nonlocal total, nodes
        nodes += 1
        # PLACEHOLDER: implementation metadata-depth guard, not a native action bound.
        if depth > 64 or nodes > cap: raise TerminalHeld('terminal literal depth/node bound exceeded')
        kind = type(item)
        if kind is str:
            total += 6*len(item)+2
        elif kind is int:
            # PLACEHOLDER: bounded serialization scratch guard; native scalars are far smaller.
            if item.bit_length() > 4096: raise TerminalHeld('terminal integer serialization bound')
            total += max(1, item.bit_length())+2
        elif kind is float:
            if not math.isfinite(item): raise TerminalHeld('finite terminal literals required')
            total += 32
        elif kind in (bool, type(None)): total += 5
        elif kind in (tuple, list, dict):
            if id(item) in active: raise TerminalHeld('cyclic terminal literal')
            active.add(id(item)); total += 2+len(item)
            if kind is dict:
                if any(type(key) is not str for key in item): raise TerminalHeld('terminal string keys required')
                for key, part in item.items(): walk(key, depth+1); walk(part, depth+1)
            else:
                for part in item: walk(part, depth+1)
            active.remove(id(item))
        else: raise TerminalHeld('closed native terminal literal required')
        if total > cap: raise TerminalHeld('complete terminal payload bound exceeded before serialization/copy')
    walk(value, 0); return total


def _tensor_stamp(value):
    if (type(value) is not torch.Tensor or value.layout != torch.strided or value.device.type == 'meta'
            or value.numel() != 1 or not value.is_floating_point() or value.element_size() > 8
            or not bool(torch.isfinite(value).all())):
        raise TerminalHeld('one actual finite ordinary floating whole-trace score required')
    raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return (id(value), value.data_ptr(), value.untyped_storage().nbytes(), tuple(value.shape),
        str(value.dtype), str(value.device), value._version, value.requires_grad, hashlib.sha256(raw).hexdigest())


def _core_initializer():
    # Closed source metadata only, bounded before read/compile. No execution.
    path = Path(__file__).resolve().with_name('continuation.py')
    with path.open('rb') as stream: source = stream.read(2**20+1)
    if not 0 < len(source) <= 2**20:
        raise TerminalHeld('bounded owning initializer source required')
    return path, hashlib.sha256(source).hexdigest(), compile(source, str(path), 'exec', dont_inherit=True)


_CORE_INIT_PATH, _CORE_INIT_SHA, _CORE_INIT_CODE = _core_initializer()


def _make_core_binding():
    # The anchor lives in a closure, not a caller-replaceable first-use tuple.
    # The sole writer accepts no class, callback, receiver or registration data.
    anchor = collection_anchor = None
    def bind_from_finished_core():
        nonlocal anchor, collection_anchor
        _module_verify()
        from . import continuation as core  # Never import while holding _CORE_LOCK.
        caller = sys._getframe(1)
        if (type(core) is not types.ModuleType or caller.f_globals is not core.__dict__
                or caller.f_code != _CORE_INIT_CODE or caller.f_code.co_filename != str(_CORE_INIT_PATH)
                or Path(core.__file__).resolve() != _CORE_INIT_PATH or _sha(_CORE_INIT_PATH) != _CORE_INIT_SHA
                or getattr(getattr(core, '__spec__', None), '_initializing', None) is not True):
            raise TerminalHeld('only actual source-bound owning module completion can pin terminal authority')
        guardian = core._MODULE_VERIFY
        if core.module_verify is not guardian or core.JointAttempt is not core._JOINT_ATTEMPT_CLASS:
            raise TerminalHeld('original owning completion aliases required')
        guardian()  # Original table was completed immediately before this call.
        value = (core, core.JointAttempt, core.JointAttempt._verify, core._terminal_result_state, guardian, core._closed_engine_binding)
        collection_class, v_class = core.PreparedCollection, core.VStageWork
        collection_names = ('verify','claim','close')
        v_names = ('pair_id','original_program_sha256','stage','queries','prefixes','memory',
            'expected_source_sha256','expected_context_sha256','status','reason','raster_value',
            'structural_program_sha256','generated_origin')
        collection_value = (core, collection_class, collection_class.__new__, collection_class.__init__,
            tuple(collection_class.__dict__[name] for name in collection_names),
            collection_class.__dict__['works'].fget, v_class, v_class.__new__, v_class.__init__,
            v_class.__dict__['verify'], v_names, tuple(v_class.__dict__[name].fget for name in v_names),
            collection_class.__dict__['raster_limits'].fget, core.RasterLimits, core.RasterLimits.checked)
        with _CORE_LOCK:
            if anchor is not None or collection_anchor is not None:
                raise TerminalHeld('terminal/collection authority already pinned once')
            anchor = value; collection_anchor = collection_value
    def core_binding():
        _module_verify()
        from . import continuation as core
        with _CORE_LOCK:
            if anchor is None: raise TerminalHeld('owning module did not pin terminal authority')
            bound_core, exact_class, verify, result_state, guardian, engine_factory = anchor
        if (bound_core is not core or core.module_verify is not guardian or core._MODULE_VERIFY is not guardian
                or core.JointAttempt is not exact_class or core._JOINT_ATTEMPT_CLASS is not exact_class
                or exact_class._verify is not verify or core._terminal_result_state is not result_state
                or core._closed_engine_binding is not engine_factory):
            raise TerminalHeld('original owning class/verify/result-state/module guardian changed')
        guardian()  # Invoke retained original function; never a current alias.
        return anchor
    def collection_binding():
        core_binding()  # Retained original guardian, before any current class lookup.
        with _CORE_LOCK:
            if collection_anchor is None: raise TerminalHeld('closed collection authority was not pinned')
            value = collection_anchor
        (core, collection_class, collection_new, collection_init, collection_methods, works_get,
            v_class, v_new, v_init, v_verify, v_names, v_getters, raster_get, raster_class, raster_checked) = value
        if (core.PreparedCollection is not collection_class or core.VStageWork is not v_class
                or collection_class.__new__ is not collection_new or collection_class.__init__ is not collection_init
                or any(collection_class.__dict__[name] is not function
                    for name,function in zip(('verify','claim','close'),collection_methods))
                or collection_class.__dict__['works'].fget is not works_get
                or collection_class.__dict__['raster_limits'].fget is not raster_get
                or core.RasterLimits is not raster_class or raster_class.checked is not raster_checked
                or v_class.__new__ is not v_new or v_class.__init__ is not v_init
                or v_class.__dict__['verify'] is not v_verify
                or any(v_class.__dict__[name].fget is not function for name,function in zip(v_names,v_getters))):
            raise TerminalHeld('original collection/V class/constructor/method/property changed')
        return value
    return bind_from_finished_core, core_binding, collection_binding


_bind_from_finished_core, _core_binding, _collection_binding = _make_core_binding()


def _owner(owner):
    core, exact_class, verify, result_state, guardian, engine_factory = _core_binding()
    if type(owner) is not exact_class: raise TerminalHeld('exact real owning continuation required')
    verify(owner)
    result = owner._result
    if (owner._status != 'complete' or type(result) is not dict
            or owner._terminal_seal != result_state(result)):
        raise TerminalHeld('only original unchanged completed owning publication can be carried')
    _closed_result_kind(result,generated_origin=core.packer._generated_api()[3](owner))
    restored = result.get('restored_original_calls')
    if restored is not None and (type(restored) is not list or digest(restored) != owner.original_program_sha256):
        raise TerminalHeld('completed teacher restoration must retain the entire exact original')
    return core, result


def _closed_result_kind(result,*,generated_origin=None):
    """Source-owned completion or budget stop; invalid/held never become terminals.

    The original engine already validated/normalized a complete program before
    publication. Its owning whole-result seal, not a caller's flags, grants this
    transport. This repeats no render, normalize, policy event or loss term.
    """
    trace, scores = result['trace'], result['scores']
    if type(trace) is not dict or type(scores) is not dict:
        raise TerminalHeld('actual native trace/score dictionaries required')
    body = {key:value for key,value in trace.items() if key != 'trace_sha256'}
    if (trace.get('trace_sha256') != digest(body)
            or scores.get('trace_sha256') != trace['trace_sha256']
            or type(scores.get('scored_events')) is not int or scores['scored_events'] <= 0):
        raise TerminalHeld('actual nonempty closed scored trace receipt required')
    kind = result.get('terminal')
    if kind == 'stopped':
        if (result.get('executable') is not False or trace.get('status') != 'stopped'
                or scores.get('stopped') is not True or result.get('program') is not None
                or any(step['stage'] == 'V' for step in trace['steps'])):
            raise TerminalHeld('only actual scored S/T/G count-stop history supported')
    elif kind == 'complete':
        if (result.get('executable') is not True or trace.get('status') != 'complete'
                or scores.get('stopped') is not False or result.get('invalid_reason') is not None
                or result.get('full_program_legality_checked_within_declared_scope') is not True
                or type(result.get('program')) is not list
                or type(result.get('normalized_execution_program')) is not list):
            raise TerminalHeld('only actual executable validated complete program is a completed terminal')
    elif kind=='invalid' and generated_origin is not None:
        if (result.get('executable') is not False or trace.get('status')!='complete'
                or scores.get('stopped') is not False or result.get('program') is not None
                or result.get('normalized_execution_program') is not None
                or type(result.get('invalid_reason')) is not str or not result['invalid_reason']):
            raise TerminalHeld('actual closed scored generated invalid terminal required')
    else: raise TerminalHeld('invalid/infrastructure-held/unfinished histories are not terminal lanes')
    return kind


def _caps(owner):
    payload = owner._limits.max_terminal_payload_bytes
    tensor = owner._limits.max_terminal_tensor_bytes
    if any(type(value) is not int or value <= 0 for value in (payload, tensor)):
        raise TerminalHeld('literal positive terminal payload/tensor bounds required')
    return payload, tensor


def _shadow(value):
    return bool(set(value.__dict__) & {name for name, member in type(value).__dict__.items()
        if callable(member) or isinstance(member, property)})


def _bindings():
    classes = (TerminalSlot, TerminalReturn, TerminalHeld, TerminalAlreadyReserved)
    if any(type(kind) is not type for kind in classes): raise TerminalHeld('exact ordinary terminal classes required')
    return (tuple(id(kind) for kind in classes), id(threading.Lock), id(_LOCK_FACTORY), _LOCK_TYPE, id(_CORE_LOCK), id(_CORE_INIT_CODE), str(_CORE_INIT_PATH), _CORE_INIT_SHA,
        tuple((id(kind), name, id(member.fget if isinstance(member, property) else member))
            for kind in classes for name, member in kind.__dict__.items()
            if callable(member) or isinstance(member, property)),
        tuple((id(kind), id(kind.__new__)) for kind in classes),
        tuple((name, id(globals()[name])) for name in ('_sha', '_literal_bound', '_tensor_stamp', '_core_initializer', '_make_core_binding', '_bind_from_finished_core', '_core_binding', '_collection_binding', '_owner', '_closed_result_kind',
            '_caps', '_shadow', '_bindings', '_construct_slot', '_construct_return', '_commit_terminal_locked', '_module_verify', '_slot_shallow', 'function_binding',
            'make_terminal_slot', 'validate_terminal_slot', 'make_terminal_return',
            '_SLOT_CLASS', '_SLOT_NEW', '_SLOT_INIT', '_RETURN_CLASS', '_RETURN_NEW', '_RETURN_INIT')))


def _module_verify():
    if _SOURCE_SHA != _sha(__file__) or _BINDINGS != _bindings():
        raise TerminalHeld('terminal source/class/constructor/function/lock binding changed')


def function_binding():
    _module_verify(); return _BINDINGS


def _slot_shallow(slot):
    _module_verify()
    if (type(slot) is not TerminalSlot or _shadow(slot) or type(slot._lock) is not _LOCK_TYPE
            or slot._receiver != (id(slot), id(slot._owner), id(slot._result), id(slot._lock))):
        raise TerminalHeld('exact unchanged terminal slot/receiver/owned lock required')


class TerminalSlot:
    """A one-batch capability carrying a real already-closed scored stopped/completed trace."""
    def __init__(self, owner, *, _construct=None):
        if _construct is not _SLOT_TOKEN: raise TerminalHeld('use exact terminal owner factory')
        _module_verify(); _, result = _owner(owner); payload, tensor = _caps(owner)
        _literal_bound(result['trace'], payload)
        score = result['scores']['whole_log_prob']
        if type(score) is not torch.Tensor or score.numel() != 1 or 2*score.numel()*score.element_size() > tensor:
            raise TerminalHeld('owned terminal result and readback clone exceed output bound')
        stamp = _tensor_stamp(score)
        self._owner = owner; self._result = result; self._score = score; self._score_stamp = stamp
        self._issue_ordinal = owner._terminal_issue_ordinal+1
        self.pair_id = owner.pair_id; self.original_program_sha256 = owner.original_program_sha256
        self._trace_sha = digest(result['trace']); self._metadata = self._body(); self._metadata_sha = digest(self._metadata)
        self._lock = _LOCK_FACTORY(); self._state = 'fresh'; self._reservation = None; self._owned_return = None
        self._return_state = 'none'; self._receiver = (id(self), id(owner), id(result), id(self._lock))

    @property
    def memory(self): return self._owner.memory

    def _body(self):
        from policy_joint_batch_prepare_v1 import prepare as packer
        origin=packer._generated_api()[3](self._owner)
        body = {'lane_kind': 'terminal', 'pair_id': self.pair_id,
            'original_program_sha256': self.original_program_sha256, 'terminal': _closed_result_kind(self._result,generated_origin=origin),
            'policy_trace_already_closed': True, 'new_policy_events_in_this_batch': False,
            'transport_issue_ordinal': self._issue_ordinal,
            'trace_sha256': self._trace_sha, 'scored_events': self._result['scores']['scored_events'],
            'score_sha256': _tensor_stamp(self._score)[-1], 'role': self._owner.decoder.role,
            'source_sha256': self.memory.source_sha256[0], 'context_sha256': self.memory.context_sha256,
            'component_sha256': self.memory.component_sha256, 'decoder_sha256': self._owner._fingerprint}
        if origin is not None:body['generated_origin']=origin
        return body

    def verify(self):
        _slot_shallow(self); _, result = _owner(self._owner); payload, _ = _caps(self._owner)
        _literal_bound(result['trace'], payload)
        if (result is not self._result or result['scores']['whole_log_prob'] is not self._score
                or self._score_stamp != _tensor_stamp(self._score) or self._trace_sha != digest(result['trace'])
                or self._metadata_sha != digest(self._body()) or self._metadata_sha != digest(self._metadata)):
            raise TerminalHeld('terminal owner/trace/score/metadata changed')
        with self._lock:
            if (type(self._issue_ordinal) is not int or self._issue_ordinal <= 0
                    or self._issue_ordinal > self._owner._terminal_issue_ordinal
                    or self._state in ('fresh', 'reserved') and self._owner._terminal_slot_current is not self):
                raise TerminalHeld('terminal is not its owning issued capability')
            if self._state not in ('fresh', 'reserved', 'consumed'):
                raise TerminalHeld('terminal capability permanently held')
            if self._state == 'fresh' and (self._reservation is not None or self._return_state != 'none' or self._owned_return is not None):
                raise TerminalHeld('fresh terminal transport state changed')
            if self._state in ('reserved', 'consumed') and (type(self._reservation) is not tuple or len(self._reservation) != 2
                    or type(self._reservation[1]) is not int or self._reservation[1] < 0
                    or self._return_state not in ('none', 'building', 'built')):
                raise TerminalHeld('reserved terminal transport state changed')
            if self._state == 'consumed' and (self._return_state != 'built' or type(self._owned_return) is not TerminalReturn
                    or self._owned_return._readback_state != 'consumed' or self._owned_return._child is None):
                raise TerminalHeld('consumed terminal has no actual completed owned readback')
        return self

    def metadata(self):
        _module_verify(); TerminalSlot.verify(self); return copy.deepcopy(self._metadata)

    def reserved_for(self, batch_sha256, row_index):
        _slot_shallow(self)
        with self._lock: return self._state == 'reserved' and self._reservation == (batch_sha256, row_index)

    def reserve(self, batch_sha256, row_index):
        _slot_shallow(self); require_sha(batch_sha256, 'terminal physical batch')
        if type(row_index) is not int or row_index < 0: raise TerminalHeld('literal terminal row index required')
        # Reserve BEFORE owner/source/hash work; a duplicate contender never owns cleanup.
        with self._owner._lock:
            if self._owner._advancing or self._owner._status != 'complete' or self._owner._terminal_slot_current is not self:
                raise TerminalAlreadyReserved('terminal owner is not available for this reservation')
            with self._lock:
                if self._state != 'fresh': raise TerminalAlreadyReserved('terminal capability already reserved/consumed/held')
                self._state = 'reserved'; self._reservation = (batch_sha256, row_index)
        try: TerminalSlot.verify(self)
        except BaseException:
            TerminalSlot.fail(self, batch_sha256, row_index); raise

    def validate_consumption(self, batch_sha256, row_index):
        _module_verify(); TerminalSlot.verify(self)
        with self._lock:
            if (self._state != 'reserved' or self._reservation != (batch_sha256, row_index)
                    or self._return_state != 'built' or type(self._owned_return) is not TerminalReturn
                    or self._owned_return._readback_state != 'consumed' or self._owned_return._child is None):
                raise TerminalHeld('only the owning completed result readback consumes a terminal reservation')
        TerminalReturn.snapshot(self._owned_return)
        TerminalReturn.snapshot(self._owned_return._child)

    def consume(self, batch_sha256, row_index):
        TerminalSlot.validate_consumption(self, batch_sha256, row_index)
        with self._owner._lock:
            with self._lock: _commit_terminal_locked(self, batch_sha256, row_index)

    def fail(self, batch_sha256, row_index):
        _slot_shallow(self)
        with self._owner._lock:
            with self._lock:
                if self._state == 'reserved' and self._reservation == (batch_sha256, row_index): self._state = 'held'

    def output_bytes(self):
        TerminalSlot.verify(self); return 2*self._score.numel()*self._score.element_size()


def _construct_slot(owner):
    _module_verify(); result = _SLOT_NEW(_SLOT_CLASS)
    _SLOT_INIT(result, owner, _construct=_SLOT_TOKEN)
    return result


def _construct_return(slot, source_score, *, variant, parent=None):
    _module_verify(); result = _RETURN_NEW(_RETURN_CLASS)
    _RETURN_INIT(result, slot, source_score, variant=variant, parent=parent, _construct=_RETURN_TOKEN)
    return result


def _commit_terminal_locked(slot, batch_sha256, row_index):
    """Closed core friend: caller owns all owner/lane locks at one commit boundary.

    Full hashes and source checks belong to validate_consumption before locks.
    This helper performs no callback, hash, clone, neural call or token borrowing.
    """
    if (type(slot) is not TerminalSlot or type(slot._lock) is not _LOCK_TYPE
            or type(slot._owner._lock) is not _LOCK_TYPE or not slot._lock.locked() or not slot._owner._lock.locked()
            or slot._state != 'reserved' or slot._reservation != (batch_sha256, row_index)
            or slot._return_state != 'built' or type(slot._owned_return) is not TerminalReturn
            or slot._owned_return._readback_state != 'consumed' or slot._owned_return._child is None):
        raise TerminalHeld('exact locked terminal commit state required')
    slot._state = 'consumed'


def make_terminal_slot(owner):
    _module_verify(); _owner(owner)
    # Exactly one live transport lease per real stopped owner. Consumed history
    # may mint a new explicit carry; no new policy event or loss is introduced.
    with owner._lock:
        if owner._advancing or owner._status != 'complete':
            raise TerminalAlreadyReserved('terminal owner is busy/closed')
        with owner._terminal_issue_lock:
            _owner(owner)
            previous = owner._terminal_slot_current
            if previous is not None:
                if type(previous) is not TerminalSlot or previous._owner is not owner:
                    raise TerminalHeld('owner terminal issue receiver changed')
                with previous._lock:
                    if previous._state != 'consumed':
                        raise TerminalAlreadyReserved('owner already has an outstanding terminal capability')
            result = _construct_slot(owner)
            owner._terminal_slot_current = result; owner._terminal_slot_current_id = id(result)
            owner._terminal_issue_ordinal += 1
    TerminalSlot.verify(result)
    return result


def validate_terminal_slot(slot, physical_batch, row_index, config, max_bytes, *, require_reserved=True):
    """Exact cached/stream original and actual own-bank binding before neural work."""
    _module_verify()
    from policy_joint_batch_prepare_v1 import prepare as packer
    if (type(physical_batch) is not packer.PhysicalBatch or type(row_index) is not int
            or not 0 <= row_index < len(physical_batch._records) or type(require_reserved) is not bool
            or type(max_bytes) is not int or max_bytes <= 0):
        raise TerminalHeld('exact complete terminal physical batch/position/byte budget required')
    packer.PhysicalBatch.verify(physical_batch); TerminalSlot.verify(slot)
    if require_reserved and not TerminalSlot.reserved_for(slot, physical_batch._sha, row_index):
        raise TerminalHeld('terminal is not reserved for this exact batch and original position')
    if not require_reserved:
        with slot._lock:
            if slot._state != 'fresh': raise TerminalAlreadyReserved('preflight needs a fresh terminal capability')
    packer._generated_owner(physical_batch,row_index,slot._owner)
    record = physical_batch._records[row_index]
    if slot.pair_id != record.pair_id or slot.original_program_sha256 != record.program_sha256:
        raise TerminalHeld('terminal moved from its complete original physical position')
    info = packer._bank_info(slot.memory, config, max_bytes)
    if physical_batch._cache_source is not None:
        expected = physical_batch._expectations[row_index]
        if (type(expected) is not packer.ExpectedObservation
                or (expected.pair_id, expected.row_sha256, expected.original_program_sha256, expected.source_record_sha256)
                != (record.pair_id, record.row_sha256, record.program_sha256, record.source_record_sha256)):
            raise TerminalHeld('terminal cached original/row/source expectation differs')
        if ((info['source'], info['context'], info['role'], info['component']) !=
                (expected.memory_source_sha256, expected.context_sha256, expected.role, expected.component_sha256)):
            raise TerminalHeld('actual terminal memory differs from cached source/context/role/component expectation')
    return info


class TerminalReturn:
    """Owned history output; exactly one owned→readback clone, no new policy event."""
    def __init__(self, slot, source_score, *, variant, parent=None, _construct=None):
        if _construct is not _RETURN_TOKEN: raise TerminalHeld('use exact owning terminal result factory')
        _module_verify(); TerminalSlot.verify(slot)
        if variant not in ('owned', 'readback'): raise TerminalHeld('closed terminal output variant required')
        if variant == 'owned' and source_score is not slot._score: raise TerminalHeld('original closed score required')
        if variant == 'readback' and (type(parent) is not TerminalReturn or parent._variant != 'owned'
                or parent._slot is not slot or source_score is not parent._score or parent._readback_state != 'cloning'):
            raise TerminalHeld('readback needs its exact reserved owning terminal result')
        self._slot = slot; self._variant = variant; self._parent = parent
        self._batch_binding = slot._reservation; self._metadata = slot.metadata(); self._metadata_sha = digest(self._metadata)
        self._score = source_score.clone(); self._score_stamp = _tensor_stamp(self._score)
        self._lock = _LOCK_FACTORY(); self._readback_state = 'fresh' if variant == 'owned' else 'published'; self._child = None
        self._receiver = (id(self), id(slot), id(parent), id(self._lock))
        self._output_binding = digest({'variant': variant, 'parent': id(parent), 'batch': self._batch_binding})

    def snapshot(self):
        _module_verify(); TerminalSlot.verify(self._slot)
        if (type(self) is not TerminalReturn or _shadow(self) or type(self._lock) is not _LOCK_TYPE
                or self._receiver != (id(self), id(self._slot), id(self._parent), id(self._lock))
                or self._output_binding != digest({'variant': self._variant, 'parent': id(self._parent), 'batch': self._batch_binding})
                or self._readback_state not in (('fresh', 'cloning', 'consumed') if self._variant == 'owned' else ('published',))
                or self._batch_binding != self._slot._reservation or self._score_stamp != _tensor_stamp(self._score)
                or self._metadata_sha != digest(self._metadata) or self._metadata_sha != digest(self._slot.metadata())):
            raise TerminalHeld('terminal output binding/score/metadata/receiver changed')
        return {'terminal_metadata': copy.deepcopy(self._metadata), 'score_stamp': self._score_stamp,
            'batch_binding': self._batch_binding, 'variant': self._variant}

    def clone(self):
        _module_verify(); TerminalReturn.snapshot(self)
        with self._lock:
            if self._variant != 'owned' or self._readback_state != 'fresh':
                raise TerminalAlreadyReserved('terminal result readback already reserved/consumed')
            self._readback_state = 'cloning'
        try:
            child = _construct_return(self._slot, self._score, variant='readback', parent=self)
            TerminalReturn.snapshot(child)
            with self._lock: self._child = child; self._readback_state = 'consumed'
            return child
        except BaseException:
            with self._lock: self._readback_state = 'held'
            TerminalSlot.fail(self._slot, *self._batch_binding); raise

    @property
    def score(self):
        TerminalReturn.snapshot(self)
        if self._variant != 'readback' or self._slot._state != 'consumed':
            raise TerminalHeld('terminal score is published only after owning result readback/consume')
        # Already-owned readback tensor: no third hidden clone or repeated allocation.
        return self._score

    @property
    def trace(self):
        TerminalReturn.snapshot(self)
        if self._variant != 'readback' or self._slot._state != 'consumed':
            raise TerminalHeld('terminal trace is published only after owning result readback/consume')
        return copy.deepcopy(self._slot._result['trace'])


def make_terminal_return(slot, batch_sha256, row_index):
    _module_verify(); TerminalSlot.verify(slot)
    if not TerminalSlot.reserved_for(slot, batch_sha256, row_index):
        raise TerminalHeld('exact reserved terminal output binding required')
    with slot._lock:
        if slot._return_state != 'none': raise TerminalAlreadyReserved('terminal output factory already reserved')
        slot._return_state = 'building'
    try:
        result = _construct_return(slot, slot._score, variant='owned')
        TerminalReturn.snapshot(result)
        with slot._lock: slot._owned_return = result; slot._return_state = 'built'
        return result
    except BaseException:
        TerminalSlot.fail(slot, batch_sha256, row_index); raise


_SLOT_CLASS = TerminalSlot
_SLOT_NEW = TerminalSlot.__new__
_SLOT_INIT = TerminalSlot.__init__
_RETURN_CLASS = TerminalReturn
_RETURN_NEW = TerminalReturn.__new__
_RETURN_INIT = TerminalReturn.__init__
_SOURCE_SHA = _sha(__file__)
_BINDINGS = _bindings()
