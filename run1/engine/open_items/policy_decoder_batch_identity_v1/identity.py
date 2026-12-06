"""Opt-in stage-bounded decoder identity cache, owner authority 4 November.

Ordinary in-place mutations and replacements are checked on every cached use.
Raw .data/storage writes are detected by automatic full checks around every
physical neural stage, before collection publication/close, and at scope exit.
A write restored between those checks is outside this cache's observation
contract. The unchanged default path hashes actual bytes on every call.
"""
import asyncio
import contextvars
from dataclasses import fields
import hashlib
from pathlib import Path
import threading
import torch
from torch import nn

_ACTIVE = contextvars.ContextVar('decoder_batch_identity', default=None)
_BYPASS = contextvars.ContextVar('decoder_batch_identity_full_read', default=False)
_ATTEMPT_BYPASS = contextvars.ContextVar('decoder_batch_identity_full_attempt_read', default=False)
_OWNERS = {}
_LOCK = threading.RLock()


class BatchIdentityHeld(ValueError): pass


def _task():
    try: return asyncio.current_task()
    except RuntimeError: return None


def _stamp(value):
    if (type(value) not in (torch.Tensor, nn.Parameter) or value.layout != torch.strided
            or value.device.type == 'meta' or torch.is_inference(value)):
        raise BatchIdentityHeld('ordinary real tensor storage required')
    storage = value.untyped_storage()
    return (id(value), storage._cdata, storage.data_ptr(), storage.nbytes(), value.data_ptr(),
            value.storage_offset(), tuple(value.shape), tuple(value.stride()), str(value.dtype),
            str(value.device), value._version, value.requires_grad)


def _registration(model):
    """Read only native registration dictionaries; no state_dict producer hook."""
    from policy_joint_batch_prepare_v1 import prepare as packer
    result = []; tensors = []; seen = set(); active = set()
    def walk(module):
        if id(module) in active or type(module) not in packer._MODULE_FORWARDS:
            raise BatchIdentityHeld('closed acyclic decoder module topology required')
        mappings = []
        for name in ('_modules', '_parameters', '_buffers'):
            value = vars(module).get(name)
            if type(value) is not dict: raise BatchIdentityHeld('native exact registration dictionaries required')
            mappings.append((name, id(value), tuple((key, id(part)) for key, part in value.items())))
        if any(type(key) is not str for name in ('_parameters', '_buffers', '_modules') for key in vars(module)[name]):
            raise BatchIdentityHeld('literal registration keys required')
        hooks = tuple((name, id(vars(module)[name]), len(vars(module)[name])) for name in
                      ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks', '_backward_pre_hooks',
                       '_state_dict_hooks', '_state_dict_pre_hooks'))
        if any(size for _, _, size in hooks): raise BatchIdentityHeld('callback-free decoder modules required')
        if not packer._bound(module, 'forward', packer._MODULE_FORWARDS[type(module)]):
            raise BatchIdentityHeld('original closed module forward required')
        result.append((id(module), type(module), module.training, tuple(mappings), hooks))
        for name in ('_parameters', '_buffers'):
            for value in vars(module)[name].values():
                if value is not None and id(value) not in seen:
                    tensors.append(value); seen.add(id(value))
        active.add(id(module))
        for child in vars(module)['_modules'].values():
            if child is not None: walk(child)
        active.remove(id(module))
    walk(model)
    return tuple(result), tuple(tensors)


def _config(model):
    from action_units_v2.contract import _immutable_tuple
    from policy_decoder_v1 import DecoderConfig, HeadSpec, OperationSpec
    value = model.config
    if (type(value) is not DecoderConfig or type(value.heads) is not tuple or type(value.operations) is not tuple
            or any(type(head) is not HeadSpec for head in value.heads)
            or any(type(op) is not OperationSpec for op in value.operations)):
        raise BatchIdentityHeld('exact closed immutable decoder configuration required')
    result = []
    for descriptor in (value, *value.heads, *value.operations):
        state = []
        for field in fields(descriptor):
            part = getattr(descriptor, field.name)
            if descriptor is value and field.name in ('heads', 'operations'): pass
            elif type(part) not in (str, int, float, bool, type(None)) and not _immutable_tuple(part):
                raise BatchIdentityHeld('only recursively immutable configuration leaves may be cached')
            state.append((field.name, part))
        result.append((descriptor, type(descriptor), tuple(state)))
    return value, tuple(result)


def _current(model):
    value = _ACTIVE.get()
    if value is None or _BYPASS.get(): return None
    if type(value) is not DecoderBatchIdentity or value._model is not model:
        return None
    value._verify()
    return value


def cached_fingerprint(model, *, max_tensor_bytes):
    value = _current(model)
    if value is None: return None
    if type(max_tensor_bytes) is not int or max_tensor_bytes < value._logical_bytes:
        raise BatchIdentityHeld('fingerprint byte allowance must cover the complete cached state')
    value._hits += 1
    return value._fingerprint


def cached_model_state(model, cap):
    value = _current(model)
    if value is None: return None
    if type(cap) is not int or cap < value._backing_bytes:
        raise BatchIdentityHeld('model-state byte allowance must cover complete backing storage')
    value._hits += 1
    return value._model_state


def checkpoint(model):
    value = _current(model)
    if value is not None: value._checkpoint()


_ATTEMPT_FIELDS = ('decoder', 'memory', '_renderer', '_source', '_schema', '_limits', '_lock',
    '_raster_limits', '_options', '_code', '_engine_functions', '_generator', '_numerical_identity',
    '_profile_identity', '_limits_sha', '_raster_limits_sha', '_renderer_sha', '_source_sha',
    '_schema_sha', '_teacher_sha', '_replay_sha', '_memory', '_generated_origin')


def _source_meta(source):
    import numpy as np
    if type(source) is not np.ndarray:
        raise BatchIdentityHeld('exact original ndarray source required')
    return (id(source), source.__array_interface__['data'][0], source.shape, source.strides, str(source.dtype))


def enroll_attempt(owner):
    if _ATTEMPT_BYPASS.get() or _BYPASS.get(): return
    value = _current(owner.decoder)
    if value is None: return
    if owner._decoder_identity is not None:
        raise BatchIdentityHeld('legacy per-attempt identity cannot be combined with the batch identity scope')
    if id(owner) not in value._attempts:
        if len(value._attempts) >= 1024:
            raise BatchIdentityHeld('explicit diagnostic cache owner bound exceeded')
        limit_values = tuple((limit, tuple((field.name, getattr(limit, field.name)) for field in fields(limit)))
                             for limit in (owner._limits, owner._raster_limits) if limit is not None)
        value._attempts[id(owner)] = (owner, tuple((name, getattr(owner, name)) for name in _ATTEMPT_FIELDS),
                                      _source_meta(owner._source), limit_values)


def cached_attempt_verify(owner, check_rng):
    if _ATTEMPT_BYPASS.get() or _BYPASS.get(): return False
    value = _current(owner.decoder)
    if value is None or id(owner) not in value._attempts: return False
    from policy_joint_continuation_v1 import continuation as core
    from policy_joint_batch_prepare_v1 import prepare as packer
    original, static, source_meta, limit_values = value._attempts[id(owner)]
    if (owner is not original or type(owner) is not core.JointAttempt or core._shadow(owner)
            or any(getattr(owner, name) is not part for name, part in static)
            or type(owner._lock) is not core._LOCK_TYPE
            or owner._status not in ('new', 'running', 'ready', 'complete', 'boundary')
            or type(owner._terminal_issue_lock) is not core._LOCK_TYPE
            or id(owner._terminal_issue_lock) != owner._terminal_issue_lock_id
            or id(owner._terminal_slot_current) != owner._terminal_slot_current_id
            or type(owner._terminal_issue_ordinal) is not int or owner._terminal_issue_ordinal < 0
            or owner._receiver != (id(owner), id(owner.decoder), id(owner.memory), id(owner._renderer),
                                  id(owner._source), id(owner._schema), id(owner._limits), id(owner._lock))
            or id(owner._raster_limits) != owner._raster_limits_id
            or id(owner._native_request) != owner._native_request_id
            or id(owner._native_budget) != owner._native_budget_id
            or owner._engine_functions != (core._engine()._joint_editor_steps, core._engine().run_joint_editor)
            or id(owner._decoder_identity) != owner._decoder_identity_id
            or id(owner._decoder_identity_limits) != owner._decoder_identity_limits_id
            or core._option_state(owner._options) != owner._options_seal
            or owner._generator is not owner._options['generator']
            or any(type(getattr(limit, name)) is not int or getattr(limit, name) != expected
                   for limit, entries in limit_values for name, expected in entries)
            or _source_meta(owner._source) != source_meta
            or check_rng and core.JointAttempt._rng_state(owner) != owner._rng):
        value._held = True
        raise BatchIdentityHeld('cached attempt receiver/state/options/source metadata/RNG changed')
    packer._MEMORY_FUNCTIONS['verify'](owner.memory)
    if owner._raster_limits is not None:
        if type(owner._raster_limits) is not core.RasterLimits or core._shadow(owner._raster_limits):
            value._held = True
            raise BatchIdentityHeld('cached native limits receiver changed')
        core.RasterLimits.checked(owner._raster_limits)
    value._attempt_hits += 1
    return True


def cached_config_match(model, config):
    value = _current(model)
    return value is not None and config is value._config


def attempt_checkpoint(owner):
    value = _current(owner.decoder)
    if value is None: return
    from policy_joint_continuation_v1 import continuation
    token = _ATTEMPT_BYPASS.set(True)
    try:
        continuation.JointAttempt._verify(owner, check_rng=owner._status != 'running')
        value._attempt_full_checks += 1
    except BaseException:
        value._held = True
        raise
    finally: _ATTEMPT_BYPASS.reset(token)
    enroll_attempt(owner)


class DecoderBatchIdentity:
    """One exclusive no-update diagnostic scope, never reused after exit.

    Full byte identities must already match the independent owners' enrolled
    identities. This cache does not refresh identities or permit optimizer work.
    """
    def __init__(self, model, *, max_tensor_bytes):
        from policy_decoder_v1 import SharedDecoder
        if type(model) is not SharedDecoder or type(max_tensor_bytes) is not int or max_tensor_bytes <= 0:
            raise BatchIdentityHeld('exact decoder and explicit positive host-read cap required')
        self._model = model; self._cap = max_tensor_bytes
        self._entered = False; self._closed = False; self._held = False
        self._hits = 0; self._full_checks = 0; self._token = None
        self._attempts = {}; self._attempt_hits = 0; self._attempt_full_checks = 0

    def __enter__(self):
        from policy_joint_continuation_v1 import continuation
        if self._entered or self._closed or _ACTIVE.get() is not None:
            raise BatchIdentityHeld('fresh non-nested batch identity scope required')
        with _LOCK:
            if id(self._model) in _OWNERS: raise BatchIdentityHeld('decoder already belongs to a live identity scope')
            _OWNERS[id(self._model)] = self
        try:
            self._thread = threading.get_ident(); self._task = _task()
            self._registration, self._tensors = _registration(self._model)
            self._stamps = tuple(_stamp(value) for value in self._tensors)
            self._backing_bytes = sum(value.untyped_storage().nbytes() for value in self._tensors)
            self._logical_bytes = sum(value.numel()*value.element_size() for value in self._model.state_dict().values())
            if max(self._backing_bytes, self._logical_bytes) > self._cap:
                raise BatchIdentityHeld('complete model byte cap exceeded before hashing')
            self._config, self._descriptors = _config(self._model)
            self._maps = (id(self._model._heads), tuple(self._model._heads.items()),
                          id(self._model._operations), tuple(self._model._operations.items()), self._model.role)
            self._fingerprint = self._model.fingerprint(max_tensor_bytes=self._cap)
            self._model_state = continuation._model_state(self._model, self._cap)
            self._entered = True; self._full_checks = 1
            self._token = _ACTIVE.set(self)
            self._verify()
            return self
        except BaseException:
            self._held = True; self._closed = True
            if self._token is not None: _ACTIVE.reset(self._token)
            with _LOCK: _OWNERS.pop(id(self._model), None)
            raise

    def _verify(self):
        try:
            if (self._held or self._closed or not self._entered or threading.get_ident() != self._thread
                    or _task() is not self._task or _OWNERS.get(id(self._model)) is not self):
                raise BatchIdentityHeld('identity scope is held/closed or used by another thread/task')
            registration, tensors = _registration(self._model)
            if (registration != self._registration or len(tensors) != len(self._tensors)
                    or any(left is not right for left, right in zip(tensors, self._tensors))
                    or tuple(_stamp(value) for value in tensors) != self._stamps):
                raise BatchIdentityHeld('decoder registration/storage/version/shape/stride/dtype/grad changed')
            if self._model.config is not self._config:
                raise BatchIdentityHeld('decoder configuration receiver changed')
            for descriptor, kind, state in self._descriptors:
                if type(descriptor) is not kind or any(getattr(descriptor, name) is not part for name, part in state):
                    raise BatchIdentityHeld('immutable configuration descriptor changed')
            if self._maps != (id(self._model._heads), tuple(self._model._heads.items()),
                              id(self._model._operations), tuple(self._model._operations.items()), self._model.role):
                raise BatchIdentityHeld('decoder role/head/operation map changed')
        except BaseException:
            self._held = True
            raise

    def _checkpoint(self):
        from policy_joint_continuation_v1 import continuation
        self._verify(); token = _BYPASS.set(True)
        try:
            if (self._model.fingerprint(max_tensor_bytes=self._cap) != self._fingerprint
                    or continuation._model_state(self._model, self._cap) != self._model_state):
                raise BatchIdentityHeld('full decoder byte identity changed at physical boundary')
            self._full_checks += 1
        except BaseException:
            self._held = True
            raise
        finally: _BYPASS.reset(token)
        # Tensor bytes were independently checked once above. Reverify every
        # enrolled live owner's complete mutable source/schema/teacher/profile
        # now, while reusing only that just-checked decoder identity.
        token = _ATTEMPT_BYPASS.set(True)
        try:
            for record in tuple(self._attempts.values()):
                owner = record[0]
                if owner._status in ('closed', 'held'): continue
                continuation.JointAttempt._verify(owner, check_rng=owner._status != 'running')
                self._attempt_full_checks += 1
        except BaseException:
            self._held = True
            raise
        finally: _ATTEMPT_BYPASS.reset(token)

    def receipt(self):
        return {'mode': 'explicit-stage-bounded-versions-and-storage', 'full_byte_checks': self._full_checks,
                'cached_hits': self._hits, 'cached_attempt_hits': self._attempt_hits,
                'full_attempt_checks': self._attempt_full_checks, 'closed': self._closed, 'held': self._held,
                'raw_storage_detection': 'full physical stage/publication/close and scope boundaries',
                'mutable_attempt_detection': 'before every advance/native call, physical stages/publication/close/exit',
                'execution_scope': 'instrumented closed collection path only',
                'optimizer_updates_permitted': False, 'training_admitted': False}

    def __exit__(self, error_type, error, traceback):
        try:
            try: self._checkpoint()
            except BaseException as final_error:
                if error is None: raise
                error.add_note('decoder identity final full check failed: ' + str(final_error))
        finally:
            self._closed = True
            if self._token is not None: _ACTIVE.reset(self._token)
            with _LOCK: _OWNERS.pop(id(self._model), None)
        return False


def _function_stamp(value):
    return (value, getattr(value, '__code__', None), getattr(value, '__defaults__', None),
            getattr(value, '__kwdefaults__', None), getattr(value, '__closure__', None))


def source_binding():
    """Passive source-authenticated getter used by the exact decoder method."""
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != _SOURCE_SHA:
        raise BatchIdentityHeld('batch identity source changed')
    current = tuple((name, _function_stamp(globals().get(name))) for name, _ in _FUNCTIONS)
    methods = tuple((name, _function_stamp(value)) for name, value in DecoderBatchIdentity.__dict__.items() if callable(value))
    if current != _FUNCTIONS or methods != _METHODS:
        raise BatchIdentityHeld('batch identity functions/methods changed')
    return _API


_API = (cached_fingerprint, cached_model_state, checkpoint, cached_attempt_verify, enroll_attempt, cached_config_match, attempt_checkpoint)
_FUNCTIONS = tuple((name, _function_stamp(value)) for name, value in tuple(globals().items())
                   if callable(value) and getattr(value, '__module__', None) == __name__ and not isinstance(value, type))
_METHODS = tuple((name, _function_stamp(value)) for name, value in DecoderBatchIdentity.__dict__.items() if callable(value))
_SOURCE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
