"""Closed S/T/G plus explicit source-bound V continuation of the single adopted joint-editor body.

Development interface: V/raster needs exact native reservations; no optimizer or admission. Bounds
cover per-request metadata and retained raw-output logical bytes, not total
resident tensors, scores, Python/autograd/allocator peaks or saved graphs.
The engine imports only the closed binding factory; this module imports the
engine lazily, so its definition-time class/method capture cannot form a cycle.
"""
import copy
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import threading
import time
import types

import numpy as np
import torch
from action_units_v2 import canonical, digest
from action_units_v2.contract import require_sha
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_decoder_v1 import MemoryBank, SharedDecoder, QueryKey, PrefixDecision, RasterObservation
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_joint_batch_prepare_v1 import PreparationLimits, StageWork
from policy_joint_batch_prepare_v1 import prepare as packer
from . import terminal

_RASTER_VERIFY = RasterObservation.verify
_RASTER_BODY = RasterObservation.body.fget
_RASTER_SHA = RasterObservation.sha256.fget

VERSION = 'closed-owning-joint-continuation/2-explicit-V-candidate'
_TOKEN = object()
_LOCK_FACTORY = threading.Lock
_LOCK_TYPE = type(_LOCK_FACTORY())


class ContinuationHeld(ValueError):
    pass


class AlreadyReserved(ContinuationHeld):
    """Losing contenders cannot poison a reservation they do not own."""


@dataclass(frozen=True)
class ContinuationLimits:
    max_pending_count: int
    max_pending_payload_bytes: int
    max_queries: int
    max_prefix_events: int
    max_prefix_payload_bytes: int
    max_output_tensor_bytes: int
    max_retained_raw_tensor_bytes: int
    max_memory_tensor_bytes: int
    max_source_bytes: int
    max_schema_bytes: int
    max_teacher_bytes: int
    max_terminal_payload_bytes: int
    max_terminal_tensor_bytes: int
    max_payload_nodes: int
    max_payload_depth: int
    max_fingerprint_bytes: int
    deadline_unix: int

    def checked(self):
        if any(type(value) is not int or value <= 0 for value in asdict(self).values()):
            raise ContinuationHeld('all pending/payload/query/prefix/tensor/time bounds must be explicit positive integers')
        if time.time() >= self.deadline_unix:
            raise ContinuationHeld('continuation deadline expired')
        if self.max_pending_count != 1:
            raise ContinuationHeld('one pending request per owning attempt; batch capacity is separately bounded')
        return self


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(65536), b''): value.update(part)
    return value.hexdigest()


def _plain_bound(value, cap, limits):
    """Conservative serialization bound before canonical/deepcopy allocation."""
    total = nodes = 0; active = set()
    def walk(item, depth):
        nonlocal total, nodes
        nodes += 1
        if nodes > limits.max_payload_nodes or depth > limits.max_payload_depth:
            raise ContinuationHeld('complete literal node/depth bound exceeded')
        kind = type(item)
        if kind is str: total += 6*len(item)+2
        elif kind is int:
            if item.bit_length() > 4096: raise ContinuationHeld('literal integer serialization bound exceeded')
            total += max(1, item.bit_length())+2
        elif kind is float:
            if not math.isfinite(item): raise ContinuationHeld('finite literal values required')
            total += 32
        elif kind in (bool, type(None)): total += 5
        elif kind in (tuple, list, dict):
            if id(item) in active: raise ContinuationHeld('cyclic literal payload forbidden')
            active.add(id(item)); total += 2+len(item)
            if kind is dict:
                if any(type(key) is not str for key in item): raise ContinuationHeld('literal string keys required')
                for key, part in item.items(): walk(key, depth+1); walk(part, depth+1)
            else:
                for part in item: walk(part, depth+1)
            active.remove(id(item))
        else: raise ContinuationHeld('closed finite plain literal payload required')
        if total > cap: raise ContinuationHeld('complete literal byte bound exceeded before copy/serialization')
    walk(value, 0)
    return total


def _tensor_state(value):
    if (type(value) not in (torch.Tensor,torch.nn.Parameter) or value.layout != torch.strided
            or value.device.type == 'meta' or torch.is_inference(value)):
        raise ContinuationHeld('ordinary real owned tensor required')
    data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return (id(value), value.data_ptr(), value.untyped_storage().nbytes(), tuple(value.shape),
        str(value.dtype), str(value.device), value._version, value.requires_grad,
        hashlib.sha256(data).hexdigest())


def _model_state(decoder, cap):
    cached = packer._DECODER_FUNCTIONS['_identity_api'](decoder)[1](decoder, cap)
    if cached is not None: return cached
    values = tuple(decoder.named_parameters())+tuple(decoder.named_buffers())
    if sum(value.untyped_storage().nbytes() for _,value in values) > cap:
        raise ContinuationHeld('complete model backing-storage byte bound exceeded before hash')
    return tuple((name,_tensor_state(value)) for name,value in values)


def _literal_event(value):
    if type(value) is QueryKey:
        return {'head': value.head, 'operation': value.operation, 'target_slot': value.target_slot,
            'tree_path': value.tree_path, 'record_index': value.record_index, 'component_index': value.component_index}
    if type(value) is PrefixDecision:
        return {'stage': value.stage, 'query': _literal_event(value.query), 'value': value.value}
    raise ContinuationHeld('exact native query/prefix required')


def _terminal_result_state(result):
    """Seal actual original publication, including tensor bytes and identities."""
    def walk(value):
        if type(value) is torch.Tensor: return {'tensor': _tensor_state(value)}
        if type(value) in (QueryKey, PrefixDecision): return walk(asdict(value))
        if type(value) is dict:
            # Native selected-op maps have exact (operation,target) tuple keys.
            # Tagged pairs preserve key types/order without JSON coercion.
            if any(type(key) not in (str,tuple) for key in value): raise ContinuationHeld('native terminal key required')
            return {'native_mapping': [(walk(key),walk(part)) for key,part in value.items()]}
        if type(value) in (tuple, list): return [walk(part) for part in value]
        if type(value) in (str, int, bool, type(None)): return value
        if type(value) is float and math.isfinite(value): return value
        raise ContinuationHeld('unknown actual terminal result member')
    return digest(walk(result))


def _result_bound(result, limits):
    tensor_bytes = payload_bytes = nodes = 0; active = set()
    def walk(value, depth=0):
        nonlocal tensor_bytes, payload_bytes, nodes
        nodes += 1
        if depth > limits.max_payload_depth or nodes > limits.max_payload_nodes:
            raise ContinuationHeld('complete terminal node/depth bound exceeded before retention')
        if type(value) is torch.Tensor:
            tensor_bytes += value.numel()*value.element_size()
            if tensor_bytes > limits.max_terminal_tensor_bytes:
                raise ContinuationHeld('complete terminal logical tensor bound exceeded')
            payload_bytes += 128
        elif type(value) in (QueryKey, PrefixDecision): walk(_literal_event(value),depth+1)
        elif type(value) in (dict, tuple, list):
            if id(value) in active: raise ContinuationHeld('cyclic actual terminal result')
            active.add(id(value)); payload_bytes += 2+len(value)
            if type(value) is dict:
                if any(type(key) not in (str,tuple) for key in value): raise ContinuationHeld('native terminal key required')
                for key,part in value.items(): walk(key,depth+1); walk(part,depth+1)
            else:
                for part in value: walk(part,depth+1)
            active.remove(id(value))
        elif type(value) is str: payload_bytes += 6*len(value)+2
        elif type(value) is int:
            if value.bit_length()>4096: raise ContinuationHeld('terminal integer bound exceeded')
            payload_bytes += max(1,value.bit_length())+2
        elif type(value) is float:
            if not math.isfinite(value): raise ContinuationHeld('finite terminal literals required')
            payload_bytes += 32
        elif type(value) in (bool,type(None)): payload_bytes += 5
        else: raise ContinuationHeld('unknown terminal result value')
        if payload_bytes > limits.max_terminal_payload_bytes:
            raise ContinuationHeld('complete terminal payload bound exceeded before metadata allocation')
    walk(result)


def _profile_binding(profile, schema):
    if profile is None: return None
    from policy_joint_native_editor_v1.controller import NativeJointProfile
    from policy_joint_hsl_editor_v1.controller import HSLJointProfile
    from policy_joint_mixed_editor_v1.controller import MixedJointProfile
    from policy_joint_curve_editor_v1.controller import CurveJointProfile
    from policy_joint_observed_editor_v1.controller import ObservedJointProfile
    approved = (NativeJointProfile,HSLJointProfile,MixedJointProfile,CurveJointProfile,ObservedJointProfile)
    if type(profile) not in approved or _shadow(profile): raise ContinuationHeld('exact unchanged approved numerical profile required')
    method = type(profile).__dict__['verify']
    if not _bound(profile,'verify',method): raise ContinuationHeld('profile receiver/function changed')
    method(profile,schema)
    return (type(profile), method, digest(profile.identity))


def _option_state(options):
    return (tuple((name,options[name]) for name in ('max_stage_queries','max_prefix_events','max_fingerprint_bytes')),
        tuple((name,id(options[name])) for name in ('numerical_profile','teacher_calls','generator','replay','_numeric_profile')))


def _shadow(value):
    return bool(set(value.__dict__) & {name for name, member in type(value).__dict__.items()
        if callable(member) or isinstance(member, property)})


def _bound(owner, name, function):
    method = getattr(owner, name, None)
    return getattr(method, '__self__', None) is owner and getattr(method, '__func__', None) is function


def _engine():
    from policy_joint_editor_v1 import controller
    return controller


def _code():
    # Namespace all nested ownership maps; same basenames must never overwrite.
    result = {'engine/'+key: value for key, value in _engine()._code().items()}
    result.update({'packer/'+key: value for key, value in packer._code().items()})
    for name in ('continuation.py', 'terminal.py', '__init__.py'):
        result['continuation/'+name] = _sha(Path(__file__).with_name(name))
    if _IDENTITY_BINDING is not None:
        for name in ('__init__.py','identity.py'):
            result['decoder_identity/'+name]=_sha(Path(__file__).parent.parent/'policy_decoder_identity_v1'/name)
    return result


def _bindings():
    from . import terminal
    classes = (ContinuationLimits, RasterLimits, JointAttempt, ReadyStage, RasterReady, VStageWork,
        PreparedCollection, StageDelivery, BoundaryHold,
        ContinuationHeld, AlreadyReserved, MemoryBank, SharedDecoder, QueryKey, PrefixDecision,
        DecoderNumericalProfile, PreparationLimits, StageWork, RasterObservation)
    names = ('_sha', '_plain_bound', '_tensor_state', '_model_state', '_literal_event', '_terminal_result_state', '_result_bound',
        '_profile_binding', '_option_state', '_native_callable_snapshot','_native_callable_unchanged',
        '_native_capture','_native_api','_identity_capture','_identity_api','_identity_matches','_config_purity_guard','_same_config_decoder_guard','_raster_info',
        '_ready_domain','_collection_preflight','_lane_receipt',
        '_shadow', '_bound', '_engine', '_code', '_bindings', 'module_verify', '_make_closed_engine_binding', '_closed_engine_binding',
        'execute_lanes', 'execute_ready_batch')
    return (tuple(id(kind) for kind in classes),
        tuple((id(kind), name, id(member.fget if isinstance(member, property) else member))
            for kind in classes for name, member in kind.__dict__.items()
            if callable(member) or isinstance(member, property)),
        tuple((id(kind), id(kind.__new__)) for kind in classes),
        tuple((name, id(globals()[name])) for name in names),
        id(_MODULE_VERIFY), id(_JOINT_ATTEMPT_CLASS), id(threading.Lock), id(_LOCK_FACTORY), _LOCK_TYPE,
        id(packer.prepare_stage_batch), id(getattr(packer,'prepare_continuation_stage_batch',None)), id(packer.PreparedStageBatch),
        id(packer.PreparedStageBatch.execute), id(packer.StageBatchResult.readback),
        id(packer._bank_info), id(packer._bank_seal), id(packer._decoder_guard),
        id(packer._validate_outputs),id(packer._query),id(pixel_sha256),id(digest),id(canonical),
        id(JointAttempt.__dict__['from_generated']),_native_callable_snapshot(JointAttempt.__dict__['from_generated'].__func__),
        id(_NATIVE_BINDING),id(_IDENTITY_BINDING),id(_RASTER_VERIFY),id(_RASTER_BODY),id(_RASTER_SHA),
        id(_CONFIG_CLASS),id(_CONFIG_TO_DICT),id(_CONFIG_TO_DICT_STAMP),_native_callable_snapshot(_CONFIG_TO_DICT),
        id(threading.get_ident),id(types.GeneratorType),
        terminal.function_binding())


def module_verify():
    # Refuse a replaced public alias or factory descriptor before snapshotting
    # its metadata. A foreign alias need not even define the new static factory.
    if type(JointAttempt) is not type or JointAttempt is not _JOINT_ATTEMPT_CLASS:
        raise ContinuationHeld('continuation original attempt class binding changed')
    factory = JointAttempt.__dict__.get('from_generated')
    if type(factory) is not staticmethod or type(factory.__func__) is not types.FunctionType:
        raise ContinuationHeld('continuation original generated factory descriptor changed')
    if _SOURCE_SHA != _sha(__file__) or _BINDINGS != _bindings():
        raise ContinuationHeld('continuation source/class/constructor/function/lock binding changed')


@dataclass(frozen=True)
class RasterLimits:
    """Logical native-request/receipt limits, not native allocator peak limits."""
    max_observations_per_collection: int
    max_total_source_pixels: int
    max_structural_payload_bytes: int
    max_raster_payload_bytes: int
    max_collection_payload_bytes: int
    deadline_unix: int

    def checked(self):
        if any(type(value) is not int or value <= 0 for value in asdict(self).values()):
            raise ContinuationHeld('explicit positive raster request/receipt/count/deadline bounds required')
        if time.time() >= self.deadline_unix:
            raise ContinuationHeld('native collection deadline expired')
        return self


def _native_callable_snapshot(function):
    if type(function) is not types.FunctionType:
        raise ContinuationHeld('ordinary original native callable required')
    # PLACEHOLDER: bounded callable metadata, unrelated to policy/action support.
    nodes=0
    def literal(value,depth=0):
        nonlocal nodes
        nodes+=1
        if nodes>64 or depth>8: raise ContinuationHeld('native callable-default metadata cap exceeded')
        if type(value) in (str,int,float,bool,type(None)): return
        if type(value) is tuple:
            if len(value)>32: raise ContinuationHeld('native default tuple cap exceeded')
            for part in value: literal(part,depth+1)
            return
        raise ContinuationHeld('closed immutable native callable defaults required')
    defaults=function.__defaults__; keywords=function.__kwdefaults__
    if defaults is not None: literal(defaults)
    if keywords is not None:
        if type(keywords) is not dict or len(keywords)>32 or any(type(key) is not str for key in keywords):
            raise ContinuationHeld('bounded literal native keyword defaults required')
        for value in keywords.values(): literal(value)
    return (function,function.__code__,defaults,tuple(defaults or ()),keywords,
        tuple(keywords.items()) if keywords is not None else (),function.__closure__)


def _native_callable_unchanged(stamp):
    function,code,defaults,values,keywords,items,closure=stamp
    if (function.__code__ is not code or function.__defaults__ is not defaults
            or function.__kwdefaults__ is not keywords or function.__closure__ is not closure): return False
    if defaults is not None and (len(defaults)!=len(values) or any(a is not b for a,b in zip(defaults,values))): return False
    if keywords is not None and (len(keywords)!=len(items)
            or any(key not in keywords or keywords[key] is not value for key,value in items)): return False
    return True


def _native_capture():
    """Authenticate the passive owning getter before invoking any native alias."""
    try:
        import policy_native_render_budget_v1 as module
        from policy_native_render_budget_v1 import budget as authority
    except ModuleNotFoundError as error:
        if error.name != 'policy_native_render_budget_v1': raise
        return None
    path=Path(__file__).resolve().parent.parent/'policy_native_render_budget_v1'/'budget.py'
    # PLACEHOLDER: engineering source-metadata cap, not a native/action limit.
    with path.open('rb') as stream: source=stream.read(2**20+1)
    if (not 0<len(source)<=2**20 or type(module) is not types.ModuleType
            or type(authority) is not types.ModuleType or type(authority.__dict__.get('__file__')) is not str
            or Path(authority.__dict__['__file__']).resolve()!=path):
        raise ContinuationHeld('bounded actual owning native-authority source required')
    compiled=compile(source,str(path),'exec',dont_inherit=True)  # Metadata only; never execute source text.
    codes=tuple(value for value in compiled.co_consts if type(value) is types.CodeType
        and value.co_name=='continuation_binding')
    getter=module.__dict__.get('continuation_binding')
    if (len(codes)!=1 or type(getter) is not types.FunctionType
            or getter is not authority.__dict__.get('continuation_binding')
            or getter.__globals__ is not authority.__dict__ or getter.__code__!=codes[0]
            or getter.__code__.co_filename!=str(path) or getter.__defaults__ is not None
            or getter.__kwdefaults__ is not None or getter.__closure__ is not None):
        raise ContinuationHeld('actual source-defined zero-argument native getter required before first invocation')
    # The genuine getter invokes its ORIGINAL private guardian and returns
    # ORIGINAL definition-time refs. Never ask a current public binding table
    # to certify current public classes/factories.
    result=getter()
    if type(result) is not tuple or len(result)!=2:
        raise ContinuationHeld('closed original native API receipt required')
    fixed,methods=result
    names=('NativeAttemptBudget','NativeCollectionPermit','NativePermission','reserve_collection','function_binding')
    if (type(fixed) is not tuple or len(fixed)!=len(names) or type(methods) is not tuple or len(methods)!=8
            or any(type(kind) is not type for kind in fixed[:3])
            or any(type(function) is not types.FunctionType for function in (*fixed[3:],*methods))
            or any(module.__dict__.get(name) is not value or authority.__dict__.get(name) is not value
                for name,value in zip(names,fixed))):
        raise ContinuationHeld('original native class/factory/function exports changed before first binding')
    classes=tuple((kind,kind.__dict__.get('__new__'),kind.__dict__.get('__init__')) for kind in fixed[:3])
    constructors=tuple(init for kind,new,init in classes)
    new_functions=tuple(new.__func__ if type(new) is staticmethod else new for kind,new,init in classes if new is not None)
    stamps=tuple(_native_callable_snapshot(function) for function in (*fixed[3:],*methods,*constructors,*new_functions))
    binding=fixed[-1]()
    if any(not _native_callable_unchanged(stamp) for stamp in stamps):
        raise ContinuationHeld('native public callable changed during first binding')
    return module,authority,path,hashlib.sha256(source).hexdigest(),getter,getter.__code__,names,fixed,binding,methods,stamps,classes


_NATIVE_BINDING = _native_capture()


def _native_api():
    if _NATIVE_BINDING is None:
        raise ContinuationHeld('closed durable native bundle API is absent; no raster work authorized')
    module,authority,path,source_sha,getter,code,names,fixed,binding,methods,stamps,classes=_NATIVE_BINDING
    with path.open('rb') as stream: source=stream.read(2**20+1)
    if (not 0<len(source)<=2**20 or hashlib.sha256(source).hexdigest()!=source_sha
            or type(module) is not types.ModuleType or type(authority) is not types.ModuleType
            or module.__dict__.get('continuation_binding') is not getter
            or authority.__dict__.get('continuation_binding') is not getter
            or getter.__globals__ is not authority.__dict__ or getter.__code__ is not code
            or getter.__defaults__ is not None or getter.__kwdefaults__ is not None or getter.__closure__ is not None
            or any(module.__dict__.get(name) is not value or authority.__dict__.get(name) is not value
                for name,value in zip(names,fixed))
            or any(kind.__dict__.get('__new__') is not new or kind.__dict__.get('__init__') is not init for kind,new,init in classes)
            or any(not _native_callable_unchanged(stamp) for stamp in stamps)
            or fixed[-1]()!=binding):
        raise ContinuationHeld('source-authenticated definition-time native authority changed')
    return fixed,methods



def _identity_capture():
    """Authenticate the exact passive identity getter before invoking aliases."""
    try:
        import policy_decoder_identity_v1 as module
        from policy_decoder_identity_v1 import identity as authority
    except ModuleNotFoundError as error:
        if error.name != 'policy_decoder_identity_v1': raise
        return None
    path=Path(__file__).resolve().parent.parent/'policy_decoder_identity_v1'/'identity.py'
    with path.open('rb') as stream: source=stream.read(2**20+1)
    if (not 0<len(source)<=2**20 or type(module) is not types.ModuleType
            or type(authority) is not types.ModuleType
            or Path(authority.__dict__.get('__file__','')).resolve()!=path):
        raise ContinuationHeld('bounded actual decoder-identity source required')
    compiled=compile(source,str(path),'exec',dont_inherit=True)  # Metadata only.
    codes=tuple(value for value in compiled.co_consts if type(value) is types.CodeType
        and value.co_name=='continuation_binding')
    getter=module.__dict__.get('continuation_binding')
    if (len(codes)!=1 or type(getter) is not types.FunctionType
            or getter is not authority.__dict__.get('continuation_binding')
            or getter.__globals__ is not authority.__dict__ or getter.__code__!=codes[0]
            or getter.__code__.co_filename!=str(path) or getter.__defaults__ is not None
            or getter.__kwdefaults__ is not None or getter.__closure__ is not None):
        raise ContinuationHeld('original identity getter required before first callback')
    result=getter()
    if type(result) is not tuple or len(result)!=2:
        raise ContinuationHeld('original closed identity API required')
    fixed,methods=result; names=('FrozenDecoderIdentity','IdentityLimits')
    if (type(fixed) is not tuple or len(fixed)!=2 or any(type(value) is not type for value in fixed)
            or type(methods) is not tuple or len(methods)!=5
            or any(type(value) is not types.FunctionType for value in methods)
            or any(module.__dict__.get(name) is not value or authority.__dict__.get(name) is not value
                for name,value in zip(names,fixed))):
        raise ContinuationHeld('original identity class/method exports changed')
    constructors=tuple((kind,kind.__dict__.get('__new__'),kind.__dict__.get('__init__')) for kind in fixed)
    stamps=tuple(_native_callable_snapshot(function) for function in
        (*methods,*(init for kind,new,init in constructors)))
    if any(not _native_callable_unchanged(stamp) for stamp in stamps) or getter()!=result:
        raise ContinuationHeld('identity callable changed during first binding')
    return module,authority,path,hashlib.sha256(source).hexdigest(),getter,getter.__code__,names,fixed,methods,stamps,constructors


_IDENTITY_BINDING = _identity_capture()


def _identity_api():
    if _IDENTITY_BINDING is None:
        raise ContinuationHeld('opt-in closed decoder identity package is absent')
    module,authority,path,source_sha,getter,code,names,fixed,methods,stamps,constructors=_IDENTITY_BINDING
    with path.open('rb') as stream: source=stream.read(2**20+1)
    if (not 0<len(source)<=2**20 or hashlib.sha256(source).hexdigest()!=source_sha
            or module.__dict__.get('continuation_binding') is not getter
            or authority.__dict__.get('continuation_binding') is not getter
            or getter.__code__ is not code or getter.__globals__ is not authority.__dict__
            or getter.__defaults__ is not None or getter.__kwdefaults__ is not None or getter.__closure__ is not None
            or any(module.__dict__.get(name) is not value or authority.__dict__.get(name) is not value
                for name,value in zip(names,fixed))
            or any(kind.__dict__.get('__new__') is not new or kind.__dict__.get('__init__') is not init
                for kind,new,init in constructors)
            or any(not _native_callable_unchanged(stamp) for stamp in stamps)
            or getter()!=(fixed,methods)):
        raise ContinuationHeld('source-authenticated original decoder identity changed')
    return fixed,methods


def _identity_matches(owner):
    """Same pending guard position; actual tensor contents are hashed EACH time."""
    if (id(owner._decoder_identity)!=owner._decoder_identity_id
            or id(owner._decoder_identity_limits)!=owner._decoder_identity_limits_id):
        raise ContinuationHeld('identity owner/limit receiver changed')
    if owner._decoder_identity is None:
        return (owner._decoder_identity_limits is None
            and owner._fingerprint==owner.decoder.fingerprint(max_tensor_bytes=owner._options['max_fingerprint_bytes'])
            and owner._model==_model_state(owner.decoder,owner._options['max_fingerprint_bytes']))
    fixed,methods=_identity_api()
    if (type(owner._decoder_identity) is not fixed[0] or type(owner._decoder_identity_limits) is not fixed[1]
            or owner._decoder_identity._model is not owner.decoder
            or owner._decoder_identity._limits is not owner._decoder_identity_limits):
        raise ContinuationHeld('exact own-model identity and caller limits required')
    return methods[1](owner._decoder_identity)==owner._fingerprint


_CONFIG_CLASS = packer.DecoderConfig
_CONFIG_TO_DICT = _CONFIG_CLASS.to_dict
_CONFIG_TO_DICT_STAMP = _native_callable_snapshot(_CONFIG_TO_DICT)

# Entry/final close use only this closed config check: they do not acquire a
# new decoder.modules()/parameters() callback route before legacy verification.
def _config_purity_guard(decoder, config):
    if (type(decoder) is not packer.SharedDecoder or type(config) is not _CONFIG_CLASS
            or config is not decoder.config):
        raise ContinuationHeld('opt-in fast guard requires the exact decoder and identical sealed owner config')
    state = vars(config)
    if type(state) is not dict:
        raise ContinuationHeld('opt-in config requires an exact native instance dictionary')
    # Refuse shadows BEFORE getattr/_bound can inspect a caller-supplied value.
    if (_CONFIG_CLASS.__dict__.get('to_dict') is not _CONFIG_TO_DICT
            or not _native_callable_unchanged(_CONFIG_TO_DICT_STAMP)
            or 'to_dict' in state
            or not packer._bound(config,'to_dict',_CONFIG_TO_DICT)):
        raise ContinuationHeld('opt-in config requires the original bound source-owned to_dict without instance shadow')


# Only the already-F4-verified pending owner branch uses this full same-config
# predicate. A copied config still requires the original complete pair guard.
def _same_config_decoder_guard(decoder, config):
    _config_purity_guard(decoder, config)
    if (type(decoder) is not packer.SharedDecoder or decoder.training
            or any(not packer._bound(decoder, name, function) for name, function in packer._DECODER_FUNCTIONS.items())
            or decoder.role == 'reference' and any(p.requires_grad for p in decoder.parameters())):
        raise packer.BatchPrepareHeld('exact eval shared decoder/config/method binding required')
    for module in decoder.modules():
        if (type(module) not in packer._MODULE_FORWARDS or not packer._bound(module, 'forward', packer._MODULE_FORWARDS[type(module)])
                or any(getattr(module, name) for name in ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks'))):
            raise packer.BatchPrepareHeld('closed exact module methods without callbacks required')

def _raster_info(owner, value, structural_sha256):
    if type(value) is not RasterObservation or _shadow(value):
        raise ContinuationHeld('exact actual native RasterObservation required')
    require_sha(structural_sha256,'actual structural program')
    # Bound the owned literal packet BEFORE native verify/body deepcopy. This
    # does not claim to bound allocations inside the preceding native function.
    _plain_bound(value._body,owner._raster_limits.max_raster_payload_bytes,owner._limits)
    if (not _bound(value,'verify',_RASTER_VERIFY)
            or type(value).__dict__['body'].fget is not _RASTER_BODY
            or type(value).__dict__['sha256'].fget is not _RASTER_SHA):
        raise ContinuationHeld('native raster receiver/function changed')
    body = _RASTER_VERIFY(value,source_sha256=owner._source_sha,
        structural_program_sha256=structural_sha256)
    if body['renderer_sha256'] != digest(owner._renderer.identity):
        raise ContinuationHeld('native observation uses a different actual renderer')
    return {'sha256':_RASTER_SHA(value),'structural_program_sha256':structural_sha256,
        'source_sha256':body['source_sha256'],'renderer_sha256':body['renderer_sha256'],
        'slots':tuple(row['slot'] for row in body['masks']),
        'payload_bytes':_plain_bound(body,owner._raster_limits.max_raster_payload_bytes,owner._limits)}


def _ready_domain(owner, stage, queries, prefix):
    if (type(queries) is not tuple or type(prefix) is not tuple
            or stage not in (*packer.SUPPORTED_STAGES,'V')
            or len(queries)>owner._limits.max_queries or len(prefix)>owner._limits.max_prefix_events):
        raise ContinuationHeld('one exact bounded actual stage query/prefix bundle required')
    keys = []
    for query in queries:
        packer._query(owner.decoder.config,query,stage)
        keys.append(query.event_path(stage))
    if len(set(keys)) != len(keys): raise ContinuationHeld('duplicate actual query event')
    if any(type(value) is not PrefixDecision for value in prefix):
        raise ContinuationHeld('exact already committed native prefix required')
    body = {'stage':stage,'queries':[_literal_event(q) for q in queries],
        'prefixes':[_literal_event(p) for p in prefix]}
    _plain_bound(body['prefixes'],owner._limits.max_prefix_payload_bytes,owner._limits)
    _plain_bound(body,owner._limits.max_pending_payload_bytes,owner._limits)
    heads = {head.name:head for head in owner.decoder.config.heads}
    output = sum(heads[q.head].output_width for q in queries)*owner.decoder.query_head.weight.element_size()
    if (2*output>owner._limits.max_output_tensor_bytes
            or owner._retained_bytes+2*output>owner._limits.max_retained_raw_tensor_bytes):
        raise ContinuationHeld('complete raw+readback output bound exceeded before forward/clones')
    return output


def _collection_preflight(batch, lanes, config, limits, raster_limits):
    """All actual rows/caps before native work; no padded tensor allocation."""
    limits.checked(); batch.verify()
    total_queries=total_prefixes=prefix_bytes=input_bytes=output_bytes=0
    native_calls=source_pixels=structural_bytes=collection_bytes=0; infos=[]; groups={}
    for row,(record,lane) in enumerate(zip(batch._records,lanes)):
        owner=lane._owner; JointAttempt._verify(owner)
        packer._generated_owner(batch,row,owner)
        if owner._raster_limits is not None or owner._native_budget is not None:
            fixed,methods=_native_api()
            if type(owner._native_budget) is not fixed[0]:
                raise ContinuationHeld('native attempt authority must bind before any raster-enabled neural collection')
            methods[0](owner._native_budget,owner)
        if owner.pair_id!=record.pair_id or owner.original_program_sha256!=record.program_sha256:
            raise ContinuationHeld('whole original order differs before native or neural work')
        if type(lane) is terminal.TerminalSlot:
            info=terminal.validate_terminal_slot(lane,batch,row,config,
                limits.max_input_tensor_bytes-input_bytes,require_reserved=False)
            output_bytes+=terminal.TerminalSlot.output_bytes(lane)
            terminal_meta_bytes=_plain_bound(terminal.TerminalSlot.metadata(lane),
                limits.max_prefix_json_bytes,owner._limits)
            prefix_bytes+=terminal_meta_bytes; collection_bytes+=terminal_meta_bytes
            infos.append(info); input_bytes+=info['bytes']; continue
        if type(lane) is RasterReady:
            RasterReady.verify(lane)
            if type(raster_limits) is not RasterLimits or owner._raster_limits is not raster_limits:
                raise ContinuationHeld('one explicit identical native collection scope required')
            native_calls+=bool(lane._queries)
            if lane._queries: source_pixels+=owner._source.shape[0]*owner._source.shape[1]
            structural_bytes+=lane._structural_bytes
            stage='V'
        elif type(lane) is ReadyStage:
            ReadyStage.verify(lane); stage=lane.stage
        else: raise ContinuationHeld('exact ready/raster/closed-terminal lane required')
        info=packer._bank_info(owner.memory,config,limits.max_input_tensor_bytes-input_bytes)
        infos.append(info); input_bytes+=info['bytes']
        if batch._cache_source is not None:
            expected=batch._expectations[row]
            if (info['source']!=expected.memory_source_sha256 or info['context']!=expected.context_sha256
                    or info['component']!=expected.component_sha256 or info['role']!=expected.role):
                raise ContinuationHeld('actual owner differs from independent cached source/context/component/role')
        if len(lane._queries)>limits.max_queries_per_record:
            raise ContinuationHeld('whole row query allowance exceeded before native work')
        total_queries+=len(lane._queries); total_prefixes+=len(lane._prefixes)
        prefix_bytes+=_plain_bound([_literal_event(p) for p in lane._prefixes],
            limits.max_prefix_json_bytes,owner._limits)
        output_bytes+=2*lane._output_bytes
        collection_bytes+=_plain_bound(lane._body(),owner._limits.max_pending_payload_bytes,owner._limits)
        if type(lane) is RasterReady and lane._queries:
            collection_bytes+=raster_limits.max_raster_payload_bytes
        # Empty V rows stay present but need neither observation nor a V group.
        if stage!='V' or lane._queries: groups.setdefault(stage,[]).append(row)
    if len(groups)>limits.max_groups:
        raise ContinuationHeld('whole actual stage group count exceeds bound before native work')
    signatures={(v['role'],v['component'],v['depth'],v['width'],v['device'],v['dtype']) for v in infos}
    if len(signatures)!=1: raise ContinuationHeld('one exact own-role/component/tensor batch required')
    packed=sum(len(indices)*max(infos[i]['tokens'] for i in indices)*
        (infos[indices[0]]['depth']*infos[indices[0]]['width']*infos[indices[0]]['element_bytes']+1)
        for indices in groups.values())
    if (total_queries>limits.max_total_queries or total_prefixes>limits.max_prefix_events
            or prefix_bytes>limits.max_prefix_json_bytes or input_bytes>limits.max_input_tensor_bytes
            or output_bytes>limits.max_output_tensor_bytes or packed>limits.max_packed_tensor_bytes):
        raise ContinuationHeld('whole query/prefix/input/output/padded budget exceeded before native work')
    if any(type(lane) is RasterReady for lane in lanes):
        RasterLimits.checked(raster_limits)
        if (native_calls>raster_limits.max_observations_per_collection
                or source_pixels>raster_limits.max_total_source_pixels
                or structural_bytes>raster_limits.max_structural_payload_bytes
                or collection_bytes>raster_limits.max_collection_payload_bytes):
            raise ContinuationHeld('complete native call/source/structure bound exceeded before pixels')
    return {'queries':total_queries,'prefixes':total_prefixes,'prefix_bytes':prefix_bytes,
        'input_bytes':input_bytes,'owned_and_readback_output_bytes':output_bytes,
        'packed_bytes':packed,'native_observations':native_calls,'source_pixels':source_pixels,
        'structural_payload_bytes':structural_bytes,'collection_payload_upper_bound':collection_bytes}


class RasterReady:
    """Unfinished real V boundary. Only the owning engine can issue one."""
    def __init__(self,owner,prefix,structural,queries,renderer_sha256,*,_construct=None):
        if _construct is not _TOKEN: raise ContinuationHeld('owning native boundary required')
        if owner._raster_limits is None: raise ContinuationHeld('explicit native scope absent')
        RasterLimits.checked(owner._raster_limits)
        self._output_bytes=_ready_domain(owner,'V',queries,prefix)
        _plain_bound({'queries':[_literal_event(q) for q in queries],
            'prefixes':[_literal_event(p) for p in prefix],'structural_program':structural},
            owner._limits.max_pending_payload_bytes,owner._limits)
        self._structural_bytes=_plain_bound(structural,
            owner._raster_limits.max_structural_payload_bytes,owner._limits)
        if type(structural) is not list or any(type(c) is not dict or c.get('op') not in ('mask','warp') for c in structural):
            raise ContinuationHeld('actual S/T/G-only structural program required')
        if renderer_sha256!=digest(owner._renderer.identity):
            raise ContinuationHeld('boundary renderer differs from actual owning renderer')
        self._owner=owner; self.stage='V'; self._queries=copy.deepcopy(queries)
        self._prefixes=copy.deepcopy(prefix); self._structural=copy.deepcopy(structural)
        self._structural_sha=digest(structural); self._renderer_sha=renderer_sha256
        self._lock=_LOCK_FACTORY(); self._state='fresh'; self._reservation=None
        self._inner=None; self._inner_id=id(None); self._permission=None; self._permission_id=id(None)
        self._sha=digest(self._body()); self._receiver=(id(self),id(owner),id(self._lock))

    def _body(self):
        return {'stage':'V','queries':[_literal_event(q) for q in self._queries],
            'prefixes':[_literal_event(p) for p in self._prefixes],
            'structural_program':self._structural,'structural_program_sha256':self._structural_sha,
            'renderer_sha256':self._renderer_sha,'output_bytes':self._output_bytes,
            'structural_payload_bytes':self._structural_bytes}

    def verify(self):
        module_verify()
        if (type(self) is not RasterReady or _shadow(self) or self.stage!='V' or type(self._lock) is not _LOCK_TYPE
                or self._receiver!=(id(self),id(self._owner),id(self._lock))
                or self._sha!=digest(self._body()) or self._structural_sha!=digest(self._structural)
                or self._state not in ('fresh','reserved') or id(self._inner)!=self._inner_id
                or id(self._permission)!=self._permission_id):
            raise ContinuationHeld('native boundary request changed, injected or consumed')
        owner=self._owner; JointAttempt._verify(owner)
        if owner._raster_limits is None: raise ContinuationHeld('explicit native scope absent')
        RasterLimits.checked(owner._raster_limits)
        if owner._status!='ready' or (owner._pending is not self and owner._pending is not self._inner):
            raise ContinuationHeld('native boundary lost its exact pending owning stack')
        if self._inner is not None:
            ReadyStage.verify(self._inner)
            if self._inner.stage!='V' or self._inner._reservation!=self._reservation:
                raise ContinuationHeld('native boundary inner V reservation changed')

    def reserve(self,batch_sha256,row):
        with self._owner._lock:
            if self._owner._advancing or self._owner._status!='ready' or self._owner._pending is not self:
                raise AlreadyReserved('native owner busy or no longer pending')
            with self._lock:
                if self._state!='fresh': raise AlreadyReserved('native boundary already reserved')
                self._state='reserved'; self._reservation=(batch_sha256,row)
        try: RasterReady.verify(self)
        except BaseException:
            RasterReady.fail(self,batch_sha256,row); JointAttempt.close(self._owner); raise

    def fail(self,batch_sha256,row):
        with self._owner._lock:
            with self._lock:
                if self._reservation!=(batch_sha256,row): raise ContinuationHeld('native failure does not own reservation')
                self._state='held'
                if self._inner is not None: self._inner._state='held'


class VStageWork:
    """Closed view of actual post-raster V work; no caller-injected rasters."""
    def __init__(self,ticket,*,_construct=None):
        if _construct is not _TOKEN or type(ticket) is not ReadyStage or ticket.stage!='V':
            raise ContinuationHeld('owning actual V ticket required')
        self._ticket=ticket; self._receiver=(id(self),id(ticket),id(ticket._owner))
        self._sha=digest(ticket._body())

    def verify(self):
        module_verify()
        if (type(self) is not VStageWork or _shadow(self)
                or self._receiver!=(id(self),id(self._ticket),id(self._ticket._owner))
                or self._ticket.stage!='V' or self._sha!=digest(self._ticket._body())):
            raise ContinuationHeld('actual V work owner/receipt changed')
        ReadyStage.verify(self._ticket)

    @property
    def pair_id(self): VStageWork.verify(self); return self._ticket._owner.pair_id
    @property
    def original_program_sha256(self): VStageWork.verify(self); return self._ticket._owner.original_program_sha256
    @property
    def stage(self): VStageWork.verify(self); return 'V'
    @property
    def queries(self): VStageWork.verify(self); return self._ticket._queries
    @property
    def prefixes(self): VStageWork.verify(self); return self._ticket._prefixes
    @property
    def memory(self): VStageWork.verify(self); return self._ticket._owner.memory
    @property
    def expected_source_sha256(self): VStageWork.verify(self); return self._ticket._owner.memory.source_sha256[0]
    @property
    def expected_context_sha256(self): VStageWork.verify(self); return self._ticket._owner.memory.context_sha256
    @property
    def status(self): VStageWork.verify(self); return 'ready'
    @property
    def reason(self): VStageWork.verify(self); return None
    @property
    def raster_value(self): VStageWork.verify(self); return self._ticket._raster
    @property
    def structural_program_sha256(self): VStageWork.verify(self); return self._ticket._structural_sha
    @property
    def generated_origin(self): VStageWork.verify(self); return packer._generated_api()[3](self._ticket._owner)


def _lane_receipt(lane):
    if type(lane) is terminal.TerminalSlot:
        return {'kind':'terminal','metadata_sha256':digest(terminal.TerminalSlot.metadata(lane))}
    if type(lane) in (ReadyStage,RasterReady):
        return {'kind':'raster' if type(lane) is RasterReady else 'ready','request_sha256':lane._sha}
    raise ContinuationHeld('exact owning lane receipt required')


class PreparedCollection:
    """One reserved, fully observed collection; only core execution constructs it."""
    def __init__(self,batch,lanes,works,config,limits,counts,*,raster_limits,_construct=None):
        if _construct is not _TOKEN: raise ContinuationHeld('owning all-row preparation required')
        if type(raster_limits) is not RasterLimits or _shadow(raster_limits):
            raise ContinuationHeld('exact immutable caller native scope required')
        RasterLimits.checked(raster_limits)
        self._raster_limits=raster_limits; self._raster_limits_id=id(raster_limits)
        self._raster_limits_sha=digest(asdict(raster_limits))
        self._batch=batch; self._lanes=lanes; self._works=works
        self._config=config; self._limits=limits; self._counts=copy.deepcopy(counts)
        self._lock=_LOCK_FACTORY(); self._state='fresh'; self._claimed=False
        self._receiver=(id(self),id(batch),id(lanes),id(works),id(config),id(limits),id(self._lock))
        self._sha=digest(self._body())
        PreparedCollection.verify(self,batch,config,limits)

    def _body(self):
        return {'batch':self._batch._sha,'config_sha256':digest(self._config.to_dict()),
            'limits':asdict(self._limits),'raster_limits':asdict(self._raster_limits),
            'raster_limits_identity':self._raster_limits_id,'counts':self._counts,
            'lanes':[(id(lane),_lane_receipt(lane)) for lane in self._lanes],
            'work':[(id(work),work._sha if type(work) is VStageWork else
                digest(packer._work_meta(work))) for work in self._works]}

    def verify(self,batch,config,limits):
        module_verify()
        if (type(self) is not PreparedCollection or _shadow(self)
                or self._state not in ('fresh','claimed') or self._claimed!=(self._state=='claimed')
                or type(self._lock) is not _LOCK_TYPE
                or self._receiver!=(id(self),id(self._batch),id(self._lanes),id(self._works),id(self._config),id(self._limits),id(self._lock))
                or batch is not self._batch or config is not self._config or limits is not self._limits
                or type(self._raster_limits) is not RasterLimits or _shadow(self._raster_limits)
                or id(self._raster_limits)!=self._raster_limits_id or self._raster_limits_sha!=digest(asdict(self._raster_limits))
                or self._sha!=digest(self._body())):
            raise ContinuationHeld('closed observed collection changed, injected or consumed')
        batch.verify(); limits.checked(); RasterLimits.checked(self._raster_limits)
        for row,(lane,work) in enumerate(zip(self._lanes,self._works)):
            if type(lane) is RasterReady:
                RasterReady.verify(lane)
                if lane._owner._raster_limits is not self._raster_limits:
                    raise ContinuationHeld('collection native scope differs from actual owning request')
            elif type(lane) is ReadyStage: ReadyStage.verify(lane)
            else: terminal.validate_terminal_slot(lane,batch,row,config,limits.max_input_tensor_bytes)
            if lane._state!='reserved' or lane._reservation!=(batch._sha,row):
                raise ContinuationHeld('collection lane no longer owns actual reserved physical row')
            if type(work) is VStageWork: VStageWork.verify(work)

    @property
    def works(self):
        PreparedCollection.verify(self,self._batch,self._config,self._limits)
        return self._works

    @property
    def raster_limits(self):
        PreparedCollection.verify(self,self._batch,self._config,self._limits)
        return self._raster_limits

    def claim(self):
        with self._lock:
            if self._claimed or self._state!='fresh': raise AlreadyReserved('observed collection already claimed or permanently closed')
            self._claimed=True; self._state='claimed'
        try: PreparedCollection.verify(self,self._batch,self._config,self._limits)
        except BaseException:
            self._state='held'; raise

    def close(self):
        with self._lock: self._state='closed'


class ReadyStage:
    """One owning-stack request, reserved by exactly one whole physical batch."""
    def __init__(self, owner, stage, queries, prefixes, output_bytes, *, raster_value=None, structural_program_sha256=None, _construct=None):
        if _construct is not _TOKEN: raise ContinuationHeld('only owning stack may publish ready work')
        self._owner = owner; self.stage = stage
        self._raster = raster_value; self._structural_sha = structural_program_sha256
        self._raster_info = None
        if stage == 'V':
            if owner._raster_limits is None or owner._native_request is None:
                raise ContinuationHeld('actual owning native boundary required before V')
            if queries:
                self._raster_info = _raster_info(owner,raster_value,structural_program_sha256)
                if structural_program_sha256 != owner._native_request._structural_sha:
                    raise ContinuationHeld('actual V raster differs from committed G request')
            elif raster_value is not None or structural_program_sha256 is not None:
                raise ContinuationHeld('empty V row must skip actual raster work')
        elif raster_value is not None or structural_program_sha256 is not None:
            raise ContinuationHeld('S/T/G cannot receive raster observations')
        self._origin = owner._native_request if stage == 'V' else None
        self._origin_id = id(self._origin); self._raster_id = id(raster_value)
        self._queries = copy.deepcopy(queries); self._prefixes = copy.deepcopy(prefixes)
        self._output_bytes = output_bytes; self._lock = _LOCK_FACTORY()
        self._state = 'fresh'; self._reservation = None
        self._delivery = None; self._delivery_id = id(None)
        self._sha = digest(self._body()); self._receiver = (id(self), id(owner), id(owner.memory), id(owner.decoder), id(self._lock))

    def _body(self):
        return {'stage': self.stage, 'queries': [_literal_event(q) for q in self._queries],
            'prefixes': [_literal_event(p) for p in self._prefixes], 'output_bytes': self._output_bytes,
            'raster':self._raster_info,'structural_program_sha256':self._structural_sha,
            'raster_identity':self._raster_id,'native_request_identity':self._origin_id}

    def verify(self):
        module_verify()
        if (type(self) is not ReadyStage or _shadow(self) or type(self._lock) is not _LOCK_TYPE
                or self._state not in ('fresh', 'reserved', 'delivered')
                or self._sha != digest(self._body()) or id(self._raster)!=self._raster_id
                or id(self._origin)!=self._origin_id
                or self.stage=='V' and self._queries and self._raster_info!=_raster_info(self._owner,self._raster,self._structural_sha)
                or id(self._delivery) != self._delivery_id
                or self._state in ('fresh','reserved') and self._delivery is not None
                or self._state == 'delivered' and (type(self._delivery) is not StageDelivery or self._delivery._ticket is not self)
                or self._receiver != (id(self), id(self._owner), id(self._owner.memory), id(self._owner.decoder), id(self._lock))):
            raise ContinuationHeld('ready stage changed, closed or consumed')
        JointAttempt._verify(self._owner)
        if self._owner._pending is not self or self._owner._status != 'ready':
            raise ContinuationHeld('ready stage no longer belongs to the pending owning stack')

    def work(self):
        ReadyStage.verify(self); owner = self._owner
        if self.stage=='V': return VStageWork(self,_construct=_TOKEN)
        return StageWork(owner.pair_id, owner.original_program_sha256, self.stage,
            copy.deepcopy(self._queries), copy.deepcopy(self._prefixes), owner.memory,
            owner.memory.source_sha256[0], owner.memory.context_sha256,
            generated_origin=packer._generated_api()[3](owner))

    def reserve(self, batch_sha256, row):
        owner = self._owner
        # All stage transitions that compete with owner advance/close acquire
        # owner then ticket. No guard/hash/callback occurs under either lock.
        with owner._lock:
            if owner._advancing or owner._status != 'ready' or owner._pending is not self:
                raise AlreadyReserved('owning attempt is busy or no longer pending')
            with self._lock:
                if self._state != 'fresh': raise AlreadyReserved('ready stage already reserved')
                self._state = 'reserved'; self._reservation = (batch_sha256, row)
        try: ReadyStage.verify(self)
        except BaseException:
            ReadyStage.fail(self, batch_sha256, row); JointAttempt.close(self._owner); raise

    def fail(self, batch_sha256, row):
        with self._owner._lock:
            with self._lock:
                if self._reservation != (batch_sha256, row): raise ContinuationHeld('failure does not own stage reservation')
                self._state = 'held'


class StageDelivery:
    """No arbitrary raw injection: only the guarded owning packer creates this."""
    def __init__(self, ticket, raws, receipt, *, _construct=None):
        if _construct is not _TOKEN: raise ContinuationHeld('closed actual batch readback required')
        owner = ticket._owner; limits = owner._limits
        ReadyStage.verify(ticket)
        row = ticket._reservation[1] if type(ticket._reservation) is tuple else None
        if (ticket._state != 'reserved' or type(row) is not int
                or receipt.get('batch_sha256') != ticket._reservation[0]
                or receipt.get('decoder_sha256') != owner._fingerprint
                or receipt.get('pair_ids',())[row] != owner.pair_id
                or receipt.get('event_paths',())[row] != [query.event_path(ticket.stage) for query in ticket._queries]):
            raise ContinuationHeld('delivery must match exact reserved batch/row/query and decoder receipt')
        _plain_bound(receipt, limits.max_pending_payload_bytes, limits)
        packer._validate_outputs(owner.decoder.config, (ticket._queries,), (raws,), owner.decoder.query_head.weight)
        if sum(raw.numel()*raw.element_size() for raw in raws) != ticket._output_bytes:
            raise ContinuationHeld('complete actual output byte accounting differs')
        self._ticket = ticket; self._raws = raws; self._receipt = copy.deepcopy(receipt)
        self._sha = digest(self._receipt); self._seals = tuple(_tensor_state(raw) for raw in raws)
        self._lock = _LOCK_FACTORY(); self._state = 'fresh'
        self._receiver = (id(self), id(ticket), id(owner), id(self._lock))

    def verify(self, ticket):
        module_verify(); ReadyStage.verify(ticket)
        if (type(self) is not StageDelivery or _shadow(self) or type(self._lock) is not _LOCK_TYPE
                or self._state != 'fresh' or self._ticket is not ticket
                or self._receiver != (id(self), id(ticket), id(ticket._owner), id(self._lock))
                or digest(self._receipt) != self._sha
                or tuple(_tensor_state(raw) for raw in self._raws) != self._seals):
            raise ContinuationHeld('delivery changed, injected, wrong-owner or consumed')


class BoundaryHold:
    """Infrastructure hold before V/raster; this is not a closed policy trace."""
    def __init__(self, owner, prefix, trace, *, _construct=None):
        if _construct is not _TOKEN: raise ContinuationHeld('only owning pre-V boundary may publish hold')
        limits = owner._limits
        plain = {'prefix': [_literal_event(value) for value in prefix], 'steps': trace._steps}
        _plain_bound(plain, limits.max_terminal_payload_bytes, limits)
        if owner.decoder.query_head.weight.element_size()*2 > limits.max_terminal_tensor_bytes:
            raise ContinuationHeld('partial score and single readback exceed explicit bound')
        self._prefix = copy.deepcopy(prefix); self._steps = copy.deepcopy(trace._steps)
        self._partial = trace._zero+sum((value for _, value, _ in trace._terms), trace._zero)
        self._seal = _tensor_state(self._partial); self._sha = digest(plain)
        self._lock = _LOCK_FACTORY(); self._read = False
        self.reason = 'V/native-raster continuation explicitly held'

    def snapshot(self):
        module_verify()
        with self._lock:
            if self._read: raise AlreadyReserved('pre-V hold readback already consumed')
            self._read = True
        plain = {'prefix': [_literal_event(value) for value in self._prefix], 'steps': self._steps}
        if self._sha != digest(plain) or self._seal != _tensor_state(self._partial):
            raise ContinuationHeld('pre-V hold changed')
        result = {'reason': self.reason, 'prefix': copy.deepcopy(self._prefix), 'steps': copy.deepcopy(self._steps),
            'partial_log_prob': self._partial.clone(), 'complete_policy_trace': False,
            'training_admitted': False, 'raster_calls': 0}
        self._partial = None; self._prefix = (); self._steps = ()
        return result

    def close(self):
        with self._lock:
            self._read = True; self._partial = None; self._prefix = (); self._steps = ()


class JointAttempt:
    """One source-bound native stack; independent attempts can share a forward."""
    def __init__(self, pair_id, original_program_sha256, decoder, memory, renderer, source_rgb, schema, *,
                 limits, numerical_profile, max_stage_queries, max_prefix_events, max_fingerprint_bytes,
                 teacher_calls=None, generator=None, replay=None, _numeric_profile=None, raster_limits=None, decoder_identity_limits=None, _generated_origin=None):
        module_verify()
        if type(limits) is not ContinuationLimits: raise ContinuationHeld('exact caller-explicit continuation limits required')
        limits.checked()
        if _generated_origin is None:require_sha(original_program_sha256,'complete original program')
        else:
            api=packer._generated_api()
            if type(_generated_origin) is not api[1] or original_program_sha256 is not None or teacher_calls is not None:
                raise ContinuationHeld('explicit original-free generated origin factory required')
            api[1].verify_constructor(_generated_origin,pair_id,memory)
            generated=api[1].receipt(_generated_origin)
            if generated['pair_id']!=pair_id or _generated_origin._memory is not memory or raster_limits is None:
                raise ContinuationHeld('generated source/request/own bank and native reservation route required')
        if decoder_identity_limits is not None:
            fixed,methods=_identity_api()
            if type(decoder_identity_limits) is not fixed[1]:
                raise ContinuationHeld('exact explicit opt-in decoder IdentityLimits required')
            methods[4](decoder_identity_limits)
            if (decoder_identity_limits.deadline_unix>limits.deadline_unix
                    or decoder_identity_limits.max_tensor_bytes>max_fingerprint_bytes
                    or decoder_identity_limits.max_state_dict_bytes>max_fingerprint_bytes):
                raise ContinuationHeld('identity scope cannot extend owning time/model byte ceilings')

        if raster_limits is not None:
            if type(raster_limits) is not RasterLimits or _shadow(raster_limits): raise ContinuationHeld('exact explicit raster limits required')
            RasterLimits.checked(raster_limits)
            if raster_limits.deadline_unix>limits.deadline_unix:
                raise ContinuationHeld('native scope cannot extend owning attempt deadline')
        if (type(pair_id) is not str or not pair_id or len(pair_id) > limits.max_pending_payload_bytes
                or type(decoder) is not SharedDecoder or type(memory) is not MemoryBank
                or type(source_rgb) is not np.ndarray or source_rgb.dtype != np.float32
                or source_rgb.ndim != 3 or source_rgb.shape[-1] != 3 or min(source_rgb.shape[:2]) <= 0
                or source_rgb.nbytes > limits.max_source_bytes
                or type(schema) is not dict or sum(value is not None for value in (teacher_calls, generator, replay)) != 1
                or type(numerical_profile) is not DecoderNumericalProfile
                or generator is not None and type(generator) is not torch.Generator
                or any(type(value) is not int or value <= 0 for value in (max_stage_queries, max_prefix_events, max_fingerprint_bytes))
                or max_stage_queries > limits.max_queries or max_prefix_events > limits.max_prefix_events
                or max_fingerprint_bytes > limits.max_fingerprint_bytes):
            raise ContinuationHeld('exact bounded one-source one-mode attempt inputs required')
        _plain_bound(schema, limits.max_schema_bytes, limits)
        _plain_bound(teacher_calls, limits.max_teacher_bytes, limits)
        _plain_bound(replay, limits.max_teacher_bytes, limits)
        if teacher_calls is not None and digest(teacher_calls) != original_program_sha256:
            raise ContinuationHeld('complete teacher differs from original program receipt')
        if decoder_identity_limits is not None:
            _config_purity_guard(decoder, decoder.config)
        packer._decoder_guard(decoder, decoder.config)
        info = packer._bank_info(memory, decoder.config, limits.max_memory_tensor_bytes)
        if not np.isfinite(source_rgb).all() or info['source'] != pixel_sha256(source_rgb) or info['role'] != decoder.role:
            raise ContinuationHeld('exact finite own-role source memory required')
        # No detach/copy of the visible source memory graph. Borrowed inputs stay
        # byte/identity/receiver sealed for the entire pending lifetime.
        self.pair_id = pair_id; self.original_program_sha256 = original_program_sha256
        self._generated_origin = _generated_origin
        self.decoder = decoder; self.memory = memory; self._renderer = renderer
        self._source = source_rgb; self._schema = schema; self._limits = limits
        self._raster_limits = raster_limits; self._raster_limits_id = id(raster_limits)
        self._raster_limits_sha = None if raster_limits is None else digest(asdict(raster_limits))
        self._native_request = None; self._native_request_id = id(None)
        self._native_budget=None; self._native_budget_id=id(None)
        self._options = {'numerical_profile': numerical_profile, 'max_stage_queries': max_stage_queries,
            'max_prefix_events': max_prefix_events, 'max_fingerprint_bytes': max_fingerprint_bytes,
            'teacher_calls': teacher_calls, 'generator': generator, 'replay': replay, '_numeric_profile': _numeric_profile}
        self._code = _code(); self._engine_functions = (_engine()._joint_editor_steps, _engine().run_joint_editor)
        self._options_seal = _option_state(self._options)
        self._memory = packer._bank_seal(memory); self._source_sha = pixel_sha256(source_rgb)
        self._schema_sha = digest(schema); self._teacher_sha = digest(teacher_calls); self._replay_sha = digest(replay)
        self._limits_sha = digest(asdict(limits))
        self._decoder_identity_limits=decoder_identity_limits; self._decoder_identity_limits_id=id(decoder_identity_limits)
        self._decoder_identity=None; self._decoder_identity_id=id(None); self._decoder_identity_close_receipt=None
        if decoder_identity_limits is None:
            self._fingerprint=decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
            self._model=_model_state(decoder,max_fingerprint_bytes)
        else:
            fixed,methods=_identity_api()
            self._decoder_identity=fixed[0](decoder,limits=decoder_identity_limits)
            self._decoder_identity_id=id(self._decoder_identity)
            self._fingerprint=methods[3](self._decoder_identity); self._model=None
        self._renderer_sha = digest([renderer.identity, renderer.qualification_identity])
        self._profile_identity = _profile_binding(_numeric_profile,schema)
        self._numerical_identity = numerical_profile.verify()
        self._generator = generator; self._rng = self._rng_state()
        self._status = 'new'; self._pending = None; self._result = None; self._terminal_seal = None
        self._retained_bytes = 0; self._in_step = False; self._lock = _LOCK_FACTORY(); self._advancing = False
        self._active_thread = None
        self._terminal_issue_lock = _LOCK_FACTORY(); self._terminal_issue_lock_id = id(self._terminal_issue_lock)
        self._terminal_slot_current = None; self._terminal_slot_current_id = id(None); self._terminal_issue_ordinal = 0
        self._receiver = (id(self), id(decoder), id(memory), id(renderer), id(source_rgb), id(schema), id(limits), id(self._lock))
        self._iterator = _engine()._joint_editor_steps(decoder, memory, renderer, source_rgb, schema,
            _continuation=self, **self._options)
        self._stack_seal = (id(self._iterator),self._iterator.gi_code)

    @staticmethod
    def from_generated(origin,decoder,memory,renderer,source_rgb,schema,*,generator=None,**options):
        """New truthful request route; legacy SFT constructor stays SHA-required."""
        module_verify();api=packer._generated_api()
        if (type(origin) is not api[1] or type(source_rgb) is not np.ndarray or source_rgb.ndim!=3
                or any(k in options for k in ('teacher_calls','replay','_generated_origin'))):
            raise ContinuationHeld('closed generated observation and own sampled/reference mode required')
        body=api[1].receipt(origin)
        mode=api[1].prepare_owner(origin,memory,source_rgb.shape[0]*source_rgb.shape[1],generator)
        try:
            owner=JointAttempt(body['pair_id'],None,decoder,memory,renderer,source_rgb,schema,
                _generated_origin=origin,**mode,**options)
            api[1].bind_owner(origin,owner)
            return owner
        except BaseException:
            api[1].hold(origin);raise

    def _rng_state(self):
        return None if self._generator is None else _tensor_state(self._generator.get_state())[-1]

    def _verify(self, *, check_rng=True):
        module_verify(); self._limits.checked()
        packer._generated_api()[3](self)  # Exact origin before a cached verifier may return.
        cache_api = packer._DECODER_FUNCTIONS['_identity_api'](self.decoder)
        if cache_api[3](self, check_rng): return
        if (type(self) is not JointAttempt or _shadow(self) or type(self._lock) is not _LOCK_TYPE
                or self._status not in ('new', 'running', 'ready', 'complete', 'boundary')
                or type(self._terminal_issue_lock) is not _LOCK_TYPE or id(self._terminal_issue_lock) != self._terminal_issue_lock_id
                or id(self._terminal_slot_current) != self._terminal_slot_current_id
                or type(self._terminal_issue_ordinal) is not int or self._terminal_issue_ordinal < 0
                or self._receiver != (id(self), id(self.decoder), id(self.memory), id(self._renderer), id(self._source), id(self._schema), id(self._limits), id(self._lock))
                or self._limits_sha != digest(asdict(self._limits)) or self._code != _code()
                or self._raster_limits is not None and (type(self._raster_limits) is not RasterLimits or _shadow(self._raster_limits))
                or id(self._raster_limits)!=self._raster_limits_id or id(self._native_request)!=self._native_request_id
                or id(self._native_budget)!=self._native_budget_id
                or (None if self._raster_limits is None else digest(asdict(self._raster_limits)))!=self._raster_limits_sha
                or self._engine_functions != (_engine()._joint_editor_steps, _engine().run_joint_editor)
                or self._memory != packer._bank_seal(self.memory)
                or self._source_sha != pixel_sha256(self._source) or self._schema_sha != digest(self._schema)
                or self._teacher_sha != digest(self._options['teacher_calls']) or self._replay_sha != digest(self._options['replay'])
                or self._options_seal != _option_state(self._options) or self._generator is not self._options['generator']
                or not _identity_matches(self)
                or self._renderer_sha != digest([self._renderer.identity, self._renderer.qualification_identity])
                or self._numerical_identity != self._options['numerical_profile'].verify()
                or _profile_binding(self._options['_numeric_profile'],self._schema) != self._profile_identity
                or check_rng and self._rng != JointAttempt._rng_state(self)):
            raise ContinuationHeld('owning source/memory/model/receiver/schema/teacher/RNG binding changed')
        if self._raster_limits is not None:
            if type(self._raster_limits) is not RasterLimits or _shadow(self._raster_limits):
                raise ContinuationHeld('native scope receiver changed')
            RasterLimits.checked(self._raster_limits)
        if self._native_budget is not None:
            fixed,_=_native_api()
            if type(self._native_budget) is not fixed[0]:
                raise ContinuationHeld('native authority receiver changed')
        if self._decoder_identity is None:
            packer._decoder_guard(self.decoder, self.decoder.config)
        else:
            _same_config_decoder_guard(self.decoder, self.decoder.config)
        cache_api[4](self)

    def _active_stack(self):
        if (not self._in_step or not self._advancing or self._status != 'running'
                or self._active_thread != threading.get_ident() or type(self._iterator) is not types.GeneratorType
                or not self._iterator.gi_running or self._stack_seal != (id(self._iterator),self._iterator.gi_code)):
            raise ContinuationHeld('callback must execute inside the exact live owning generator on its advancing thread')

    def _engine_entry(self, decoder, memory, renderer, source, schema, **options):
        JointAttempt._verify(self, check_rng=False)
        JointAttempt._active_stack(self)
        if (any(left is not right for left, right in ((decoder,self.decoder),(memory,self.memory),
                    (renderer,self._renderer),(source,self._source),(schema,self._schema)))
                or set(options) != set(self._options)
                or any(options[key] is not value and options[key] != value for key,value in self._options.items())):
            raise ContinuationHeld('private engine entry must belong to the active exact owning stack')

    def _engine_ready(self, stage, queries, prefix, *, raster_value=None, structural_program_sha256=None):
        JointAttempt._verify(self,check_rng=False); JointAttempt._active_stack(self)
        if self._pending is not None:
            raise ContinuationHeld('one pending actual query bundle per owning stack')
        output=_ready_domain(self,stage,queries,prefix)
        self._rng=JointAttempt._rng_state(self)
        return ReadyStage(self,stage,queries,prefix,output,raster_value=raster_value,
            structural_program_sha256=structural_program_sha256,_construct=_TOKEN)

    def _engine_accept(self, ticket, delivery):
        JointAttempt._active_stack(self)
        if type(ticket) is RasterReady:
            JointAttempt._verify(self)
            fixed,methods=_native_api()
            if (ticket is not self._pending or ticket._state!='reserved'
                    or type(delivery) is not fixed[2] or ticket._permission is not delivery):
                raise ContinuationHeld('one exact durably reserved native row permission required')
            methods[6](delivery,self,ticket)  # NativePermission.verify
            methods[7](delivery,self,ticket)  # arm only; actual native invocation charges once
            self._native_request=ticket; self._native_request_id=id(ticket)
            self._pending=None
            return None
        if (not self._in_step or not self._advancing or self._status != 'running'
                or ticket is not self._pending or type(delivery) is not StageDelivery):
            raise ContinuationHeld('one exact pending guarded delivery required')
        # Owner is temporarily running; verify all seals without ReadyStage's
        # public ready-state requirement, then atomically consume both objects.
        JointAttempt._verify(self)
        if ticket._state != 'delivered' or delivery._ticket is not ticket or ticket._delivery is not delivery:
            raise ContinuationHeld('delivery does not own delivered request')
        with delivery._lock:
            if delivery._state != 'fresh': raise AlreadyReserved('delivery already consumed')
            delivery._state = 'consuming'
        if (delivery._sha != digest(delivery._receipt) or delivery._seals != tuple(_tensor_state(raw) for raw in delivery._raws)
                or ticket._sha != digest(ticket._body()) or type(delivery) is not StageDelivery
                or _shadow(delivery) or delivery._receiver != (id(delivery),id(ticket),id(self),id(delivery._lock))):
            delivery._state = 'held'; raise ContinuationHeld('actual delivery integrity changed')
        packer._validate_outputs(self.decoder.config,(ticket._queries,),(delivery._raws,),self.decoder.query_head.weight)
        self._retained_bytes += ticket._output_bytes
        raws = delivery._raws
        ticket._state = 'consumed'; ticket._delivery = None; ticket._delivery_id = id(None)
        delivery._state = 'consumed'; delivery._raws = (); delivery._seals = (); delivery._receipt = None
        self._pending = None
        if ticket.stage=='V': self._native_request=None; self._native_request_id=id(None)
        return raws

    def _engine_boundary(self, prefix, trace, *, structural_program, queries, expected_renderer_sha256):
        JointAttempt._verify(self,check_rng=False); JointAttempt._active_stack(self)
        if self._pending is not None: raise ContinuationHeld('only completed actual G may request native observation')
        self._rng=JointAttempt._rng_state(self)
        if self._raster_limits is None:
            return BoundaryHold(self,prefix,trace,_construct=_TOKEN)
        return RasterReady(self,prefix,structural_program,queries,expected_renderer_sha256,_construct=_TOKEN)

    def _step(self,value,*,first):
        """Single owning generator drive shared by public and native resumes."""
        JointAttempt._verify(self)
        if first and value is not None: raise ContinuationHeld('new attempt accepts no external delivery')
        if not first:
            if type(self._pending) is RasterReady:
                fixed,methods=_native_api()
                if type(value) is not fixed[2]: raise ContinuationHeld('exact native permission required')
                methods[6](value,self,self._pending)
            else:
                if type(value) is not StageDelivery: raise ContinuationHeld('arbitrary tensor injection forbidden')
                StageDelivery.verify(value,self._pending)
        self._status='running'; self._in_step=True
        try:
            item=next(self._iterator) if first else self._iterator.send(value)
        except StopIteration as done:
            JointAttempt._verify(self,check_rng=False); self._rng=JointAttempt._rng_state(self)
            _result_bound(done.value,self._limits); self._terminal_seal=_terminal_result_state(done.value)
            self._result=done.value; self._pending=None; self._status='complete'; self._iterator=None
            self._native_request=None; self._native_request_id=id(None)
            return done.value
        finally: self._in_step=False
        self._rng=JointAttempt._rng_state(self)
        if type(item) in (ReadyStage,RasterReady): self._pending=item; self._status='ready'
        elif type(item) is BoundaryHold:
            self._iterator.close(); self._iterator=None; self._pending=None; self._status='boundary'
        else: raise ContinuationHeld('unknown owning continuation publication')
        return item

    def bind_native_attempt(self,budget):
        fixed,methods=_native_api()
        if type(budget) is not fixed[0]: raise ContinuationHeld('exact closed NativeAttemptBudget required')
        with self._lock:
            if self._advancing: raise AlreadyReserved('owner busy during native authority binding')
            if self._status!='new' or self._native_budget is not None:
                raise ContinuationHeld('native attempt authority binds once before first policy event')
            self._advancing=True
        try:
            JointAttempt._verify(self); methods[0](budget,self)
            self._native_budget=budget; self._native_budget_id=id(budget)
        except BaseException:
            JointAttempt._dispose(self,'held'); raise
        finally:
            with self._lock: self._advancing=False

    def _resume_raster(self,request,permission,collection):
        # The outer native reservation protects the owner until the inner V
        # ticket is reserved, with no public close/advance gap between them.
        with self._lock:
            if self._advancing or self._status!='ready' or self._pending is not request:
                raise AlreadyReserved('native owner is busy or no longer pending')
            if request._state!='reserved': raise ContinuationHeld('owned native reservation required')
            self._advancing=True; self._active_thread=threading.get_ident()
        try:
            packer._DECODER_FUNCTIONS['_identity_api'](self.decoder)[6](self)
            request._permission=permission; request._permission_id=id(permission)
            fixed,methods=_native_api(); methods[6](permission,self,request)
            with methods[3](collection,self,permission):
                item=JointAttempt._step(self,permission,first=False)
                if type(item) is not ReadyStage or item.stage!='V':
                    raise ContinuationHeld('actual native resume must reach the same owning V collection')
                if (item._queries!=request._queries or item._prefixes!=request._prefixes
                        or item._output_bytes!=request._output_bytes):
                    raise ContinuationHeld('actual post-native V collection differs from preflighted addresses')
                with self._lock:
                    with item._lock:
                        if self._pending is not item or self._status!='ready' or item._state!='fresh':
                            raise ContinuationHeld('native inner request changed before reservation')
                        item._state='reserved'; item._reservation=request._reservation
                        request._inner=item; request._inner_id=id(item)
                ReadyStage.verify(item)
            return item
        except BaseException:
            JointAttempt._dispose(self,'held'); raise
        finally:
            with self._lock: self._advancing=False; self._active_thread=None

    def terminal_slot(self):
        from .terminal import make_terminal_slot
        return make_terminal_slot(self)

    def advance(self, delivery=None):
        # Atomic reservation is outside the owned failure path: duplicate
        # callers cannot close a stack already being advanced by the winner.
        with self._lock:
            if self._advancing: raise AlreadyReserved('owning attempt is already advancing')
            if self._status not in ('new', 'ready'): raise ContinuationHeld('owning attempt cannot advance again')
            if self._status == 'ready' and self._pending is not None and self._pending._state == 'reserved':
                raise AlreadyReserved('winning physical stage reservation owns this attempt until delivery')
            self._advancing = True
            self._active_thread = threading.get_ident()
        try:
            packer._DECODER_FUNCTIONS['_identity_api'](self.decoder)[6](self)
            if self._status=='new' and self._raster_limits is not None and self._native_budget is None:
                raise ContinuationHeld('bind closed native authority before first raster-enabled policy event')
            if type(self._pending) is RasterReady:
                raise ContinuationHeld('native boundary resumes only inside the reserved physical collection')
            return JointAttempt._step(self,delivery,first=self._status=='new')
        except BaseException:
            JointAttempt._dispose(self,'held'); raise
        finally:
            with self._lock: self._advancing = False; self._active_thread = None

    def _dispose(self, status):
        # Private per-attempt seal is never reused after closure/failure/update.
        self._decoder_identity=None; self._decoder_identity_id=id(None)
        self._decoder_identity_limits=None; self._decoder_identity_limits_id=id(None)
        iterator = self._iterator; self._iterator = None
        if iterator is not None: iterator.close()
        if self._pending is not None:
            self._pending._state = 'held'
            if type(self._pending) is RasterReady:
                self._pending._queries=(); self._pending._prefixes=(); self._pending._structural=[]
                self._pending._permission=None; self._pending._permission_id=id(None)
                self._pending._inner=None; self._pending._inner_id=id(None)
                delivery=None
            else: delivery = self._pending._delivery
            if delivery is not None:
                delivery._state = 'held'; delivery._raws = (); delivery._seals = (); delivery._receipt = None
            if type(self._pending) is ReadyStage:
                self._pending._delivery = None; self._pending._delivery_id = id(None)
                self._pending._raster=None; self._pending._raster_info=None
            self._pending._queries = (); self._pending._prefixes = ()
        self._pending = None; self._result = None; self._terminal_seal = None; self._status = status
        self._native_request=None; self._native_request_id=id(None); self._raster_limits=None
        self._terminal_slot_current = None; self._terminal_slot_current_id = id(None)
        self._source = None; self._schema = None; self._options = {}; self._generator = None
        self.memory = None; self.decoder = None; self._renderer = None

    def close(self):
        with self._lock:
            if self._advancing: raise AlreadyReserved('cannot close an active winning advance')
            if self._status in ('closed','held'): return
            if self._status == 'ready' and self._pending is not None and self._pending._state == 'reserved':
                raise AlreadyReserved('cannot close an in-flight winning stage reservation')
            if self._status == 'complete' and self._terminal_slot_current is not None and self._terminal_slot_current._state == 'reserved':
                raise AlreadyReserved('cannot close an in-flight stopped-history reservation')
            self._advancing = True
        try:
            try:
                if self.decoder is not None:
                    packer._DECODER_FUNCTIONS['integrity_checkpoint'](self.decoder)
                if self._decoder_identity is not None:
                    fixed,methods=_identity_api()
                    # Refuse replaced receivers/method shadows before final legacy reads.
                    if type(self.decoder) is not SharedDecoder:
                        raise ContinuationHeld('exact owning decoder required before final config read')
                    _config_purity_guard(self.decoder, self.decoder.config)
                    # Still live after complete so carries/output keep byte guards.
                    receipt=methods[2](self._decoder_identity)
                    self._decoder_identity_close_receipt=receipt
            except BaseException:
                JointAttempt._dispose(self,'held'); raise
            JointAttempt._dispose(self,'closed')
        finally:
            with self._lock: self._advancing = False


def execute_lanes(batch, lanes, *, limits, raster_limits=None):
    """All physical rows and budgets pass before native or neural work.

    Default S/T/G behavior stays closed at pre-V. The explicit native route
    requires the installed closed durable-bundle API and actual per-row masks.
    """
    module_verify()
    if (type(batch) is not packer.PhysicalBatch or type(lanes) is not tuple
            or type(limits) is not PreparationLimits or len(lanes)!=len(batch._records) or not lanes):
        raise ContinuationHeld('one exact complete physical batch and explicit bounds required')
    if any(type(lane) not in (ReadyStage,RasterReady,terminal.TerminalSlot) for lane in lanes):
        raise ContinuationHeld('only closed ready/native/real-complete-or-stopped lanes may execute')
    owners=tuple(lane._owner for lane in lanes)
    if len({id(owner) for owner in owners})!=len(owners):
        raise ContinuationHeld('independent owning attempts required')
    decoder=owners[0].decoder; config=decoder.config
    if any(owner.decoder is not decoder for owner in owners):
        raise ContinuationHeld('one exact own-role decoder per physical batch required')
    counts=_collection_preflight(batch,lanes,config,limits,raster_limits)
    native_rows=tuple(lane for lane in lanes if type(lane) is RasterReady)
    native_collection=None; prepared_collection=None; reserved=[]; actual_lanes=list(lanes)
    native_fixed=native_methods=None
    if native_rows:
        # Verify API existence/source BEFORE reserving any owning lane. No
        # mutable current-alias callback is accepted to enable native work.
        native_fixed,native_methods=_native_api()
        for lane in native_rows:
            if type(lane._owner._native_budget) is not native_fixed[0]:
                raise ContinuationHeld('closed per-episode native attempt authority is unbound')
            native_methods[0](lane._owner._native_budget,lane._owner)
    try:
        for row,lane in enumerate(lanes): lane.reserve(batch._sha,row); reserved.append((row,lane))
        if native_rows:
            native_collection=native_fixed[3](batch,lanes,raster_limits=raster_limits)
            if type(native_collection) is not native_fixed[1]:
                raise ContinuationHeld('exact native bundle collection factory required')
            native_methods[1](native_collection)
            for row,lane in enumerate(lanes):
                if type(lane) is RasterReady:
                    permission=native_methods[2](native_collection,lane._owner,lane)
                    actual_lanes[row]=JointAttempt._resume_raster(lane._owner,lane,permission,native_collection)
            native_methods[1](native_collection)
        actual_lanes=tuple(actual_lanes)
        works=tuple(ReadyStage.work(lane) if type(lane) is ReadyStage else lane for lane in actual_lanes)
        if native_rows or any(type(work) is VStageWork for work in works):
            # Bound complete observed metadata BEFORE owned collection copies.
            if type(raster_limits) is not RasterLimits:
                raise ContinuationHeld('explicit collection payload authority required')
            for owner in owners: _plain_bound(counts,raster_limits.max_collection_payload_bytes,owner._limits)
            prepared_collection=PreparedCollection(batch,lanes,works,config,limits,counts,raster_limits=raster_limits,_construct=_TOKEN)
            prepared=packer.prepare_continuation_stage_batch(batch,prepared_collection,config,limits=limits)
        elif batch._generated_source is not None:prepared=packer._prepare_closed_generated_batch(batch,works,actual_lanes,config,limits=limits)
        else: prepared=packer.prepare_stage_batch(batch,works,config,limits=limits)
        actual=prepared.execute(decoder); rows,receipt=actual.readback()
        if type(rows) is not tuple or len(rows)!=len(lanes):
            raise ContinuationHeld('complete actual original-order readback required')
        outputs=[]
        for row,(lane,raws) in enumerate(zip(actual_lanes,rows)):
            if type(lane) is ReadyStage:
                ReadyStage.verify(lane)
                if lane._state!='reserved' or lane._reservation!=(batch._sha,row):
                    raise ContinuationHeld('actual ready reservation changed during physical execution')
                outputs.append(StageDelivery(lane,raws,receipt,_construct=_TOKEN))
            else:
                if type(raws) is not terminal.TerminalReturn:
                    raise ContinuationHeld('exact actual closed-history readback required')
                outputs.append(raws)
        # All expensive work precedes publication. The native ledger finish
        # verifies/settles permits and cancels only unused slots, never attempts.
        for row,lane in enumerate(actual_lanes):
            if type(lane) is terminal.TerminalSlot: lane.validate_consumption(batch._sha,row)
            else: ReadyStage.verify(lane)
        for lane in native_rows: RasterReady.verify(lane)
        if native_collection is not None: native_methods[4](native_collection)
        packer._DECODER_FUNCTIONS['integrity_checkpoint'](decoder)
        module_verify(); terminal_commit=terminal._commit_terminal_locked
        owner_locks=tuple(owner._lock for owner in sorted(owners,key=id))
        all_capabilities=tuple({id(lane):lane for lane in (*lanes,*actual_lanes)}.values())
        lane_locks=tuple(lane._lock for lane in sorted(all_capabilities,key=id)); acquired=[]
        try:
            for lock in (*owner_locks,*lane_locks): lock.acquire(); acquired.append(lock)
            # No hashes, clones, callbacks or native work under these locks.
            for row,(outer,lane) in enumerate(zip(lanes,actual_lanes)):
                if outer._state!='reserved' or outer._reservation!=(batch._sha,row):
                    raise ContinuationHeld('outer physical lane changed before atomic publication')
                if lane._state!='reserved' or lane._reservation!=(batch._sha,row):
                    raise ContinuationHeld('actual physical lane changed before atomic publication')
                if type(lane) is ReadyStage:
                    if lane._owner._advancing or lane._owner._status!='ready' or lane._owner._pending is not lane:
                        raise ContinuationHeld('actual ready owner changed before publication')
                elif (lane._owner._status!='complete' or lane._return_state!='built'
                        or lane._owned_return is None or lane._owned_return._readback_state!='consumed'
                        or lane._owned_return._child is not outputs[row]):
                    raise ContinuationHeld('real terminal readback changed before publication')
            for row,(outer,lane) in enumerate(zip(lanes,actual_lanes)):
                if type(lane) is ReadyStage:
                    lane._delivery=outputs[row]; lane._delivery_id=id(outputs[row]); lane._state='delivered'
                    if type(outer) is RasterReady: outer._state='consumed'
                else: terminal_commit(lane,batch._sha,row)
        finally:
            for lock in reversed(acquired): lock.release()
        if prepared_collection is not None: PreparedCollection.close(prepared_collection)
        return tuple(outputs)
    except BaseException as error:
        native_abort_error=None
        if native_collection is not None:
            try: native_methods[5](native_collection,reason='physical_collection_failed')
            except BaseException as abort_error:
                native_abort_error=abort_error
                error.add_note('native abort did not complete; durable capacity remains held for explicit finalization')
        if prepared_collection is not None: PreparedCollection.close(prepared_collection)
        for row,lane in reserved:
            lane.fail(batch._sha,row)
            if type(lane) in (ReadyStage,RasterReady):
                owner=lane._owner
                # Native transition may have installed a reserved inner V
                # ticket; this owned failure must dispose it, never public close.
                with owner._lock:
                    if owner._advancing: raise ContinuationHeld('owned native failure raced an active step')
                    owner._advancing=True
                try: JointAttempt._dispose(owner,'held')
                finally:
                    with owner._lock: owner._advancing=False
        if native_abort_error is not None:
            raise ContinuationHeld('native cleanup unresolved; attempted calls remain charged') from error
        raise


def execute_ready_batch(batch, tickets, *, limits):
    if type(tickets) is not tuple or any(type(ticket) is not ReadyStage for ticket in tickets):
        raise ContinuationHeld('exact ready-only tuple required')
    return execute_lanes(batch,tickets,limits=limits)


_MODULE_VERIFY = module_verify
_JOINT_ATTEMPT_CLASS = JointAttempt


def _make_closed_engine_binding():
    # Capture at definition completion, before a later first engine import can
    # replace public class/guardian aliases. No callback registration arguments.
    approved = JointAttempt
    names = ('_engine_entry','_engine_ready','_engine_accept','_engine_boundary')
    functions = tuple(approved.__dict__[name] for name in names)
    guardian = _MODULE_VERIFY
    def binding():
        guardian()
        def validate(owner):
            guardian()
            if (JointAttempt is not approved or type(owner) is not approved
                    or any(approved.__dict__[name] is not function or not _bound(owner,name,function)
                        for name,function in zip(names,functions))):
                raise ContinuationHeld('exact definition-time owning continuation and methods required')
        return (validate,*functions)
    return binding


_closed_engine_binding = _make_closed_engine_binding()

_SOURCE_SHA = _sha(__file__)
_BINDINGS = _bindings()

# One-time closed authority pin, after this module's original guard table.
from .terminal import _bind_from_finished_core
_bind_from_finished_core()
