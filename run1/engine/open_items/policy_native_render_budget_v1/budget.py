"""Closed E-only native-capacity wrapper. No native work occurs at import.

Capacity is not episode/admission authority. The owning durable episode grants
the actual 1+1 reservation; this module only reserves and charges native calls.
"""
import asyncio
import contextvars
import copy
from dataclasses import asdict, dataclass
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
import types
import weakref

_TOKEN=object()
_LOCK_FACTORY=threading.RLock
_LOCK_TYPE=type(_LOCK_FACTORY())
_ACTIVE=contextvars.ContextVar('closed_native_render_scope',default=None)
_RENDERERS=weakref.WeakValueDictionary()
_RENDERER_LOCK=_LOCK_FACTORY()
_RENDERER_PENDING=set()
_RENDERER_CAP=None

class NativeBudgetHeld(RuntimeError): pass

def _canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def _shadow(value):
    return bool(set(value.__dict__)&{n for n,v in type(value).__dict__.items() if callable(v) or isinstance(v,(property,classmethod,staticmethod))})
def _digest(v):return hashlib.sha256(_canonical(v)).hexdigest()
def _sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _hash(v):return type(v) is str and len(v)==64 and all(c in '0123456789abcdef' for c in v)
def _task():
    try:return id(asyncio.current_task())
    except RuntimeError:return id(None)
def _literal(v,cap):
    total=nodes=0;active=set()
    def visit(x,depth):
        nonlocal total,nodes
        nodes+=1
        if depth>64 or nodes>cap:raise NativeBudgetHeld('bounded literal depth/nodes required')
        kind=type(x)
        if kind is str:total+=6*len(x)+2
        elif kind is int:
            if x.bit_length()>4096:raise NativeBudgetHeld('bounded literal integer required')
            total+=max(1,x.bit_length())+2
        elif kind in (bool,type(None)):total+=5
        elif kind is float:
            if not float('-inf')<x<float('inf'):raise NativeBudgetHeld('finite literal required')
            total+=32
        elif kind in (tuple,list,dict):
            if id(x) in active:raise NativeBudgetHeld('cyclic literal rejected')
            active.add(id(x));total+=len(x)+2
            if kind is dict:
                for k,y in x.items():
                    if type(k) is not str:raise NativeBudgetHeld('literal string keys required')
                    visit(k,depth+1);visit(y,depth+1)
            else:
                for y in x:visit(y,depth+1)
            active.remove(id(x))
        else:raise NativeBudgetHeld('closed literal types required')
        if total>cap:raise NativeBudgetHeld('literal payload exceeds cap before serialization/copy')
    visit(v,0);return total

def _codes(code,name):
    result=[]
    for value in code.co_consts:
        if type(value) is types.CodeType:
            if value.co_name==name:result.append(value)
            result.extend(_codes(value,name))
    return result

def _source_getter(module,name,*,closure=False,code_name=None):
    path=Path(module.__file__).resolve()
    with path.open('rb') as f:source=f.read(2**20+1)
    if not 0<len(source)<=2**20:raise NativeBudgetHeld('bounded authority source required')
    candidates=_codes(compile(source,str(path),'exec',dont_inherit=True),code_name or name)
    getter=getattr(module,name,None)
    if (type(getter) is not types.FunctionType or getter.__globals__ is not module.__dict__
            or getter.__code__.co_filename!=str(path) or getter.__defaults__ is not None
            or getter.__kwdefaults__ is not None or (getter.__closure__ is not None)!=closure
            or sum(getter.__code__==code for code in candidates)!=1):
        raise NativeBudgetHeld('actual source-defined authority getter required before invocation')
    return path,hashlib.sha256(source).hexdigest(),getter,getter.__code__

def _capture_backend():
    import policy_render_meter_v2 as public
    from policy_render_meter_v2 import meter as module
    path,sha,getter,code=_source_getter(module,'authority',closure=True) if hasattr(module,'authority') else (None,None,None,None)
    # The backend getter is deliberately named source_authority publicly while
    # its closed source code retains the local name authority.
    if getter is None:
        original=module.source_authority
        path=Path(module.__file__).resolve()
        with path.open('rb') as f:source=f.read(2**20+1)
        if not 0<len(source)<=2**20 or path!=Path(__file__).resolve().parent.parent/'policy_render_meter_v2'/'meter.py':
            raise NativeBudgetHeld('actual sibling bounded backend source required')
        codes=_codes(compile(source,str(path),'exec',dont_inherit=True),'authority')
        if (not 0<len(source)<=2**20 or type(original) is not types.FunctionType
                or original.__globals__ is not module.__dict__ or original.__code__.co_filename!=str(path) or original.__defaults__ is not None
                or original.__kwdefaults__ is not None or original.__closure__ is None
                or sum(original.__code__==c for c in codes)!=1):
            raise NativeBudgetHeld('actual closed backend original getter required')
        getter=original;code=getter.__code__;sha=hashlib.sha256(source).hexdigest()
    if public.source_authority is not getter:raise NativeBudgetHeld('backend getter export changed')
    originals=getter()
    names=('RenderCallMeter','MeterLimits','SlotSpec','CallEnvelope','Bundle','Permission',
        'create_meter','open_meter','read_journal','function_binding')
    if (type(originals) is not tuple or len(originals)!=len(names)
            or any(getattr(public,n,None) is not x or getattr(module,n,None) is not x for n,x in zip(names,originals))):
        raise NativeBudgetHeld('backend public aliases cannot certify replacement objects')
    methods=(originals[0].reserve,originals[0].reserve_bundle,originals[0].assign_collection,
        originals[0].consume_permission,originals[0].cancel_slots,originals[0].snapshot,originals[0].close,
        originals[4].verify,originals[4].cancel_unused,originals[5].verify)
    return public,module,path,sha,getter,code,names,originals,methods,originals[-1]()

_BACKEND=_capture_backend()

def _backend():
    public,module,path,sha,getter,code,names,originals,methods,binding=_BACKEND
    if (_sha(path)!=sha or public.source_authority is not getter or module.source_authority is not getter
            or getter.__code__ is not code or any(getattr(public,n,None) is not x or getattr(module,n,None) is not x
                for n,x in zip(names,originals)) or originals[-1]()!=binding):
        raise NativeBudgetHeld('original backend source/classes/functions changed')
    getter()
    return originals,methods

def _core():
    # Lazy and source-authenticated: native package import never imports core.
    from policy_joint_continuation_v1 import terminal
    path,sha,getter,code=_source_getter(terminal,'_core_binding',closure=True,code_name='core_binding')
    result=getter()
    core,kind,verify,terminal_state,guardian,engine_factory=result
    guardian()
    return core,kind,verify,guardian,terminal_state

def _episode(episode,*,allow_completed=False,reservation_sha=None,scored_failure_sha=None):
    from policy_replace_v1 import durable
    path,sha,getter,code=_source_getter(durable,'native_binding')
    value=getter()
    if type(value) is not tuple or len(value)!=5:raise NativeBudgetHeld('closed durable original authority receipt required')
    kind,constructor,names,functions,verify_instance=value
    if (durable.DurableReplacementEpisode is not kind or type(episode) is not kind
            or kind.__new__ is not constructor
            or any(kind.__dict__.get(n) is not f for n,f in zip(names,functions))
            or set(episode.__dict__)&set(names)):
        raise NativeBudgetHeld('actual original durable class/receiver/functions required')
    verify_instance(episode)  # Before any journal callback or snapshot.
    methods=dict(zip(names,functions))
    snapshot=methods['snapshot'](episode)
    pending=snapshot.get('pending_reservation')
    if (snapshot.get('status')!='generation_reserved' or type(pending) is not dict
            or episode._faulted or episode._live_reservation!=pending.get('reservation_id')
            or reservation_sha is not None and pending.get('reservation_id')!=reservation_sha):
        view=methods['_read'](episode)
        stored=view['reservations'].get(reservation_sha) if allow_completed else None
        completed=view['completed'].get(reservation_sha) if allow_completed else None
        valid = type(completed) is dict and completed.get('status')=='valid'
        failed = (type(completed) is dict and completed.get('status')=='invalid'
            and scored_failure_sha is not None
            and completed.get('scored_failure_receipt_sha256')==scored_failure_sha
            and type(completed.get('scored_failure')) is dict
            and completed['scored_failure'].get('receipt_sha256')==scored_failure_sha)
        if type(stored) is not dict or not (valid or failed):
            raise NativeBudgetHeld('exact live reservation or own completed durable reservation required')
        pending=stored
    return kind,snapshot,pending,(methods['execute_reserved'],methods['checkpoint'],
        methods['record_scored_failure'],methods['scored_failure_receipt'])

@dataclass(frozen=True)
class NativeBudgetLimits:
    max_registration_bytes:int
    max_literal_bytes:int
    max_episodes:int
    max_owned_attempts:int
    max_collection_rows:int
    max_live_renderers:int
    def checked(self):
        if any(type(v) is not int or v<=0 for v in asdict(self).values()) or self.max_registration_bytes>2**20:
            raise NativeBudgetHeld('explicit positive bounded native budget limits required')
        return self

class _Registration:
    def __init__(self,path,sha,body,limits,*,_construct=None):
        if _construct is not _TOKEN:raise NativeBudgetHeld('closed file registration required')
        self.path=path;self.sha=sha;self.body=body;self.limits=limits
        self._seal=_digest(body);self._receiver=(id(self),id(limits),str(path),sha)
    def verify(self):
        if (type(self) is not _Registration or _shadow(self) or self._receiver!=(id(self),id(self.limits),str(self.path),self.sha)
                or _digest(self.body)!=self._seal or not self.path.is_file()
                or self.path.stat().st_size>self.limits.max_registration_bytes or _sha(self.path)!=self.sha):
            raise NativeBudgetHeld('native registration file/receiver changed')
        NativeBudgetLimits.checked(self.limits)
        return self.body

def read_registration(path,expected_sha256,*,limits):
    _module_verify()
    if type(limits) is not NativeBudgetLimits or not _hash(expected_sha256):raise NativeBudgetHeld('exact registered file/hash/limits required')
    NativeBudgetLimits.checked(limits);path=Path(path).resolve()
    with path.open('rb') as f:raw=f.read(limits.max_registration_bytes+1)
    if not 0<len(raw)<=limits.max_registration_bytes or hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise NativeBudgetHeld('bounded exact registration bytes required')
    body=json.loads(raw)
    required={'schema','meter_identity_sha256','renderer_sha256','max_calls','deadline_unix','max_episodes','reference_component_sha256','editor_component_sha256','policy_identity_sha256'}
    if (type(body) is not dict or set(body)!=required or body['schema']!='native-budget-registration/1'
            or not all(_hash(body[n]) for n in ('meter_identity_sha256','renderer_sha256','editor_component_sha256','policy_identity_sha256'))
            or any(type(body[n]) is not int or body[n]<=0 for n in ('max_calls','deadline_unix','max_episodes'))
            or body['max_episodes']>limits.max_episodes
            or body['reference_component_sha256'] is not None and not _hash(body['reference_component_sha256'])):
        raise NativeBudgetHeld('closed complete native registration schema required')
    return _construct('registration',path,expected_sha256,body,limits)

class NativeBudget:
    def __init__(self,meter,registration,limits,*,_construct=None):
        if _construct is not _TOKEN:raise NativeBudgetHeld('closed budget factory required')
        self._meter=meter;self._registration=registration;self._limits=limits;self._lock=_LOCK_FACTORY()
        self._state='open';self._episodes={};self._owners={};self._collections=[]
        self._limits_sha=_digest(asdict(limits));self._receiver=(id(self),id(meter),id(registration),id(limits),id(self._lock))
        self._meter_sha=meter.identity_sha256;self.verify()
    @classmethod
    def open_registered(cls,meter,registration,*,limits):
        _module_verify();originals,methods=_backend()
        if cls is not NativeBudget or type(meter) is not originals[0] or type(registration) is not _Registration or type(limits) is not NativeBudgetLimits:
            raise NativeBudgetHeld('exact owning meter/file registration/limits required')
        NativeBudgetLimits.checked(limits)
        body=_Registration.verify(registration);identity=meter.identity
        if (registration.limits is not limits or body['meter_identity_sha256']!=meter.identity_sha256
                or body['renderer_sha256']!=identity['renderer_sha256'] or body['max_calls']!=identity['max_calls']
                or body['deadline_unix']>identity['deadline_unix']):raise NativeBudgetHeld('registration does not match exact fixed ledger')
        return _construct('budget',meter,registration,limits)
    def verify(self):
        _module_verify();_backend()
        if (type(self) is not NativeBudget or _shadow(self) or self._state!='open' or type(self._lock) is not _LOCK_TYPE
                or self._receiver!=(id(self),id(self._meter),id(self._registration),id(self._limits),id(self._lock))
                or self._limits_sha!=_digest(asdict(self._limits)) or self._meter.identity_sha256!=self._meter_sha):
            raise NativeBudgetHeld('closed/changed native budget receiver or limits')
        body=_Registration.verify(self._registration)
        if time.time()>=body['deadline_unix']:raise NativeBudgetHeld('native registration deadline reached')
        return body
    def bind_attempt(self,owner,episode,ordinal):
        body=NativeBudget.verify(self);core,kind,verify,guardian,result_state=_core()
        if type(owner) is not kind or type(ordinal) is not int or ordinal not in (0,1):raise NativeBudgetHeld('exact owner and0/1 ordinal required')
        verify(owner)
        if owner._status!='new' or owner._native_budget is not None or owner._advancing:
            raise NativeBudgetHeld('native authority only minted before first owner advance/attach')
        episode_class,state,pending,episode_methods=_episode(episode)
        generated=core.packer._generated_api()[3](owner)
        if generated is not None and (owner._generated_origin._episode is not episode
                or _digest(owner._generated_origin._pending)!=_digest(pending)
                or generated['native_ordinal']!=ordinal or generated['episode_id']!=pending['episode_id']
                or generated['reservation_id']!=pending['reservation_id']):
            raise NativeBudgetHeld('generated candidate origin differs from actual native episode/reservation/ordinal')
        role=owner.memory.role;component=owner.memory.component_sha256
        if (pending['ordinal']!=ordinal+1 or state['binding']['source_sha256']!=owner._source_sha
                or owner.memory.source_sha256!=(owner._source_sha,)
                or role not in ('editor','reference')
                or component!=(body['editor_component_sha256'] if role=='editor' else body['reference_component_sha256'])
                or state['binding']['policy_identity_sha256']!=body['policy_identity_sha256']):
            raise NativeBudgetHeld('actual episode source/ordinal/role/component differs from owner')
        binding=_RENDERERS.get(id(owner._renderer))
        if type(binding) is not _RendererBinding or binding.renderer is not owner._renderer or binding.meter is not self._meter:
            raise NativeBudgetHeld('owner must use exact factory-instrumented v2 renderer/meter')
        _RendererBinding.verify(binding)
        _literal(state,self._limits.max_literal_bytes);_literal(pending,self._limits.max_literal_bytes)
        episode_id=state['episode_id'];key=(episode_id,role,ordinal)
        with self._lock:
            NativeBudget.verify(self)
            if id(owner) in self._owners or any(v._key==key for v in self._owners.values()):raise NativeBudgetHeld('owner/episode-role ordinal already bound')
            if len(self._owners)>=self._limits.max_owned_attempts:raise NativeBudgetHeld('complete native owner cap exceeded')
            if episode_id not in self._episodes:
                if len(self._episodes)>=body['max_episodes']:raise NativeBudgetHeld('complete native episode cap exceeded')
                originals,methods=_backend();slots=[]
                for attempt in (0,1):
                    for purpose in ('structural','final_output'):
                        slots.append(originals[2](f'editor:{attempt}:{purpose}',episode_id,owner._source_sha,'editor',body['editor_component_sha256'],attempt,purpose))
                    if body['reference_component_sha256'] is not None:
                        slots.append(originals[2](f'reference:{attempt}:structural',episode_id,owner._source_sha,'reference',body['reference_component_sha256'],attempt,'reference_structural'))
                bundle=methods[1](self._meter,owner_sha256=_digest({'meter':self._meter_sha,'episode':episode_id}),slots=tuple(slots))
                self._episodes[episode_id]=(episode,bundle,owner._source_sha)
            actual,bundle,source=self._episodes[episode_id]
            if actual is not episode or source!=owner._source_sha:raise NativeBudgetHeld('episode identity transferred to a different source/authority')
            value=_construct('attempt',self,owner,episode,episode_class,episode_methods,pending,ordinal,role,component,bundle,binding)
            self._owners[id(owner)]=value;return value
    def close(self):
        _module_verify();originals,methods=_backend()
        with self._lock:
            if self._state!='open':raise NativeBudgetHeld('budget already closed')
            if any(a._output=='reserved' for a in self._owners.values()) or any(c._state=='open' or c._active for c in self._collections):raise NativeBudgetHeld('close/abort live native collections before budget disposal')
            receipts=[]
            for episode,bundle,source in self._episodes.values():receipts.append(methods[8](bundle,reason='owner_abort'))
            snapshot=methods[5](self._meter);self._state='closed'
            released=len(self._owners);self._owners.clear();self._collections.clear();self._episodes.clear()
            return {'cancelled':receipts,'ledger':snapshot,'actual_attempts_refunded':0,'released_owner_binding_references':released}

class NativeAttemptBudget:
    def __init__(self,budget,owner,episode,episode_class,episode_methods,pending,ordinal,role,component,bundle,binding,*,_construct=None):
        if _construct is not _TOKEN:raise NativeBudgetHeld('closed actual owner binding factory required')
        self._budget=budget;self._owner=owner;self._episode=episode;self._episode_class=episode_class;self._episode_methods=episode_methods
        self._pending=copy.deepcopy(pending);self._pending_sha=_digest(pending);self._ordinal=ordinal
        self._role=role;self._component=component;self._bundle=bundle;self._renderer_binding=binding;self._output_lease=None
        self._failure_receipt=None;self._failure_receipt_sha=None;self._failure_delivery=None
        self._key=(pending['episode_id'],role,ordinal);self._state='open';self._output='fresh';self._output_lock=_LOCK_FACTORY()
        self._source=owner._source_sha;self._receiver=(id(self),id(budget),id(owner),id(episode),id(bundle),id(binding),id(self._output_lock))
    def verify(self,owner):
        _module_verify();NativeBudget.verify(self._budget);core,kind,verify,guardian,result_state=_core()
        if (type(self) is not NativeAttemptBudget or _shadow(self) or owner is not self._owner or type(owner) is not kind
                or self._state!='open' or self._receiver!=(id(self),id(self._budget),id(owner),id(self._episode),id(self._bundle),id(self._renderer_binding),id(self._output_lock))
                or self._pending_sha!=_digest(self._pending) or owner._source_sha!=self._source
                or owner.memory.role!=self._role or owner.memory.component_sha256!=self._component
                or owner._native_budget not in (None,self)
                or (self._failure_receipt is None)!=(self._failure_receipt_sha is None)
                or self._failure_receipt is not None and (self._failure_receipt.get('receipt_sha256')!=self._failure_receipt_sha
                    or _digest({k:v for k,v in self._failure_receipt.items() if k!='receipt_sha256'})!=self._failure_receipt_sha)):
            raise NativeBudgetHeld('exact unchanged live native attempt receiver required')
        verify(owner,check_rng=owner._status!='running');_RendererBinding.verify(self._renderer_binding)
        episode_class,state,pending,episode_methods=_episode(self._episode,allow_completed=owner._status=='complete',
            reservation_sha=self._pending['reservation_id'],scored_failure_sha=self._failure_receipt_sha)
        if episode_class is not self._episode_class or episode_methods!=self._episode_methods or _digest(pending)!=self._pending_sha:
            raise NativeBudgetHeld('durable pre-generation reservation changed during owner lifetime')
        return {'episode_id':self._key[0],'role':self._role,'ordinal':self._ordinal,'source_sha256':self._source,
            'component_sha256':self._component,'meter_identity_sha256':self._budget._meter_sha}

    @staticmethod
    def _failure_scores(scores):
        import torch
        if (type(scores) is not dict or not {'whole_log_prob','sft_loss','stage_nll','stage_event_counts',
                'scored_events','distribution_identity_sha256','trace_sha256','stopped'}<=set(scores)
                or type(scores['stage_nll']) is not dict):
            raise NativeBudgetHeld('actual complete scored failure tensor packet required')
        def scalar(value):
            if type(value) is not torch.Tensor or value.ndim!=0 or not value.is_floating_point():
                raise NativeBudgetHeld('actual scalar floating probability required')
            number=float(value.detach().double().cpu())
            if not math.isfinite(number):raise NativeBudgetHeld('finite whole/stage failure score required')
            return {'value':number,'float64_hex':number.hex(),'dtype':str(value.dtype)}
        result={name:copy.deepcopy(scores[name]) for name in ('stage_event_counts','scored_events',
            'distribution_identity_sha256','trace_sha256','stopped')}
        result.update(whole_log_prob=scalar(scores['whole_log_prob']),sft_loss=scalar(scores['sft_loss']),
            stage_nll={stage:scalar(value) for stage,value in scores['stage_nll'].items()})
        return result

    def _failure_body(self):
        """Derive evidence only from exact completed sampled/replayed owners."""
        import torch
        NativeAttemptBudget.verify(self,self._owner)
        core,kind,verify,guardian,result_state=_core();owner=self._owner
        if (self._role!='editor' or self._budget._owners.get(id(owner)) is not self
                or owner._status!='complete' or type(owner._result) is not dict
                or type(owner._options.get('generator')) is not torch.Generator
                or owner._options.get('teacher_calls') is not None or owner._options.get('replay') is not None):
            raise NativeBudgetHeld('exact registered completed sampled editor failure required')
        result=owner._result
        if (result.get('terminal') not in ('stopped','invalid') or result.get('executable') is not False
                or result.get('program') is not None or result.get('normalized_execution_program') is not None
                or owner._terminal_seal!=result_state(result)):
            raise NativeBudgetHeld('actual sealed nonexecutable stopped/invalid publication required')
        siblings=[a for a in self._budget._owners.values() if a._key==(self._key[0],'reference',self._ordinal)]
        if len(siblings)!=1:raise NativeBudgetHeld('one actual independent reference replay required before failure delivery')
        reference=siblings[0];other=reference._owner;NativeAttemptBudget.verify(reference,other)
        body=NativeBudget.verify(self._budget)
        if (body['reference_component_sha256'] is None or self._component==reference._component
                or other._status!='complete' or other._advancing or type(other._result) is not dict
                or other._options.get('replay') is None or other._options.get('teacher_calls') is not None
                or other._options.get('generator') is not None
                or other._terminal_seal!=result_state(other._result)
                or other._result.get('terminal')!=result['terminal'] or other._result.get('executable') is not False
                or other._result.get('program') is not None or other._result.get('normalized_execution_program') is not None
                or other._result.get('condition')!=result.get('condition')
                or other._result.get('invalid_reason')!=result.get('invalid_reason')
                or _digest(other._result.get('trace'))!=_digest(result['trace'])
                or other.memory.context_sha256!=owner.memory.context_sha256
                or reference._pending_sha!=self._pending_sha):
            raise NativeBudgetHeld('exact independently scored replay of this failed attempted prefix required')
        receipt={'schema':'native-scored-policy-failure/1','episode_id':self._key[0],
            'reservation_id':self._pending['reservation_id'],'ordinal':self._ordinal+1,'native_ordinal':self._ordinal,
            'role':'editor','source_sha256':self._source,'policy_identity_sha256':body['policy_identity_sha256'],
            'actor_component_sha256':self._component,'reference_component_sha256':reference._component,
            'behavior_decoder_fingerprint':owner._fingerprint,'actor_result_seal':owner._terminal_seal,
            'reference_result_seal':other._terminal_seal,'terminal':result['terminal'],
            'invalid_reason':result.get('invalid_reason'),'condition':result.get('condition'),
            'trace':result['trace'],'trace_sha256':result['trace']['trace_sha256'],
            'actor_scores':NativeAttemptBudget._failure_scores(result['scores']),
            'reference_scores':NativeAttemptBudget._failure_scores(other._result['scores'])}
        actor_origin=core.packer._generated_api()[3](owner)
        reference_origin=core.packer._generated_api()[3](other)
        if (actor_origin is None)!=(reference_origin is None):
            raise NativeBudgetHeld('reference and actor origin kinds must agree')
        if actor_origin is not None:
            if any(actor_origin[k]!=reference_origin[k] for k in ('manifest_sha256','group_id','pair_id',
                    'candidate_id','candidate_index','native_ordinal','episode_id','reservation_id','context_sha256')):
                raise NativeBudgetHeld('same generated root/repair candidate required for independent failed replay')
            receipt['generated_origin']={'actor':actor_origin,'reference':reference_origin}
        _literal(receipt,self._budget._limits.max_literal_bytes)
        receipt=copy.deepcopy(receipt);receipt['receipt_sha256']=_digest(receipt)
        _literal(receipt,self._budget._limits.max_literal_bytes)
        return receipt

    def _failure_for_episode(self,episode):
        """Closed durable consumer: only inside this actual owning busy lease."""
        _module_verify();owner=self._owner
        if (episode is not self._episode or self._output!='reserved' or self._failure_receipt is None
                or self._output_lease!=(id(owner),id(self),threading.get_ident(),_task(),self._pending_sha)
                or not owner._advancing or owner._active_thread!=threading.get_ident()):
            raise NativeBudgetHeld('actual current failure-delivery lease required')
        fresh=NativeAttemptBudget._failure_body(self)
        if fresh!=self._failure_receipt or fresh['receipt_sha256']!=self._failure_receipt_sha:
            raise NativeBudgetHeld('sealed sampled failure changed before durable acknowledgement')
        return fresh

    def _failure_publication_checkpoint(self):
        """Full decoder bytes and mutable owners before durable publication.

        A scored policy failure has no pixel-consume callback. Its publication
        therefore needs its own physical boundary, in addition to the retained
        full owner check immediately before actual native pixel consumption.
        """
        core,kind,verify,guardian,result_state=_core()
        siblings=[self,*[a for a in self._budget._owners.values()
            if a._key==(self._key[0],'reference',self._ordinal)]]
        if len(siblings)!=2:raise NativeBudgetHeld('one actor and independent reference at failure publication required')
        for attempt in siblings:
            owner=attempt._owner;NativeAttemptBudget.verify(attempt,owner)
            # Call only captured original methods. integrity_checkpoint forces
            # complete decoder bytes and every enrolled live owner, even when
            # ordinary per-call checks use the optional batch cache. The
            # explicit attempt checkpoint additionally binds this exact owner.
            core.packer._DECODER_FUNCTIONS['integrity_checkpoint'](owner.decoder)
            core.packer._DECODER_FUNCTIONS['_identity_api'](owner.decoder)[6](owner)
            NativeAttemptBudget.verify(attempt,owner)

    def commit_scored_failure(self):
        """Consume the policy slot, preserving the attempted-prefix probability.

        No native output/RNG draw occurs. Only unused slots for this actual
        ordinal are canceled; later repair capacity and consumed calls remain.
        """
        _module_verify()
        if type(self) is not NativeAttemptBudget or _shadow(self):
            raise NativeBudgetHeld('exact original native attempt required')
        if self._output=='failure_complete':
            # The scored owners may already be closed. Authenticate the exact
            # current durable receiver/original methods without dereferencing
            # their released tensors, and call the freshly retained originals.
            sealed_pending,sealed_sha,sealed_kind,sealed_methods=_FAILURE_ACK_READ(self)
            kind,state,pending,methods=_episode(self._episode,allow_completed=True,
                reservation_sha=sealed_pending['reservation_id'],scored_failure_sha=sealed_sha)
            if (id(kind)!=sealed_kind or methods!=sealed_methods or _digest(pending)!=_digest(sealed_pending)):
                raise NativeBudgetHeld('original acknowledged failure delivery methods changed')
            return methods[3](self._episode,
                {**sealed_pending,'checkpoint':methods[1](self._episode)},sealed_sha)
        NativeAttemptBudget.verify(self,self._owner);owner=self._owner
        receipt=NativeAttemptBudget._failure_body(self)
        with owner._lock:
            if (owner._advancing or owner._status!='complete'
                    or owner._terminal_slot_current is not None and owner._terminal_slot_current._state=='reserved'):
                raise NativeBudgetHeld('completed failed owner is busy or reserved for terminal transport')
            with self._output_lock:
                if self._output!='fresh':raise NativeBudgetHeld('failure output already attempted or held')
                self._failure_receipt=receipt;self._failure_receipt_sha=receipt['receipt_sha256']
                # Both actual role owners must retain the same acknowledged
                # failed reservation during their subsequent verified closes.
                reference=next(a for a in self._budget._owners.values() if a._key==(self._key[0],'reference',self._ordinal))
                reference._failure_receipt=copy.deepcopy(receipt);reference._failure_receipt_sha=receipt['receipt_sha256']
                self._output='reserved';owner._advancing=True;owner._active_thread=threading.get_ident()
                self._output_lease=(id(owner),id(self),threading.get_ident(),_task(),self._pending_sha)
        try:
            NativeAttemptBudget._failure_publication_checkpoint(self)
            returned=self._episode_methods[2](self._episode,
                {**copy.deepcopy(self._pending),'checkpoint':self._episode_methods[1](self._episode)},self)
            NativeAttemptBudget.verify(self,owner)
            originals,methods=_backend()
            keys=tuple(s.key for s in self._bundle._specs if s.attempt_ordinal==self._ordinal)
            cancelled=methods[4](self._budget._meter,self._bundle,keys=keys,reason='branch_not_taken')
            self._failure_delivery={'episode_receipt':copy.deepcopy(returned),'native_cancellation':cancelled,
                'actual_attempts_refunded':0,'later_attempt_native_slots_preserved':True}
            _FAILURE_ACK_REGISTER(self)
            self._output='failure_complete'
            return {**returned,'native_cancellation':cancelled,'actual_attempts_refunded':0}
        except BaseException:
            self._output='held';self._state='held';raise
        finally:
            with owner._lock:
                if self._output_lease!=(id(owner),id(self),threading.get_ident(),_task(),self._pending_sha):
                    raise NativeBudgetHeld('failure-delivery owning busy lease changed')
                owner._advancing=False;owner._active_thread=None;self._output_lease=None
    def execute_output(self):
        """One protected durable final-output execution from own scored program."""
        NativeAttemptBudget.verify(self,self._owner)
        owner=self._owner
        if self._role!='editor':raise NativeBudgetHeld('only editor emits final episode output')
        # A scored stopped/invalid terminal belongs to commit_scored_failure.
        # Refuse that interface mismatch before claiming/holding its live owner;
        # the same source/result checks repeat inside the winning render lease.
        core,kind,verify,guardian,result_state=_core()
        result=owner._result
        if (owner._status!='complete' or type(result) is not dict
                or result.get('terminal')!='complete' or result.get('executable') is not True
                or result.get('full_program_legality_checked_within_declared_scope') is not True
                or type(result.get('normalized_execution_program')) is not list or type(result.get('program')) is not list
                or owner._terminal_seal!=result_state(result)):
            raise NativeBudgetHeld('actual complete executable publication required before render claim')
        # Losing contenders never enter the owned failure/cleanup path.
        with owner._lock:
            if (owner._advancing or owner._status!='complete'
                    or owner._terminal_slot_current is not None and owner._terminal_slot_current._state=='reserved'):
                raise NativeBudgetHeld('completed owner is busy or reserved for terminal transport')
            with self._output_lock:
                if self._output!='fresh':raise NativeBudgetHeld('final output already attempted or held')
                self._output='reserved';owner._advancing=True;owner._active_thread=threading.get_ident()
                self._output_lease=(id(owner),id(self),threading.get_ident(),_task(),self._pending_sha)
        try:
            core,kind,verify,guardian,result_state=_core();verify(owner)
            result=owner._result
            if owner._terminal_seal!=result_state(result):raise NativeBudgetHeld('own completed scored publication seal changed')
            result_identity=id(result);result_seal=result_state(result)
            if (type(result) is not dict or result.get('terminal')!='complete' or result.get('executable') is not True
                    or result.get('full_program_legality_checked_within_declared_scope') is not True
                    or type(result.get('normalized_execution_program')) is not list or type(result.get('program')) is not list):
                raise NativeBudgetHeld('actual validated executable owner publication required')
            from policy_tools_v4 import payload
            program=result['normalized_execution_program'];_literal(program,self._budget._limits.max_literal_bytes)
            _literal(result['program'],self._budget._limits.max_literal_bytes)
            source_id=self._episode._episode._binding['source_id']
            context=_digest({'renderer_sha256':self._budget._registration.body['renderer_sha256'],'source_sha256':self._source,'source_id':source_id})
            arguments=_digest({'args':(program,),'kwargs':{'export':self._pending['export'],'output_shape':None}})
            originals,methods=_backend();spec=next(s for s in self._bundle._specs if s.key==f'editor:{self._ordinal}:final_output')
            envelope=originals[3](spec,_digest({'final_output':self._pending_sha}),0,_digest(result['trace']),
                self._budget._registration.body['renderer_sha256'],context,arguments)
            backend=methods[2](self._budget._meter,((self._bundle,spec.key,envelope),))[0]
            permission=_construct('output',self,backend,envelope)
            with _construct('scope',None,owner,permission):
                returned=self._episode_methods[0](self._episode,{**copy.deepcopy(self._pending),'checkpoint':self._episode_methods[1](self._episode)},payload(result['program']))
            verify(owner)
            if (id(owner._result)!=result_identity or owner._terminal_seal!=result_seal
                    or result_state(owner._result)!=result_seal):raise NativeBudgetHeld('own scored publication changed during final output')
            generated=core.packer._generated_api()[3](owner)
            if generated is not None:returned={**returned,'generated_origin':generated}
            self._output='complete';return returned
        except BaseException:self._output='held';self._state='held';raise
        finally:
            with owner._lock:
                if self._output_lease!=(id(owner),id(self),threading.get_ident(),_task(),self._pending_sha):
                    raise NativeBudgetHeld('own final-output busy lease changed; cleanup unresolved')
                owner._advancing=False;owner._active_thread=None;self._output_lease=None

def _request_receipt(owner,request):
    core,kind,verify,guardian,result_state=_core();verify(owner,check_rng=owner._status!='running')
    if type(request) is not core.RasterReady or len(request._queries)>owner._limits.max_queries or len(request._prefixes)>owner._limits.max_prefix_events:
        raise NativeBudgetHeld('bounded actual raster request required')
    _literal(request._structural,owner._limits.max_pending_payload_bytes)
    if (type(request) is not core.RasterReady or request._owner is not owner or request.stage!='V'
            or request._state!='reserved' or request._sha!=_digest(request._body())
            or request._structural_sha!=_digest(request._structural)):
        raise NativeBudgetHeld('exact immutable reserved actual RasterReady required')
    _literal(request._body(),owner._limits.max_pending_payload_bytes)
    return {'request_sha256':request._sha,'structural_sha256':request._structural_sha,
        'reservation':request._reservation,'source_sha256':owner._source_sha,'renderer_sha256':request._renderer_sha,
        'v_event_paths_sha256':_digest([q.event_path('V') for q in request._queries]),'nonempty':bool(request._queries)}

class NativePermission:
    def __init__(self,collection,owner,request,attempt,backend,envelope,*,_construct=None):
        if _construct is not _TOKEN:raise NativeBudgetHeld('closed collection permission required')
        self._collection=collection;self._owner=owner;self._request=request;self._attempt=attempt
        self._backend=backend;self._envelope=envelope;self._receipt=_request_receipt(owner,request)
        self._seal=_digest(self._receipt);self._lock=_LOCK_FACTORY();self._state='fresh';self._issued=False
        self._receiver=(id(self),id(collection),id(owner),id(request),id(attempt),id(backend),id(self._lock))
    def verify(self,owner,request):
        _module_verify()
        if (type(self) is not NativePermission or _shadow(self) or owner is not self._owner or request is not self._request
                or self._receiver!=(id(self),id(self._collection),id(owner),id(request),id(self._attempt),id(self._backend),id(self._lock))
                or self._state not in ('fresh','armed','consumed','empty') or self._seal!=_digest(self._receipt)
                or self._receipt!=_request_receipt(owner,request)):
            raise NativeBudgetHeld('exact unchanged row permission required')
        NativeAttemptBudget.verify(self._attempt,owner)
        if self._state in ('consumed','empty') and owner._status=='ready':
            inner=request._inner
            if (inner is None or owner._pending is not inner or inner.stage!='V'
                    or inner._state!='reserved' or inner._reservation!=request._reservation):
                raise NativeBudgetHeld('completed native scope must own the reserved actual inner V ticket')
        elif owner._status=='ready' and owner._pending is not request:
            raise NativeBudgetHeld('unconsumed native scope lost the pending outer request')
        elif owner._status=='running' and not owner._advancing:
            raise NativeBudgetHeld('native permission requires the owned running phase')
        if self._backend is not None:_backend()[1][9](self._backend)
        return copy.deepcopy(self._receipt)
    def arm(self,owner,request):
        NativePermission.verify(self,owner,request);core,kind,verify,guardian,result_state=_core()
        kind._active_stack(owner)
        scope=_ACTIVE.get()
        if type(scope) is not _ExecutionScope or scope.permission is not self or scope.owner is not owner:
            raise NativeBudgetHeld('arm requires exact active owning generator scope')
        with self._lock:
            if self._state!='fresh':raise NativeBudgetHeld('row permission already armed')
            self._state='armed'

class NativeCollectionPermit:
    def __init__(self,budget,batch,lanes,raster_limits,rows,*,_construct=None):
        if _construct is not _TOKEN:raise NativeBudgetHeld('closed complete collection factory required')
        self._budget=budget;self._batch=batch;self._lanes=lanes;self._raster_limits=raster_limits
        self._rows=rows;self._permissions={};self._lock=_LOCK_FACTORY();self._active=set();self._state='open'
        self._seal=_digest({'batch':batch._sha,'rows':[(i,_request_receipt(o,r)) for i,o,r,a in rows],
            'raster_limits':asdict(raster_limits)})
        self._receiver=(id(self),id(budget),id(batch),id(lanes),id(raster_limits),id(self._lock))
    def verify(self):
        _module_verify();NativeBudget.verify(self._budget)
        if (type(self) is not NativeCollectionPermit or _shadow(self) or self._state!='open'
                or self._receiver!=(id(self),id(self._budget),id(self._batch),id(self._lanes),id(self._raster_limits),id(self._lock))
                or self._seal!=_digest({'batch':self._batch._sha,'rows':[(i,_request_receipt(o,r)) for i,o,r,a in self._rows],
                    'raster_limits':asdict(self._raster_limits)})):
            raise NativeBudgetHeld('closed/changed complete native collection')
        type(self._batch).verify(self._batch);type(self._raster_limits).checked(self._raster_limits)
        for index,owner,request,attempt in self._rows:
            if self._lanes[index] is not request:raise NativeBudgetHeld('native original position changed')
            NativeAttemptBudget.verify(attempt,owner)
            if index in self._permissions:NativePermission.verify(self._permissions[index],owner,request)
        return {'batch_sha256':self._batch._sha,'rows':len(self._rows),'meter_identity_sha256':self._budget._meter_sha}
    def permission_for(self,owner,request):
        NativeCollectionPermit.verify(self)
        with self._lock:
            found=[p for p in self._permissions.values() if p._owner is owner and p._request is request]
            if len(found)!=1 or found[0]._issued:raise NativeBudgetHeld('one original-position permission delivery required')
            found[0]._issued=True;return found[0]
    def execution_scope(self,owner,permission):
        NativeCollectionPermit.verify(self)
        if type(permission) is not NativePermission or permission._collection is not self or permission._owner is not owner or not permission._issued:
            raise NativeBudgetHeld('foreign native execution scope')
        return _construct('scope',self,owner,permission)
    def finish(self):
        NativeCollectionPermit.verify(self)
        with self._lock:
            if self._active or any(p._state not in ('consumed','empty') for p in self._permissions.values()):
                raise NativeBudgetHeld('all actual row scopes must exit/consume before publication')
            originals,methods=_backend();cancelled=[]
            for p in self._permissions.values():
                if p._state=='empty':cancelled.append(methods[4](self._budget._meter,p._attempt._bundle,
                    keys=(f'{p._attempt._role}:{p._attempt._ordinal}:structural',),reason='empty_v'))
            self._state='finished';return {'status':'finished','cancelled_empty':cancelled,'actual_attempts_refunded':0}
    def abort(self,*,reason):
        _module_verify();_backend()
        if reason!='physical_collection_failed':raise NativeBudgetHeld('closed physical failure reason required')
        with self._lock:
            if self._active:raise NativeBudgetHeld('scope still active; durable cleanup unresolved')
            if self._state!='open':raise NativeBudgetHeld('collection already finished/aborted')
            receipts=[]
            for index,owner,request,attempt in self._rows:
                receipts.append(_backend()[1][4](self._budget._meter,attempt._bundle,
                    keys=(f'{attempt._role}:{attempt._ordinal}:structural',),reason='scope_failure'))
                attempt._state='held'
            self._state='aborted';return {'reason':reason,'cancelled':receipts,'actual_attempts_refunded':0}

def reserve_collection(batch,all_lanes,*,raster_limits):
    _module_verify();core,kind,verify,guardian,result_state=_core()
    from policy_joint_batch_prepare_v1 import prepare as packer
    if (type(batch) is not packer.PhysicalBatch or type(all_lanes) is not tuple
            or len(all_lanes)!=len(batch._records) or type(raster_limits) is not core.RasterLimits):
        raise NativeBudgetHeld('exact complete original-order physical collection required')
    packer.PhysicalBatch.verify(batch);core.RasterLimits.checked(raster_limits);rows=[];budget=None;owners=set()
    for index,(record,lane) in enumerate(zip(batch._records,all_lanes)):
        owner=lane._owner
        if type(owner) is not kind or id(owner) in owners:raise NativeBudgetHeld('one genuine owning lane per original required')
        owners.add(id(owner));verify(owner)
        if owner.pair_id!=record.pair_id or owner.original_program_sha256!=record.program_sha256:
            raise NativeBudgetHeld('native original order/source program changed')
        if type(lane) is core.RasterReady:
            receipt=_request_receipt(owner,lane);attempt=owner._native_budget
            if type(attempt) is not NativeAttemptBudget:raise NativeBudgetHeld('exact attached native attempt authority required')
            NativeAttemptBudget.verify(attempt,owner)
            if budget is None:budget=attempt._budget
            if len(all_lanes)>budget._limits.max_collection_rows:raise NativeBudgetHeld('complete original-row collection bound exceeded')
            if attempt._budget is not budget:raise NativeBudgetHeld('whole collection requires one exact ledger/run authority')
            if lane._reservation!=(batch._sha,index):raise NativeBudgetHeld('native physical row reservation differs')
            rows.append((index,owner,lane,attempt))
        elif type(lane) is core.ReadyStage:core.ReadyStage.verify(lane)
        else:
            from policy_joint_continuation_v1 import terminal
            terminal.validate_terminal_slot(lane,batch,index,owner.decoder.config,batch._limits.max_input_tensor_bytes)
    if budget is None:raise NativeBudgetHeld('native collection needs actual raster boundaries')
    if len(all_lanes)>budget._limits.max_collection_rows:raise NativeBudgetHeld('complete original-row collection bound exceeded')
    with budget._lock:
        NativeBudget.verify(budget)
        value=_construct('collection',budget,batch,all_lanes,raster_limits,tuple(rows))
        originals,methods=_backend();assignments=[];envelopes={}
        for index,owner,request,attempt in rows:
            if not request._queries:continue
            key=f'{attempt._role}:{attempt._ordinal}:structural';spec=next(s for s in attempt._bundle._specs if s.key==key)
            source_id='decoder-sampled-geometry:'+request._structural_sha
            context=_digest({'renderer_sha256':request._renderer_sha,'source_sha256':owner._source_sha,'source_id':source_id})
            arguments=_digest({'args':(request._structural,),'kwargs':{}})
            e=originals[3](spec,batch._sha,index,request._sha,request._renderer_sha,context,arguments)
            envelopes[index]=e;assignments.append((attempt._bundle,key,e))
        backend=iter(methods[2](budget._meter,tuple(assignments)) if assignments else ())
        for index,owner,request,attempt in rows:
            value._permissions[index]=_construct('permission',value,owner,request,attempt,
                next(backend) if request._queries else None,envelopes.get(index))
        NativeCollectionPermit.verify(value);budget._collections.append(value);return value

class _OutputPermission:
    def __init__(self,attempt,backend,envelope,*,_construct=None):
        if _construct is not _TOKEN:raise NativeBudgetHeld('closed own final output permission')
        self.attempt=attempt;self.backend=backend;self.envelope=envelope;self._state='armed';self._lock=_LOCK_FACTORY()

class _ExecutionScope:
    def __init__(self,collection,owner,permission,*,_construct=None):
        if _construct is not _TOKEN:raise NativeBudgetHeld('closed native scope factory')
        self.collection=collection;self.owner=owner;self.permission=permission;self._state='fresh';self._token=None
        self._thread=None;self._task=None
        self._receiver=(id(self),id(collection),id(owner),id(permission))
    def __enter__(self):
        _module_verify()
        if self._receiver!=(id(self),id(self.collection),id(self.owner),id(self.permission)) or self._state!='fresh' or _ACTIVE.get() is not None:raise NativeBudgetHeld('no reused/nested inherited native scope')
        if self.collection is not None:
            NativeCollectionPermit.verify(self.collection)
            NativePermission.verify(self.permission,self.owner,self.permission._request)
            with self.collection._lock:
                if id(self.permission) in self.collection._active:raise NativeBudgetHeld('permission scope already active')
                self.collection._active.add(id(self.permission))
        else:
            NativeAttemptBudget.verify(self.permission.attempt,self.owner)
            attempt=self.permission.attempt
            if (attempt._output_lease!=(id(self.owner),id(attempt),threading.get_ident(),_task(),attempt._pending_sha)
                    or self.owner._status!='complete' or not self.owner._advancing or self.owner._active_thread!=threading.get_ident()):
                raise NativeBudgetHeld('actual final-output scope requires original busy thread/task lease')
        self._thread=threading.get_ident();self._task=_task();self._state='active';self._token=_ACTIVE.set(self);return self
    def consume(self,binding,context_sha,arguments_sha):
        _module_verify()
        core,_,_,_,_=_core()
        core.packer._DECODER_FUNCTIONS['_identity_api'](self.owner.decoder)[6](self.owner)
        if (self._receiver!=(id(self),id(self.collection),id(self.owner),id(self.permission)) or self._state!='active' or _ACTIVE.get() is not self or threading.get_ident()!=self._thread or _task()!=self._task):
            raise NativeBudgetHeld('exact live thread/task native scope required')
        p=self.permission
        if type(p) is NativePermission:
            NativePermission.verify(p,self.owner,p._request);core,kind,verify,guardian,result_state=_core();kind._active_stack(self.owner)
            attempt=p._attempt;backend=p._backend;envelope=p._envelope
        elif type(p) is _OutputPermission:
            attempt=p.attempt;backend=p.backend;envelope=p.envelope
            if (attempt._output_lease!=(id(self.owner),id(attempt),threading.get_ident(),_task(),attempt._pending_sha)
                    or self.owner._status!='complete' or not self.owner._advancing or self.owner._active_thread!=threading.get_ident()):
                raise NativeBudgetHeld('final before-pixels consume lost the owned busy lease')
        else:raise NativeBudgetHeld('exact closed actual call permission required')
        if binding is not attempt._renderer_binding or backend is None or envelope is None:
            raise NativeBudgetHeld('unexpected native invocation in empty/foreign row')
        with p._lock:
            if p._state!='armed':raise NativeBudgetHeld('one armed invocation per actual scope')
            p._state='consuming'
        try:
            ordinal=_backend()[1][3](binding.meter,backend,context_sha256=context_sha,arguments_sha256=arguments_sha)
            p._state='consumed'
            deadlines=[binding.meter.identity['deadline_unix'],attempt._budget._registration.body['deadline_unix']]
            if type(p) is NativePermission:deadlines.append(p._collection._raster_limits.deadline_unix)
            if time.time()>=min(deadlines):raise NativeBudgetHeld('native deadline crossed after durable consume; attempt remains charged')
            return ordinal
        except BaseException:p._state='held';raise
    def __exit__(self,kind,value,tb):
        try:
            if self._receiver!=(id(self),id(self.collection),id(self.owner),id(self.permission)) or self._state!='active' or threading.get_ident()!=self._thread or _task()!=self._task:
                raise NativeBudgetHeld('native scope exit owner/thread/task changed')
            if kind is None:
                if type(self.permission) is NativePermission and not self.permission._receipt['nonempty']:
                    if self.permission._state!='armed':raise NativeBudgetHeld('empty V still requires owning engine acceptance')
                    self.permission._state='empty'
                elif self.permission._state!='consumed':raise NativeBudgetHeld('scope exited without exact durable actual invocation')
                if type(self.permission) is NativePermission:
                    NativePermission.verify(self.permission,self.owner,self.permission._request)
        finally:
            if self._token is not None:_ACTIVE.reset(self._token);self._token=None
            self._state='closed'
            if self.collection is not None:
                with self.collection._lock:self.collection._active.discard(id(self.permission))
        return False

def _native_class_seal(*classes):
    result=[]
    for original in classes:
        for kind in original.__mro__:
            if kind is object:continue
            entries=tuple((name,member,_callable_stamp(member)) for name,member in kind.__dict__.items()
                if callable(member) or isinstance(member,(property,classmethod,staticmethod)))
            module=sys.modules[kind.__module__]
            path=Path(module.__file__).resolve()
            result.append((kind,kind.__new__,entries,path,_sha(path)))
    return tuple(result)

def _verify_native_classes(seal):
    for kind,constructor,entries,path,source_sha in seal:
        if kind.__new__ is not constructor or _sha(path)!=source_sha or any(kind.__dict__.get(n) is not member
                or _callable_stamp(member)!=code for n,member,code in entries):
            raise NativeBudgetHeld('original actual native class/method/source changed')

class _RendererBinding:
    def __init__(self,renderer,meter,limits,original_prepare,effective,native_classes,context_class,*,_construct=None):
        if _construct is not _TOKEN:raise NativeBudgetHeld('closed exact native renderer factory')
        self.renderer=renderer;self.meter=meter;self.limits=limits;self.original_prepare=original_prepare;self.effective=effective
        self._native_classes=native_classes;self._renderer_class=type(renderer);self._context_class=context_class
        self.base_sha=_digest(renderer.identity);self.identity=copy.deepcopy(renderer.identity);self._limits_sha=_digest(asdict(limits))
        self.qualification={'schema':'metered-renderer-capacity-qualification/2','renderer_sha256':self.base_sha,
            'meter_identity':meter.identity,'meter_identity_sha256':meter.identity_sha256,'budget_source_sha256':_sha(__file__)}
        self.prepare=None;self._receiver=(id(self),id(renderer),id(meter),id(limits),id(original_prepare),id(effective))
    def verify(self):
        _module_verify();_backend();_verify_native_classes(self._native_classes)
        if (type(self) is not _RendererBinding or _shadow(self) or type(self.renderer) is not self._renderer_class or self._receiver!=(id(self),id(self.renderer),id(self.meter),id(self.limits),id(self.original_prepare),id(self.effective))
                or self._limits_sha!=_digest(asdict(self.limits)) or self.renderer.prepare is not self.prepare or self.renderer.identity!=self.identity
                or self.renderer.qualification_identity!=self.qualification
                or self.effective(self.renderer.F)!=self.identity['bundle_manifest']['effective_configuration']):
            raise NativeBudgetHeld('actual native renderer instrumentation/identity/configuration changed')
        _backend()[0][0]._guard(self.meter)

def _build_metered_renderer(path,F,*,run_id,max_calls,deadline_unix,meter_limits,budget_limits,**renderer_options):
    """Construct the exact native v9 renderer; charge only immediately before pixels."""
    _module_verify();originals,methods=_backend()
    if type(budget_limits) is not NativeBudgetLimits:raise NativeBudgetHeld('exact budget limits required')
    NativeBudgetLimits.checked(budget_limits)
    from policy_colour_v9 import runtime as native
    ledger_path=Path(path).resolve()
    native_source_path,source_sha,getter,code=_source_getter(native,'native_meter_binding')
    classes=getter()
    if type(classes) is not tuple or len(classes)!=2:raise NativeBudgetHeld('closed actual native renderer/context authority required')
    ColourNativeRenderer,ColourGeometryContext=classes
    if native.ColourNativeRenderer is not ColourNativeRenderer or native.ColourGeometryContext is not ColourGeometryContext:
        raise NativeBudgetHeld('actual original native class exports changed')
    from training_renderer import effective_configuration
    renderer=ColourNativeRenderer(F,**renderer_options)
    _literal(renderer.identity,budget_limits.max_literal_bytes)
    meter=originals[6](ledger_path,run_id=run_id,renderer_sha256=_digest(renderer.identity),max_calls=max_calls,deadline_unix=deadline_unix,limits=meter_limits)
    try:
        if meter.path!=ledger_path:
            raise NativeBudgetHeld('actual factory meter differs from the caller intended ledger path')
        original_prepare=renderer.prepare
        binding=_construct('renderer',renderer,meter,budget_limits,original_prepare,effective_configuration,
            _native_class_seal(ColourNativeRenderer,ColourGeometryContext),ColourGeometryContext)
        @wraps(original_prepare)
        def prepare(*args,**kwargs):
            _RendererBinding.verify(binding);context=original_prepare(*args,**kwargs)
            if type(context) is not binding._context_class:raise NativeBudgetHeld('actual exact native prepared context required')
            native_render=context.render
            if type(native_render) is not types.MethodType or native_render.__self__ is not context:
                raise NativeBudgetHeld('actual native render receiver required')
            context_sha=_digest({'renderer_sha256':binding.base_sha,'source_sha256':context.original_sha256,'source_id':context.source_id})
            @wraps(native_render)
            def render(*calls,**options):
                _RendererBinding.verify(binding)
                if context.render is not render or _digest(context.identity)!=binding.base_sha:
                    raise NativeBudgetHeld('actual prepared context instrumentation changed')
                serialization_error=None
                try:
                    _literal({'args':calls,'kwargs':options},binding.limits.max_literal_bytes)
                    args_sha=_digest({'args':calls,'kwargs':options})
                except (TypeError,ValueError,NativeBudgetHeld) as error:args_sha=None;serialization_error=error
                scope=_ACTIVE.get()
                if scope is None:methods[0](meter,context_sha256=context_sha,arguments_sha256=args_sha)
                elif type(scope) is _ExecutionScope:_ExecutionScope.consume(scope,binding,context_sha,args_sha)
                else:raise NativeBudgetHeld('injected native scope refused')
                # Recheck immediately before original native body. Late durable U
                # remains charged; no refund and no post-deadline pixels.
                deadline=meter.identity['deadline_unix']
                if scope is not None:
                    attempt=scope.permission._attempt if type(scope.permission) is NativePermission else scope.permission.attempt
                    deadline=min(deadline,attempt._budget._registration.body['deadline_unix'])
                    if type(scope.permission) is NativePermission:deadline=min(deadline,scope.permission._collection._raster_limits.deadline_unix)
                if time.time()>=deadline:raise NativeBudgetHeld('absolute native deadline reached after acknowledgment')
                if isinstance(serialization_error,NativeBudgetHeld):raise serialization_error
                return native_render(*calls,**options)
            context.render=render;return context
        binding.prepare=prepare;renderer.prepare=prepare;renderer.qualification_identity=copy.deepcopy(binding.qualification)
        _RendererBinding.verify(binding)
        with _RENDERER_LOCK:_RENDERERS[id(renderer)]=binding
        return renderer,meter
    except BaseException:
        methods[6](meter)
        raise


def metered_renderer(path,F,*,run_id,max_calls,deadline_unix,meter_limits,budget_limits,**renderer_options):
    """Reserve one explicit live renderer slot BEFORE construction/retention."""
    global _RENDERER_CAP
    _module_verify();originals,methods=_backend()
    if type(budget_limits) is not NativeBudgetLimits or type(meter_limits) is not originals[1]:
        raise NativeBudgetHeld('exact explicit native renderer and ledger limits required')
    NativeBudgetLimits.checked(budget_limits);originals[1].checked(meter_limits)
    if (type(max_calls) is not int or max_calls<=0 or type(deadline_unix) is not int or time.time()>=deadline_unix
            or type(run_id) is not str or not 0<len(run_id)<=256):
        raise NativeBudgetHeld('fixed positive native count/deadline/run before construction required')
    if Path(path).exists():raise FileExistsError('existing native ledger never reset/reused')
    reservation=object()
    with _RENDERER_LOCK:
        count=len(_RENDERERS)+len(_RENDERER_PENDING)
        if count==0:_RENDERER_CAP=budget_limits.max_live_renderers
        if budget_limits.max_live_renderers!=_RENDERER_CAP or count>=_RENDERER_CAP:
            raise NativeBudgetHeld('fixed process live-renderer cap exceeded before constructor')
        _RENDERER_PENDING.add(reservation)
    try:
        return _build_metered_renderer(path,F,run_id=run_id,max_calls=max_calls,deadline_unix=deadline_unix,
            meter_limits=meter_limits,budget_limits=budget_limits,**renderer_options)
    finally:
        with _RENDERER_LOCK:_RENDERER_PENDING.discard(reservation)


def _construct(kind,*args,**kwargs):
    cls,new,init=_CONSTRUCTORS[kind]
    result=new(cls);init(result,*args,**kwargs,_construct=_TOKEN);return result

def _make_failure_ack_registry():
    """Small immutable acknowledgement seals; no owner graphs/images retained."""
    kind=NativeAttemptBudget;commit=kind.commit_scored_failure;records=weakref.WeakKeyDictionary();lock=threading.RLock()
    def metadata(value,cap):
        if type(value) is not kind or _shadow(value):raise NativeBudgetHeld('exact acknowledged attempt receiver required')
        if type(value._pending) is not dict or type(value._failure_receipt) is not dict:
            raise NativeBudgetHeld('literal acknowledged reservation/receipt required')
        _literal(value._pending,cap);_literal(value._failure_receipt,cap)
        if (type(value._receiver) is not tuple or any(type(v) is not int for v in value._receiver)
                or value._receiver!=(id(value),id(value._budget),id(value._owner),id(value._episode),
                    id(value._bundle),id(value._renderer_binding),id(value._output_lock))
                or type(value._key) is not tuple or len(value._key)!=3
                or type(value._key[0]) is not str or type(value._key[1]) is not str or type(value._key[2]) is not int
                or type(value._ordinal) is not int or value._ordinal not in (0,1) or type(value._role) is not str or value._role!='editor'
                or not _hash(value._source) or not _hash(value._component)
                or not _hash(value._pending_sha) or not _hash(value._failure_receipt_sha)
                or value._key!=(value._pending.get('episode_id'),value._role,value._ordinal)
                or type(value._episode_methods) is not tuple or len(value._episode_methods)!=4
                or any(type(f) is not types.FunctionType for f in value._episode_methods)):
            raise NativeBudgetHeld('unchanged literal acknowledged failure metadata required')
        if (value._pending_sha!=_digest(value._pending) or value._pending.get('ordinal')!=value._ordinal+1
                or value._failure_receipt_sha!=value._failure_receipt.get('receipt_sha256')
                or _digest({k:v for k,v in value._failure_receipt.items() if k!='receipt_sha256'})!=value._failure_receipt_sha):
            raise NativeBudgetHeld('acknowledged pending/failure receipt seal changed')
        return (value._receiver,value._key,value._source,value._component,value._ordinal,value._role,
            value._pending_sha,_canonical(value._pending),value._failure_receipt_sha,value._episode_methods,id(value._episode_class))
    def register(value):
        frame=sys._getframe(1)
        if frame.f_code is not commit.__code__ or frame.f_globals is not commit.__globals__ or frame.f_locals.get('self') is not value:
            raise NativeBudgetHeld('only the exact successful failure commit can register acknowledgement')
        cap=value._budget._limits.max_literal_bytes;seal=metadata(value,cap)
        with lock:
            if value in records:raise NativeBudgetHeld('failure acknowledgement already registered')
            records[value]=(cap,seal)
    def read(value):
        if type(value) is not kind:raise NativeBudgetHeld('exact acknowledged attempt required before registry lookup')
        with lock:entry=records.get(value)
        if entry is None:raise NativeBudgetHeld('actual committed failure acknowledgement required')
        cap,seal=entry
        if metadata(value,cap)!=seal:raise NativeBudgetHeld('acknowledged failure receiver/method/reservation changed')
        return json.loads(seal[7]),seal[8],seal[10],seal[9]
    return register,read

def _callable_stamp(value):
    if isinstance(value,(classmethod,staticmethod)):
        return (id(value),value,_callable_stamp(value.__func__))
    if isinstance(value,property):
        return (id(value),value,tuple(None if f is None else _callable_stamp(f) for f in (value.fget,value.fset,value.fdel)))
    code=getattr(value,'__code__',None);defaults=getattr(value,'__defaults__',None);kw=getattr(value,'__kwdefaults__',None)
    return (id(value),value,id(code),code,id(defaults),defaults,id(kw),kw,
        None if kw is None else tuple((k,id(v),v) for k,v in kw.items()))

def _binding():
    classes=(NativeBudget,NativeBudgetLimits,NativeAttemptBudget,NativeCollectionPermit,NativePermission,
        _Registration,_OutputPermission,_ExecutionScope,_RendererBinding,NativeBudgetHeld)
    names=('_callable_stamp','_canonical','_shadow','_digest','_sha','_hash','_task','_literal','_codes','_source_getter','_capture_backend',
        '_backend','_core','_episode','read_registration','reserve_collection','metered_renderer','_build_metered_renderer',
        '_request_receipt','_construct','_native_class_seal','_verify_native_classes','_binding','_module_verify','function_binding','continuation_binding','scored_failure_binding',
        '_make_failure_ack_registry','_FAILURE_ACK_REGISTER','_FAILURE_ACK_READ')
    return (tuple(id(c) for c in classes),tuple((id(c),n,_callable_stamp(v)) for c in classes
        for n,v in c.__dict__.items() if callable(v) or isinstance(v,(property,classmethod,staticmethod))),
        tuple((n,_callable_stamp(globals()[n])) for n in names),tuple((id(c),id(c.__new__)) for c in classes),
        id(_ACTIVE),id(_LOCK_FACTORY),_LOCK_TYPE,id(_BACKEND),id(_CONSTRUCTORS),
        id(_RENDERERS),id(_RENDERER_LOCK),id(_RENDERER_PENDING))

def _module_verify():
    if _SOURCE_SHA!=_sha(__file__) or _BINDING!=_binding():raise NativeBudgetHeld('native wrapper source/classes/constructors/functions changed')
    _backend()

def function_binding():
    _module_verify();return _BINDING

def continuation_binding():
    # Top-level zero-argument code is authenticated by the core before calling.
    # Invoke ORIGINAL guardian, never a replaceable public alias.
    _ORIGINAL_GUARDIAN()
    return _CONTINUATION_API

def scored_failure_binding():
    """Passive original source metadata for the closed durable consumer."""
    _module_verify()
    return (NativeAttemptBudget,NativeAttemptBudget._failure_for_episode)

_ORIGINAL_GUARDIAN=_module_verify
_CONTINUATION_API=((NativeAttemptBudget,NativeCollectionPermit,NativePermission,reserve_collection,function_binding),
    (NativeAttemptBudget.verify,NativeCollectionPermit.verify,NativeCollectionPermit.permission_for,
     NativeCollectionPermit.execution_scope,NativeCollectionPermit.finish,NativeCollectionPermit.abort,
     NativePermission.verify,NativePermission.arm))
_CONSTRUCTORS={name:(cls,cls.__new__,cls.__init__) for name,cls in (
    ('registration',_Registration),('budget',NativeBudget),('attempt',NativeAttemptBudget),
    ('permission',NativePermission),('collection',NativeCollectionPermit),('output',_OutputPermission),
    ('scope',_ExecutionScope),('renderer',_RendererBinding))}
_FAILURE_ACK_REGISTER,_FAILURE_ACK_READ=_make_failure_ack_registry()
_SOURCE_SHA=_sha(__file__)
_BINDING=_binding()
