"""Core §§3.3,3.5,7,14: truthful source/request identity for four generated roots.

No original program, SFT index/cache, semantic admission, model state transfer,
sampling, reward or optimizer is created here. Every actual generation still
requires its own durable pre-generation policy reservation/native authority.
"""
import copy
import dis
import ast
import dataclasses as _dataclasses
import reprlib as _reprlib
from dataclasses import asdict,dataclass
import hashlib
import json
import sys
import math
from pathlib import Path
import threading
import time
import types
import weakref

import torch
from action_units_v2 import canonical,digest
from action_units_v2.contract import require_sha
from policy_decoder_v1 import MemoryBank

_TOKEN=object();_LOCK=threading.RLock
_MEMORY_VERIFY=MemoryBank.verify


class GeneratedTransportHeld(ValueError):pass


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _bounded_manifest(path,cap):
    with Path(path).open('rb') as stream:raw=stream.read(cap+1)
    if len(raw)>cap:raise GeneratedTransportHeld('manifest byte bound before parse/hash')
    return raw
def _shadow(value):
    return bool(set(value.__dict__)&{n for n,v in type(value).__dict__.items()
        if callable(v) or isinstance(v,(property,staticmethod,classmethod))})


@dataclass(frozen=True)
class GeneratedTransportLimits:
    max_manifest_bytes:int
    max_request_bytes:int
    max_observation_bytes:int
    max_payload_nodes:int
    max_payload_depth:int
    max_live_groups:int
    max_live_origins:int
    max_live_owners:int
    max_source_pixels:int
    deadline_unix:int

    def checked(self):
        if any(type(v) is not int or v<=0 for v in asdict(self).values()):
            raise GeneratedTransportHeld('explicit positive generated transport bounds required')
        if time.time()>=self.deadline_unix:raise GeneratedTransportHeld('generated transport deadline expired')


def _literal(value,limits,cap):
    nodes=size=0;active=set()
    def walk(v,depth):
        nonlocal nodes,size
        nodes+=1
        if nodes>limits.max_payload_nodes or depth>limits.max_payload_depth:
            raise GeneratedTransportHeld('generated literal node/depth bound exceeded')
        if type(v) is str:size+=6*len(v)+2
        elif type(v) is int:
            if v.bit_length()>4096:raise GeneratedTransportHeld('generated integer bound exceeded')
            size+=max(1,v.bit_length())+2
        elif type(v) is float and math.isfinite(v):size+=32
        elif type(v) in (bool,type(None)):size+=5
        elif type(v) in (tuple,list,dict):
            if id(v) in active:raise GeneratedTransportHeld('cyclic generated literal')
            active.add(id(v));size+=len(v)+2
            if type(v) is dict:
                for k,x in v.items():
                    if type(k) is not str:raise GeneratedTransportHeld('generated string keys required')
                    walk(k,depth+1);walk(x,depth+1)
            else:
                for x in v:walk(x,depth+1)
            active.remove(id(v))
        else:raise GeneratedTransportHeld('closed request/source literals only')
        if size>cap:raise GeneratedTransportHeld('generated literal bytes exceeded before copy')
    walk(value,0)


def _registries():
    # Only pinned original factory/method frames may access mutable authority.
    # No external helper returns the registry or permits caller enrollment.
    groups=weakref.WeakKeyDictionary();origins=weakref.WeakKeyDictionary();owners=weakref.WeakKeyDictionary();lock=_LOCK()
    allowed=None;closed_kinds=None;module_path=Path(__file__).resolve()
    bootstrap=compile(module_path.read_bytes(),str(module_path),'exec',dont_inherit=True)
    def guard(operation):
        caller=sys._getframe(2)
        if allowed is None or caller.f_globals is not globals() or not any(caller.f_code is code for code in allowed[operation]):
            raise GeneratedTransportHeld('original closed generated factory/method frame required')
    def enroll(value,kind,sealed):
        guard('enroll')
        if kind in closed_kinds and type(value) is not closed_kinds[kind]:raise GeneratedTransportHeld('exact closed generated registration type required')
        with lock:
            target=groups if kind=='group' else owners if kind=='owner' else origins
            if value in target:raise GeneratedTransportHeld('generated receiver already registered')
            if kind=='group':
                cap=min([value._limits.max_live_groups,*[r['limits_values']['max_live_groups'] for r in groups.values()]])
                if len(groups)>=cap:raise GeneratedTransportHeld('aggregate live generated group bound exceeded')
            target[value]=sealed
    def read(value,kind):
        guard('read')
        if kind in closed_kinds and type(value) is not closed_kinds[kind]:raise GeneratedTransportHeld('exact closed generated receiver before registry lookup required')
        with lock:
            target=groups if kind=='group' else owners if kind=='owner' else origins
            if kind=='owner':return target.get(value)
            if value not in target:raise GeneratedTransportHeld('original closed generated receiver required')
            return target[value]
    def release(value):
        guard('release')
        with lock:
            state=groups.pop(value,None)
            if state is None:raise GeneratedTransportHeld('generated group already closed')
            for origin in tuple(state['origins'].values()):
                record=origins.pop(origin,None)
                if record is not None:
                    owner=None if record['owner'] is None else record['owner']()
                    if owner is not None:owners.pop(owner,None)
                    origin._memory=None;origin._episode=None
            state['origins'].clear()
    def codes(code):
        return {code,*[nested for c in code.co_consts if type(c) is types.CodeType for nested in codes(c)]}
    def seal():
        nonlocal allowed,closed_kinds
        caller=sys._getframe(1)
        if (allowed is not None or caller.f_globals is not globals() or caller.f_code!=bootstrap
                or getattr(globals().get('__spec__'),'_initializing',None) is not True):
            raise GeneratedTransportHeld('one actual generated module completion pin required')
        closed_kinds={'group':GeneratedGroup,'origin':GeneratedObservation}
        methods=[v for kind in (GeneratedGroup,GeneratedObservation) for v in kind.__dict__.values() if type(v) is types.FunctionType]
        allowed={'read':set().union(codes(owner_origin.__code__),*(codes(v.__code__) for v in methods)),
            'enroll':{GeneratedGroup.__init__.__code__,GeneratedObservation.__init__.__code__,GeneratedObservation.bind_owner.__code__},
            'release':{GeneratedGroup.close.__code__}}
    return enroll,read,release,seal


_ENROLL,_READ,_RELEASE,_SEAL=_registries()


def _factory_frame(function):
    caller=sys._getframe(2)
    if caller.f_globals is not globals() or caller.f_code is not function.__code__:
        raise GeneratedTransportHeld('actual original generated factory call frame required')


def _owner_factory_frame():
    core,kind,verify,result_state,guardian,engine=_core();caller=sys._getframe(2)
    function=kind.__dict__['from_generated'].__func__
    if caller.f_globals is not core.__dict__ or caller.f_code is not function.__code__:
        raise GeneratedTransportHeld('actual source-bound generated continuation factory frame required')


def _capture_dependency_sources():
    root=Path(__file__).resolve().parent.parent
    names=('policy_joint_continuation_v1/continuation.py','policy_joint_continuation_v1/terminal.py',
        'policy_joint_continuation_v1/__init__.py','policy_native_render_budget_v1/__init__.py',
        'policy_native_render_budget_v1/budget.py','policy_render_meter_v2/meter.py')
    rows=[]
    def codes(code):
        return (code,*[x for c in code.co_consts if type(c) is types.CodeType for x in codes(c)])
    paths=tuple(root/name for name in names)+(Path(_reprlib.__file__).resolve(),Path(_dataclasses.__file__).resolve())
    for path in paths:
        with path.open('rb') as stream:raw=stream.read(2**20+1)
        if not 0<len(raw)<=2**20:raise GeneratedTransportHeld('bounded dependency source before metadata compilation required')
        compiled=codes(compile(raw,str(path),'exec',dont_inherit=True))
        layouts={}
        for node in ast.parse(raw).body:
            if not isinstance(node,ast.ClassDef):continue
            fields=tuple(n.target.id for n in node.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name))
            templates=[]
            contents=', '.join(name+'={self.'+name+'!r}' for name in fields)
            bodies=('f"{self.__class__.__qualname__}('+contents+')"',
                    'self.__class__.__qualname__ + f"('+contents+')"')
            for body in bodies:
                text='def __create_fn__():\n def __repr__(self):\n  return '+body+'\n return (__repr__,)'
                template=next(c for c in codes(compile(text,'<string>','exec',dont_inherit=True)) if c.co_name=='__repr__')
                templates.append(template)
            layouts[node.name]=(fields,tuple(templates))
        rows.append((str(path),hashlib.sha256(raw).hexdigest(),types.MappingProxyType({
            qual:tuple(c for c in compiled if c.co_qualname==qual) for qual in {c.co_qualname for c in compiled}}),types.MappingProxyType(layouts)))
    sealed=tuple(rows)
    def read_sources():return sealed
    return read_sources


_DEPENDENCY_SOURCES=_capture_dependency_sources()



def _dataclass_repr_wrapper(function,module,kind):
    """Exact stdlib wrapper plus compile-only source-derived field formatter."""
    source_binding();records=_DEPENDENCY_SOURCES()
    if type(function) is not types.FunctionType:return False
    filename=function.__code__.co_filename
    if type(filename) is not str:return False
    record=next((r for r in records if r[0]==filename and r[0].endswith(('/reprlib.py','/dataclasses.py'))),None)
    stdlib=_reprlib if filename.endswith('/reprlib.py') else _dataclasses
    if record is None or type(stdlib) is not types.ModuleType:return False
    file=stdlib.__dict__.get('__file__')
    if (type(file) is not str or file!=record[0]
            or hashlib.sha256(_bounded_manifest(file,2**20)).hexdigest()!=record[1]
            or function.__globals__ is not stdlib.__dict__ or function.__defaults__ is not None
            or function.__kwdefaults__ is not None or type(function.__code__.co_qualname) is not str
            or sum(function.__code__==c for c in record[2].get(function.__code__.co_qualname,()))!=1
            or type(function.__closure__) is not tuple):return False
    free=dict(zip(function.__code__.co_freevars,(cell.cell_contents for cell in function.__closure__)))
    if set(free) not in ({'repr_running','user_function'},{'fillvalue','repr_running','user_function'}):return False
    if 'fillvalue' in free and (type(free['fillvalue']) is not str or free['fillvalue']!='...'):return False
    generated=free['user_function']
    if (type(free['repr_running']) is not set or type(generated) is not types.FunctionType
            or generated.__globals__ is not module.__dict__ or function.__dict__.get('__wrapped__') is not generated
            or generated.__defaults__ is not None or generated.__kwdefaults__ is not None):return False
    source=module.__dict__.get('__file__');name=kind.__name__;table=kind.__dict__.get('__dataclass_fields__')
    if type(source) is not str or type(name) is not str or type(table) is not dict or any(type(k) is not str for k in table):return False
    owner=next((r for r in records if r[0]==source),None)
    layout=None if owner is None else owner[3].get(name)
    if layout is None or tuple(table)!=layout[0]:return False
    # Compiling two known stdlib formatter spellings executes no function.
    # Templates come from immutable owning-source field names. Full code equality
    # admits Python's large-f-string join optimization without arbitrary CALLs.
    code=generated.__code__
    return any(code.replace(co_firstlineno=template.co_firstlineno,co_linetable=template.co_linetable)==template
        for template in layout[1])


def _passive_dependency(module,relative):
    source_binding()
    if type(relative) is not str or type(module) is not types.ModuleType:raise GeneratedTransportHeld('literal dependency path and exact module required')
    expected=str(Path(__file__).resolve().parent.parent/relative);file=module.__dict__.get('__file__')
    if type(file) is not str or file!=expected:
        raise GeneratedTransportHeld('actual sibling dependency module required before callbacks')
    record=next((r for r in _DEPENDENCY_SOURCES() if r[0]==expected),None)
    if record is None or hashlib.sha256(_bounded_manifest(expected,2**20)).hexdigest()!=record[1]:raise GeneratedTransportHeld('frozen sibling dependency source changed')
    codes=record[2];module_name=relative.removesuffix('/__init__.py').removesuffix('.py').replace('/','.')
    if type(module.__dict__.get('__name__')) is not str or module.__dict__['__name__']!=module_name:raise GeneratedTransportHeld('exact sibling module namespace required')
    for name,function in tuple(module.__dict__.items()):
        if type(function) is types.FunctionType:
            if type(function.__module__) is not str:raise GeneratedTransportHeld('literal function namespace required before comparison')
            if function.__module__!=module_name:continue
            if (function.__globals__ is not module.__dict__ or function.__code__.co_filename!=expected
                    or sum(function.__code__==code for code in codes.get(function.__code__.co_qualname,()))!=1):
                raise GeneratedTransportHeld('actual original dependency function code required before callbacks')
    for kind in tuple(module.__dict__.values()):
        if type(kind) is not type:continue
        if type(kind.__module__) is not str:raise GeneratedTransportHeld('literal class namespace required before comparison')
        if kind.__module__!=module_name:continue
        for name,member in kind.__dict__.items():
            if type(member) in (staticmethod,classmethod):functions=(member.__func__,)
            elif type(member) is property:functions=tuple(f for f in (member.fget,member.fset,member.fdel) if f is not None)
            elif type(member) is types.FunctionType:functions=(member,)
            else:
                if callable(member):raise GeneratedTransportHeld('foreign dependency method descriptor before callback')
                continue
            for function in functions:
                if type(function.__module__) is not str:raise GeneratedTransportHeld('literal method namespace required before comparison')
                if function.__module__!=module_name:continue
                if type(function.__code__.co_filename) is not str or type(function.__code__.co_qualname) is not str:raise GeneratedTransportHeld('literal code origin required before comparison')
                if name=='__repr__' and '__dataclass_fields__' in kind.__dict__ and _dataclass_repr_wrapper(function,module,kind):continue
                if function.__code__.co_filename=='<string>' and '__dataclass_fields__' in kind.__dict__:
                    continue  # Existing original guardian seals generated dataclass method receivers.
                if (function.__globals__ is not module.__dict__ or function.__code__.co_filename!=expected
                        or sum(function.__code__==code for code in codes.get(function.__code__.co_qualname,()))!=1):
                    raise GeneratedTransportHeld('actual original dependency method code required before callbacks')
    return codes


def _source_function(module,name,relative,*,closure=False,code_name=None):
    codes=_passive_dependency(module,relative);function=module.__dict__.get(name)
    if (type(function) is not types.FunctionType or function.__globals__ is not module.__dict__
            or function.__defaults__ is not None or function.__kwdefaults__ is not None
            or (function.__closure__ is not None)!=closure
            or function.__code__.co_name!=(code_name or name)
            or sum(function.__code__==code for code in codes.get(function.__code__.co_qualname,()))!=1):
        raise GeneratedTransportHeld('original source-defined dependency getter/guardian required before callback')
    return function


def _core():
    from policy_joint_continuation_v1 import terminal,continuation
    import policy_joint_continuation_v1 as public
    _source_function(public,'__getattr__','policy_joint_continuation_v1/__init__.py')
    getter=_source_function(terminal,'_core_binding','policy_joint_continuation_v1/terminal.py',closure=True,code_name='core_binding')
    _source_function(terminal,'_module_verify','policy_joint_continuation_v1/terminal.py')
    guardian=_source_function(continuation,'module_verify','policy_joint_continuation_v1/continuation.py')
    kind=continuation.__dict__.get('JointAttempt')
    if (type(kind) is not type or 'JointAttempt' in public.__dict__ and public.__dict__['JointAttempt'] is not kind
            or continuation.__dict__.get('_JOINT_ATTEMPT_CLASS') is not kind
            or continuation.__dict__.get('_MODULE_VERIFY') is not guardian):
        raise GeneratedTransportHeld('original exported continuation class/guardian aliases required')
    result=getter()
    if result[0] is not continuation or result[1] is not kind or result[4] is not guardian:
        raise GeneratedTransportHeld('source-bound original continuation authority differs')
    return result


def _native():
    from policy_native_render_budget_v1 import budget
    from policy_render_meter_v2 import meter
    import policy_native_render_budget_v1 as public
    _passive_dependency(public,'policy_native_render_budget_v1/__init__.py')
    guardian=_source_function(budget,'_module_verify','policy_native_render_budget_v1/budget.py')
    _passive_dependency(meter,'policy_render_meter_v2/meter.py')
    for name in ('NativeBudget','NativeAttemptBudget','NativeBudgetLimits'):
        kind=budget.__dict__.get(name)
        if type(kind) is not type or public.__dict__.get(name) is not kind:
            raise GeneratedTransportHeld('original exported native class required before callbacks')
    guardian()
    return budget


class GeneratedGroup:
    def __init__(self,path,manifest_sha,body,components,limits,*,_construct=None):
        source_binding();_factory_frame(read_generated_group)
        if _construct is not _TOKEN:raise GeneratedTransportHeld('use bounded generated request loader')
        self._path=path;self._manifest_sha=manifest_sha;self._body=copy.deepcopy(body)
        self._components=copy.deepcopy(components);self._limits=limits;self._lock=_LOCK()
        self._receiver=(id(self),id(path),id(limits),id(self._lock));self._closed=False
        _ENROLL(self,'group',{'body':canonical(body),'components':canonical(components),'limits':limits,
            'receiver':self._receiver,'origins':{},'selection':None,'selection_sha':None,
            'limits_values':asdict(limits),'manifest_sha':manifest_sha,'path':str(path),'path_kind':type(path)})

    def verify(self):
        source_binding();state=_READ(self,'group')
        if (type(self) is not GeneratedGroup or _shadow(self) or self._closed
                or self._receiver!=(id(self),id(self._path),id(self._limits),id(self._lock))
                or state['receiver']!=self._receiver or self._limits is not state['limits']
                or type(self._path) is not state['path_kind'] or str(self._path)!=state['path']
                or self._manifest_sha!=state['manifest_sha']
                or any(type(getattr(self._limits,k)) is not int or getattr(self._limits,k)!=v for k,v in state['limits_values'].items())):
            raise GeneratedTransportHeld('generated group/path/hash/limits/receiver binding changed')
        GeneratedTransportLimits.checked(self._limits)
        _literal(self._body,self._limits,self._limits.max_manifest_bytes)
        _literal(self._components,self._limits,self._limits.max_observation_bytes)
        if (canonical(self._body)!=state['body'] or canonical(self._components)!=state['components']
                or hashlib.sha256(_bounded_manifest(self._path,self._limits.max_manifest_bytes)).hexdigest()!=state['manifest_sha']):
            raise GeneratedTransportHeld('generated group source/request/component bytes changed')

    def receipt(self):
        GeneratedGroup.verify(self);state=_READ(self,'group')
        return {'schema':'generated-group-request-receipt/1','manifest_sha256':self._manifest_sha,
            **copy.deepcopy(self._body),'component_sha256_by_role':copy.deepcopy(self._components),
            'repair_subset':None if state['selection'] is None else list(state['selection']),
            'repair_selection_sha256':state['selection_sha'],'training_admitted':False,
            'original_human_program_present':False}

    def declare_repairs(self,candidate_indices,selection_receipt_sha256):
        GeneratedGroup.verify(self);require_sha(selection_receipt_sha256,'actual frozen repair selection')
        if (type(candidate_indices) is not tuple or not candidate_indices
                or any(type(i) is not int or not 0<=i<4 for i in candidate_indices)
                or tuple(sorted(set(candidate_indices)))!=candidate_indices):
            raise GeneratedTransportHeld('explicit ordered nonempty subset of four roots required')
        with self._lock:
            state=_READ(self,'group')
            if state['selection'] is not None:raise GeneratedTransportHeld('repair subset already declared')
            state['selection']=candidate_indices;state['selection_sha']=selection_receipt_sha256
        return {'group_id':self._body['group_id'],'candidate_indices':list(candidate_indices),
            'candidate_ids':[self._body['candidate_ids'][i] for i in candidate_indices],
            'selection_receipt_sha256':selection_receipt_sha256}

    def observe(self,candidate_index,episode,ticket,memory,*,upstream_receipt_sha256):
        GeneratedGroup.verify(self);require_sha(upstream_receipt_sha256,'actual own-context receipt')
        if (type(candidate_index) is not int or not 0<=candidate_index<4 or type(memory) is not MemoryBank
                or _shadow(memory) or type(ticket) is not dict):
            raise GeneratedTransportHeld('exact candidate slot, live episode/ticket and independent own bank required')
        _MEMORY_VERIFY(memory);native=_native();kind,state,pending,methods=native._episode(episode)
        core_ticket={k:v for k,v in ticket.items() if k!='checkpoint'}
        if core_ticket!=pending:raise GeneratedTransportHeld('actual current pre-generation ticket required')
        ordinal=pending['ordinal']-1;role=memory.role;body=self._body
        if (role not in ('editor','reference') or ordinal not in (0,1)
                or memory.component_sha256!=self._components[role]
                or memory.source_sha256!=(body['source_sha256'],)
                or state['binding']['source_sha256']!=body['source_sha256']
                or state['binding']['source_id']!=body['source_id']
                or state['binding']['request_sha256']!=body['request_sha256']
                or state['binding']['policy_identity_sha256']!=self._components['editor']):
            raise GeneratedTransportHeld('actual source/request/role/component policy episode binding differs')
        literal={'schema':'generated-observation-origin/1','manifest_sha256':self._manifest_sha,
            **{k:copy.deepcopy(body[k]) for k in ('group_id','source_id','pair_id','family_id',
                'source_record_sha256','source_qualification_receipt_sha256','source_sha256','request_sha256','source_kind')},
            'candidate_index':candidate_index,'candidate_id':body['candidate_ids'][candidate_index],
            'native_ordinal':ordinal,'durable_ordinal':ordinal+1,'episode_id':pending['episode_id'],
            'reservation_id':pending['reservation_id'],'role':role,'component_sha256':memory.component_sha256,
            'context_sha256':memory.context_sha256,'upstream_receipt_sha256':upstream_receipt_sha256}
        _literal(literal,self._limits,self._limits.max_observation_bytes)
        with self._lock:
            enrolled=_READ(self,'group');key=(candidate_index,role,ordinal)
            if ordinal and (enrolled['selection'] is None or candidate_index not in enrolled['selection']):
                raise GeneratedTransportHeld('actual repair outside explicitly declared subset')
            if key in enrolled['origins']:raise GeneratedTransportHeld('candidate role/ordinal observation already allocated')
            if len(enrolled['origins'])>=self._limits.max_live_origins:
                raise GeneratedTransportHeld('live generated origin bound exceeded')
            other=enrolled['origins'].get((candidate_index,'editor' if role=='reference' else 'reference',ordinal))
            if other is not None:
                a=GeneratedObservation.receipt(other)
                if any(a[k]!=literal[k] for k in ('episode_id','reservation_id','context_sha256','source_sha256')):
                    raise GeneratedTransportHeld('independent reference must bind same candidate reservation/conditioning')
            # A single durable reservation cannot impersonate another sibling.
            if any(r._body['episode_id']==literal['episode_id'] and r._body['candidate_index']!=candidate_index
                    for r in enrolled['origins'].values()):
                raise GeneratedTransportHeld('one actual episode per distinct root candidate required')
            origin=GeneratedObservation(self,episode,pending,memory,literal,_construct=_TOKEN)
            enrolled['origins'][key]=origin
            return origin

    def root_scores(self):
        """Actual completed four-root publication; utilities remain external."""
        GeneratedGroup.verify(self);state=_READ(self,'group');actor_scores=[];reference_scores=[];receipts=[]
        core,kind,verify,result_state,guardian,engine=_core();native=_native()
        for index in range(4):
            row={}
            for role in ('editor','reference'):
                origin=state['origins'].get((index,role,0))
                if origin is None:raise GeneratedTransportHeld('complete four-root actor/reference cohort required')
                record=_READ(origin,'origin');owner=None if record['owner'] is None else record['owner']()
                if owner is None or type(owner) is not kind:raise GeneratedTransportHeld('actual live generated publication required')
                core.packer._DECODER_FUNCTIONS['integrity_checkpoint'](owner.decoder)
                verify(owner);GeneratedObservation.verify(origin,owner)
                if (owner._status!='complete' or owner._advancing or type(owner._result) is not dict
                        or owner._terminal_seal!=result_state(owner._result)
                        or owner._result.get('restored_original_calls') is not None):
                    raise GeneratedTransportHeld('actual unchanged generated whole-trace terminal required')
                native.NativeAttemptBudget.verify(owner._native_budget,owner)
                if role=='editor' and owner._native_budget._output not in ('complete','failure_complete'):
                    raise GeneratedTransportHeld('all actual generated roots must durably execute or commit failure')
                row[role]={'origin':GeneratedObservation.receipt(origin),'terminal':owner._result['terminal'],
                    'executable':owner._result['executable'],'trace_sha256':owner._result['trace']['trace_sha256'],
                    'reservation_id':origin._body['reservation_id']}
                (actor_scores if role=='editor' else reference_scores).append(owner._result['scores']['whole_log_prob'])
            if row['editor']['trace_sha256']!=row['reference']['trace_sha256']:
                raise GeneratedTransportHeld('actual own-reference root trace differs')
            receipts.append(row)
        return {'actor_whole_log_prob':torch.stack(actor_scores),'reference_whole_log_prob':torch.stack(reference_scores),
            'origins_and_outcomes':receipts,'group_id':self._body['group_id'],'candidate_ids':list(self._body['candidate_ids']),
            'root_population':4,'dropped_candidates':0,'source_qualified_by_transport':False,'training_admitted':False}

    def close(self):
        # Disposal grants no publication. Authenticate original receiver/source,
        # then release recorded references even after work expiry/data drift.
        source_binding();state=_READ(self,'group')
        if type(self) is not GeneratedGroup or _shadow(self) or state['receiver']!=self._receiver:
            raise GeneratedTransportHeld('original registered group receiver required for cleanup')
        if any((r:=_READ(o,'origin'))['owner'] is not None and r['owner']() is not None
                and r['owner']()._status not in ('closed','held') for o in state['origins'].values()):
            raise GeneratedTransportHeld('close actual live generated owners before group transport')
        _RELEASE(self);self._closed=True


class GeneratedObservation:
    def __init__(self,group,episode,pending,memory,body,*,_construct=None):
        source_binding();_factory_frame(GeneratedGroup.observe)
        if _construct is not _TOKEN:raise GeneratedTransportHeld('use actual group observation factory')
        self._group=group;self._episode=episode;self._pending=copy.deepcopy(pending);self._memory=memory
        self._body=copy.deepcopy(body);self._receiver=(id(self),id(group),id(episode),id(memory))
        _ENROLL(self,'origin',{'body':canonical(body),'pending':canonical(pending),'receiver':self._receiver,
            'state':'fresh','owner':None})

    def verify(self,owner=None):
        source_binding();state=_READ(self,'origin')
        GeneratedGroup.verify(self._group)
        _literal(self._body,self._group._limits,self._group._limits.max_observation_bytes)
        _literal(self._pending,self._group._limits,self._group._limits.max_observation_bytes)
        if (type(self) is not GeneratedObservation or _shadow(self)
                or self._receiver!=(id(self),id(self._group),id(self._episode),id(self._memory))
                or state['receiver']!=self._receiver or canonical(self._body)!=state['body']
                or canonical(self._pending)!=state['pending'] or state['state']=='held'):
            state['state']='held'
            raise GeneratedTransportHeld('exact sealed generated observation receiver required')
        GeneratedGroup.verify(self._group)
        memory=self._memory;body=self._body
        if (type(memory) is not MemoryBank or memory.role!=body['role']
                or memory.component_sha256!=body['component_sha256'] or memory.context_sha256!=body['context_sha256']
                or memory.source_sha256!=(body['source_sha256'],)):
            state['state']='held'
            raise GeneratedTransportHeld('generated observation own-memory identity changed')
        if owner is not None and (state['owner'] is None or state['owner']() is not owner
                or owner.memory is not memory or owner._generated_origin is not self
                or owner.original_program_sha256 is not None or owner.pair_id!=body['pair_id']):
            state['state']='held'
            raise GeneratedTransportHeld('exact generated owner/origin/candidate association required')

    def receipt(self):
        GeneratedObservation.verify(self);return copy.deepcopy(self._body)

    def verify_constructor(self,pair_id,memory):
        GeneratedObservation.verify(self);state=_READ(self,'origin')
        if state['state']!='constructing' or memory is not self._memory or pair_id!=self._body['pair_id']:
            raise GeneratedTransportHeld('only actual reserved generated factory can construct original-free owner')

    def prepare_owner(self,memory,source_pixels,generator):
        _owner_factory_frame()
        GeneratedObservation.verify(self);state=_READ(self,'origin');body=self._body
        if (state['state']!='fresh' or memory is not self._memory or type(source_pixels) is not int
                or not 0<source_pixels<=self._group._limits.max_source_pixels):
            raise GeneratedTransportHeld('fresh exact bounded observation owner required')
        native=_native();kind,current,pending,methods=native._episode(self._episode)
        if canonical(pending)!=_READ(self,'origin')['pending']:
            raise GeneratedTransportHeld('current actual reservation changed before generated construction')
        group_state=_READ(self._group,'group')
        live=sum(r['owner'] is not None and r['owner']() is not None and r['owner']()._status not in ('closed','held')
            for o in group_state['origins'].values() for r in (_READ(o,'origin'),))
        if live>=self._group._limits.max_live_owners:raise GeneratedTransportHeld('live generated owner bound exceeded')
        if body['role']=='editor':
            if type(generator) is not torch.Generator:raise GeneratedTransportHeld('one declared actual editor generator required')
            mode={'generator':generator}
        else:
            if generator is not None:raise GeneratedTransportHeld('reference cannot sample or reuse actor generator')
            actor_origin=group_state['origins'].get((body['candidate_index'],'editor',body['native_ordinal']))
            if actor_origin is None:raise GeneratedTransportHeld('actual same-candidate sampled editor required before replay')
            record=_READ(actor_origin,'origin');actor=None if record['owner'] is None else record['owner']()
            core,kind,verify,result_state,guardian,engine=_core()
            if actor is None or type(actor) is not kind:raise GeneratedTransportHeld('actual live sampled owner required')
            verify(actor)
            if (actor._status!='complete' or actor._advancing or type(actor._result) is not dict
                    or actor._terminal_seal!=result_state(actor._result)):
                raise GeneratedTransportHeld('unchanged completed actor publication required before own reference replay')
            replay={k:actor._result[k] for k in ('trace','storage_integrity','backbone_component_sha256')}
            _literal(replay,self._group._limits,self._group._limits.max_observation_bytes)
            mode={'replay':copy.deepcopy(replay)}
        # Reserve exactly once. A failed constructor holds this origin; neither
        # another owner nor another random draw can replace it.
        with self._group._lock:
            if state['state']!='fresh':raise GeneratedTransportHeld('generated observation constructor already claimed')
            state['state']='constructing'
        return mode

    def bind_owner(self,owner):
        _owner_factory_frame()
        GeneratedObservation.verify(self);state=_READ(self,'origin')
        if state['state']!='constructing' or state['owner'] is not None:
            raise GeneratedTransportHeld('one actual original generated constructor required')
        core,kind,verify,result_state,guardian,engine=_core()
        if (type(owner) is not kind or owner._generated_origin is not self or owner.memory is not self._memory
                or owner.original_program_sha256 is not None or owner._status!='new'):
            raise GeneratedTransportHeld('actual newly constructed source-bound generated attempt required')
        state['owner']=weakref.ref(owner);state['state']='owned';_ENROLL(owner,'owner',self);GeneratedObservation.verify(self,owner)

    def hold(self):
        _owner_factory_frame()
        source_binding();_READ(self,'origin')['state']='held'


def read_generated_group(path,expected_sha256,*,component_sha256_by_role,limits):
    source_binding();require_sha(expected_sha256,'actual generated request manifest')
    if type(limits) is not GeneratedTransportLimits:raise GeneratedTransportHeld('exact explicit generated limits required')
    GeneratedTransportLimits.checked(limits);path=Path(path).resolve()
    if path.stat().st_size>limits.max_manifest_bytes:raise GeneratedTransportHeld('manifest bound before read/parse')
    raw=_bounded_manifest(path,limits.max_manifest_bytes)
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise GeneratedTransportHeld('generated source manifest changed')
    body=json.loads(raw);_literal(body,limits,limits.max_manifest_bytes)
    keys={'schema','group_id','source_id','pair_id','family_id','source_record_sha256',
        'source_qualification_receipt_sha256','source_sha256','request','request_sha256','candidate_ids','source_kind'}
    if (type(body) is not dict or set(body)!=keys or body['schema']!='generated-group-source-request/1'
            or any(type(body[k]) is not str or not body[k] for k in ('group_id','source_id','pair_id','family_id'))
            or body['source_kind'] not in ('qualified_rl_request','mathematical_transport_only')
            or type(body['candidate_ids']) is not list or len(body['candidate_ids'])!=4
            or any(type(v) is not str or not v for v in body['candidate_ids']) or len(set(body['candidate_ids']))!=4):
        raise GeneratedTransportHeld('truthful source/request and exactly four ordered distinct candidate IDs required')
    _literal(body['request'],limits,limits.max_request_bytes)
    for name in ('source_record_sha256','source_qualification_receipt_sha256','source_sha256','request_sha256'):
        require_sha(body[name],name)
    if digest(body['request'])!=body['request_sha256']:raise GeneratedTransportHeld('actual request hash differs')
    if type(component_sha256_by_role) is not dict or set(component_sha256_by_role)!={'editor','reference'}:
        raise GeneratedTransportHeld('explicit independent own-role components required')
    for role in ('editor','reference'):require_sha(component_sha256_by_role[role],role)
    if component_sha256_by_role['editor']==component_sha256_by_role['reference']:
        raise GeneratedTransportHeld('reference component must be independent')
    return GeneratedGroup(path,expected_sha256,body,component_sha256_by_role,limits,_construct=_TOKEN)


def owner_origin(owner):
    source_binding();core,kind,verify,result_state,guardian,engine=_core()
    if type(owner) is not kind:raise GeneratedTransportHeld('exact owning continuation required before origin lookup')
    enrolled=_READ(owner,'owner');origin=owner._generated_origin
    if enrolled is None:
        if origin is not None or owner.original_program_sha256 is None:
            raise GeneratedTransportHeld('original-action owner cannot lose its SHA or acquire an unregistered generated origin')
        return None
    if origin is not enrolled:
        _READ(enrolled,'origin')['state']='held'
        raise GeneratedTransportHeld('generated owner lost or transferred its sealed origin receiver')
    GeneratedObservation.verify(origin,owner);return GeneratedObservation.receipt(origin)


def _stamp(value):
    if type(value) in (staticmethod,classmethod):value=value.__func__
    if type(value) is not types.FunctionType:return ('opaque',id(value),id(type(value)))
    defaults=value.__defaults__;kw=value.__kwdefaults__
    ds=None if defaults is None else tuple((id(x),id(type(x))) for x in defaults) if type(defaults) is tuple else ('foreign',id(type(defaults)))
    ks=None if kw is None else tuple((k,id(v),id(type(v))) if type(k) is str else ('foreign-key',id(k),id(v)) for k,v in kw.items()) if type(kw) is dict else ('foreign',id(type(kw)))
    return (id(value),id(value.__code__),id(defaults),ds,id(kw),ks,id(value.__closure__))


def _pin_classes():
    classes=(GeneratedGroup,GeneratedObservation,GeneratedTransportLimits)
    fields=tuple((name,id(field),id(type(field)),id(field._field_type),id(field.type),id(field.default),id(field.default_factory))
        for name,field in GeneratedTransportLimits.__dataclass_fields__.items())
    memory=(MemoryBank,tuple((name,MemoryBank.__dict__[name],_stamp(MemoryBank.__dict__[name])) for name in ('verify','_snapshot')))
    primitives=tuple((name,globals()[name],_stamp(globals()[name])) for name in ('canonical','digest','require_sha'))
    def read_classes():return classes,fields,memory,primitives
    return read_classes


_CLASS_READER=_pin_classes()


def source_binding():
    if (_sha(__file__)!=_SOURCE_SHA or tuple((k,_stamp(globals().get(k))) for k,_ in _FUNCTIONS)!=_FUNCTIONS):
        raise GeneratedTransportHeld('generated transport original source/function binding changed')
    classes,field_snapshot,memory,primitives=_CLASS_READER()
    if any(globals().get(name) is not fn or _stamp(fn)!=stamp for name,fn,stamp in primitives):
        raise GeneratedTransportHeld('original literal/hash validation helpers required before callbacks')
    if MemoryBank is not memory[0] or _MEMORY_VERIFY is not memory[1][0][1] or any(MemoryBank.__dict__.get(name) is not fn or _stamp(fn)!=stamp for name,fn,stamp in memory[1]):
        raise GeneratedTransportHeld('original own-memory class/verify/snapshot bindings required before callbacks')
    if any(current is not original for current,original in zip((GeneratedGroup,GeneratedObservation,GeneratedTransportLimits),classes)):
        raise GeneratedTransportHeld('original generated public class aliases required')
    table=GeneratedTransportLimits.__dataclass_fields__
    if type(table) is not dict or any(type(k) is not str for k in table) or tuple(table)!=tuple(v[0] for v in field_snapshot):
        raise GeneratedTransportHeld('generated limit field registry changed')
    current=[]
    for name,field in table.items():
        expected=next(v for v in field_snapshot if v[0]==name)
        if id(field)!=expected[1] or id(type(field))!=expected[2]:raise GeneratedTransportHeld('generated limit field receiver changed')
        if type(field.name) is not str or field.name!=name:raise GeneratedTransportHeld('generated limit field name changed')
        current.append((name,id(field),id(type(field)),id(field._field_type),id(field.type),id(field.default),id(field.default_factory)))
    if (tuple(current)!=field_snapshot or tuple((id(kind),k,_stamp(v)) for kind in classes for k,v in kind.__dict__.items()
            if callable(v) or isinstance(v,(staticmethod,classmethod)))!=_METHODS):
        raise GeneratedTransportHeld('generated transport class/method/limit field binding changed')
    return (classes[0],classes[1],classes[2],owner_origin)


_CLASSES=(GeneratedGroup,GeneratedObservation,GeneratedTransportLimits)
_FUNCTIONS=tuple((k,_stamp(v)) for k,v in tuple(globals().items()) if isinstance(v,types.FunctionType) and v.__module__==__name__)
_METHODS=tuple((id(kind),k,_stamp(v)) for kind in _CLASSES for k,v in kind.__dict__.items() if callable(v) or isinstance(v,(staticmethod,classmethod)))

_SOURCE_SHA=_sha(__file__)

_SEAL()  # Actual original module-completion frame pins private authority callers.
