"""Opt-in CPU no-update pending decoder identity integration candidate.

Legacy fingerprint is computed at entry/final. Intermediate verification seals
every input without recursively expanding immutable categorical fieldsets.
CPU ordinary tensors only; logical bounds do not qualify allocator/graph peak.
"""
from dataclasses import dataclass, fields
import dataclasses
import hashlib
import inspect
import math
from pathlib import Path
import time
import torch
from torch import nn
from action_units_v2 import digest
import policy_decoder_v1.core as core
import policy_branching_v1 as branching
import policy_curve_events_v1 as curves
from policy_joint_batch_prepare_v1 import prepare as packer
_PATH_TYPE=type(Path())


class IdentityHeld(ValueError): pass


@dataclass(frozen=True)
class IdentityLimits:
    max_config_bytes: int
    max_config_nodes: int
    max_depth: int
    max_module_paths: int
    max_tensor_bytes: int
    max_state_dict_bytes: int
    max_source_bytes: int
    max_source_files: int
    deadline_unix: int
    max_config_descriptors: int
    max_registration_entries: int
    max_registration_key_bytes: int
    max_registration_metadata_bytes: int

    def checked(self):
        if any(type(getattr(self,f.name)) is not int or getattr(self,f.name)<=0 for f in fields(self)):
            raise IdentityHeld('all config/source/module/tensor/time bounds are explicit positive integers')
        if time.time()>=self.deadline_unix: raise IdentityHeld('identity deadline expired')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bound(owner,name,function):
    value=getattr(owner,name,None)
    return getattr(value,'__self__',None) is owner and getattr(value,'__func__',None) is function


def _method_stamp(value):
    keywords=getattr(value,'__kwdefaults__',None)
    return (id(value),id(getattr(value,'__code__',None)),id(getattr(value,'__defaults__',None)),
        id(keywords),None if keywords is None else tuple((name,type(part),id(part)) for name,part in keywords.items()))


def _keep_method(value):
    keywords=getattr(value,'__kwdefaults__',None)
    return (value,getattr(value,'__code__',None),getattr(value,'__defaults__',None),keywords,
        () if keywords is None else tuple(keywords.values()))


def _sources():
    # Exactly SharedDecoder.fingerprint's source SET, including test_ files.
    result={p.name:p.resolve() for p in sorted(Path(core.__file__).parent.glob('*.py'))}
    result.update({'branching/'+p.name:p.resolve() for p in sorted(Path(inspect.getfile(branching.BranchPlan)).parent.glob('*.py'))})
    result.update({'curve_events/'+p.name:p.resolve() for p in sorted(Path(inspect.getfile(curves.ordered_integer_category)).parent.glob('*.py'))})
    return tuple(result.items())


def _source_state(extra,limits):
    result=(*_sources(),*extra)
    if (len(result)>limits.max_source_files or len({key for key,_ in result})!=len(result)
            or sum(path.stat().st_size for _,path in result)>limits.max_source_bytes):
        raise IdentityHeld('complete source set/byte bound exceeded before reads')
    return tuple((key,str(path),sha(path)) for key,path in result)


def _functions():
    classes=(FrozenDecoderIdentity,IdentityLimits,IdentityHeld,core.SharedDecoder,core.DecoderConfig,core.HeadSpec,core.OperationSpec)
    names=('sha','_bound','_method_stamp','_keep_method','_keep_functions','_sources','_source_state','_functions','_module_verify','_config_entry',
        '_config_verify','_registrations','_tensors','_tensor_meta','_tensor_state','_dataclass_layout','continuation_binding')
    return (tuple(id(kind) for kind in classes),
        tuple((id(kind),name,_method_stamp(member.fget if isinstance(member,property) else member))
            for kind in classes for name,member in kind.__dict__.items() if callable(member) or isinstance(member,property)),
        tuple((id(kind),id(kind.__new__)) for kind in classes),
        tuple((name,_method_stamp(globals()[name])) for name in names),
        id(core.asdict),id(core.digest),id(core.hashlib.sha256),
        tuple(_method_stamp(fn) for fn in (nn.Module.state_dict,nn.Module._save_to_state_dict,nn.Module.get_extra_state)),
        id(dataclasses.asdict),id(dataclasses.fields),id(dataclasses._asdict_inner),dataclasses._FIELDS,id(dataclasses._FIELD),
        id(branching.BranchPlan),id(curves.ordered_integer_category),
        id(core.Path),id(core.torch),id(core.torch.uint8),id(inspect.getfile),id(_PATH_TYPE),
        tuple((name,id(getattr(torch.Tensor,name))) for name in ('detach','cpu','contiguous','view','numpy','data_ptr','untyped_storage')))


def _keep_functions():
    # IDs are accompanied by strong function/code/default/class references;
    # mutation cannot exploit Python GC/allocator reuse between waits.
    classes=(FrozenDecoderIdentity,IdentityLimits,IdentityHeld,core.SharedDecoder,core.DecoderConfig,core.HeadSpec,core.OperationSpec)
    values=[globals()[name] for name in ('sha','_bound','_method_stamp','_keep_method','_keep_functions','_sources',
        '_source_state','_functions','_module_verify','_config_entry','_config_verify','_registrations','_tensors',
        '_tensor_meta','_tensor_state','_dataclass_layout','continuation_binding')]
    for kind in classes:
        values.extend(member.fget if isinstance(member,property) else member for member in kind.__dict__.values()
            if callable(member) or isinstance(member,property))
    values.extend((core.asdict,core.digest,core.hashlib.sha256,nn.Module.state_dict,nn.Module._save_to_state_dict,
        nn.Module.get_extra_state,dataclasses.asdict,dataclasses.fields,dataclasses._asdict_inner,
        branching.BranchPlan,curves.ordered_integer_category,inspect.getfile))
    return (classes,tuple(_keep_method(value) for value in values))


def _module_verify():
    if _SOURCE_SHA!=sha(__file__) or _FUNCTIONS!=_functions(): raise IdentityHeld('candidate source/class/method/dependency changed')


def _dataclass_layout():
    return tuple((kind,id(kind.__dataclass_fields__),tuple((name,id(value),value.name,id(value._field_type))
        for name,value in kind.__dataclass_fields__.items())) for kind in (core.DecoderConfig,core.HeadSpec,core.OperationSpec))


def _config_entry(config,limits):
    if type(config) is not core.DecoderConfig or type(config.heads) is not tuple or type(config.operations) is not tuple:
        raise IdentityHeld('exact closed decoder config required')
    limits.checked()
    descriptor_count=1+len(config.heads)+len(config.operations)
    if descriptor_count>limits.max_config_descriptors or descriptor_count>limits.max_config_nodes:
        raise IdentityHeld('complete descriptor count exceeds preallocation bound')
    size=nodes=0
    def charge(byte_count,node_count=0):
        nonlocal size,nodes
        size+=byte_count;nodes+=node_count
        if size>limits.max_config_bytes or nodes>limits.max_config_nodes:
            raise IdentityHeld('complete config aggregate metadata exceeds preallocation bound')
    def immutable(value,depth):
        if depth>limits.max_depth: raise IdentityHeld('complete config node/depth bound exceeded')
        charge(0,1)
        kind=type(value)
        if kind is tuple:
            if len(value)>limits.max_config_nodes-nodes:
                raise IdentityHeld('complete tuple node count exceeds preallocation bound')
            charge(2+len(value))
            for part in value: immutable(part,depth+1)
        elif kind is str:charge(6*len(value)+2)
        elif kind is int:
            if value.bit_length()>4096:raise IdentityHeld('config integer bound exceeded')
            charge(max(1,value.bit_length())+2)
        elif kind is float:
            if not math.isfinite(value):raise IdentityHeld('finite immutable config required')
            charge(32)
        elif kind in (bool,type(None)):charge(5)
        else:raise IdentityHeld('deeply immutable primitive/tuple config required; mutable nested value held')
    # No expanded descriptor tuple or retained snapshot exists until ALL
    # descriptor types and aggregate primitive/field metadata pass this scan.
    groups=(((config,),core.DecoderConfig),(config.heads,core.HeadSpec),(config.operations,core.OperationSpec))
    for group,kind in groups:
        for item in group:
            if type(item) is not kind:
                raise IdentityHeld('exact frozen head/operation descriptors required')
            charge(64,1)
            for field in fields(item):
                charge(32+6*len(field.name)+2,1)
                value=getattr(item,field.name)
                if item is config and field.name in ('heads','operations'):
                    charge(2+len(value))  # Descriptors themselves are charged once above.
                else:immutable(value,0)
    limits.checked()
    snapshot=[]
    for group,kind in groups:
        for item in group:
            snapshot.append((item,kind,tuple((field.name,getattr(item,field.name)) for field in fields(item))))
    limits.checked()
    return (config,tuple(snapshot),_dataclass_layout(),{'logical_config_bound_bytes':size,'config_nodes':nodes,
        'config_descriptors':descriptor_count})


def _config_verify(config,sealed):
    original,descriptors,layout,_=sealed
    if config is not original or layout!=_dataclass_layout():raise IdentityHeld('config identity/dataclass layout changed')
    for item,kind,values in descriptors:
        if type(item) is not kind or any(getattr(item,name) is not value for name,value in values):
            raise IdentityHeld('config/head immutable tuple or scalar identity changed')


def _registrations(model,limits):
    result=[];active=set()
    limits.checked();entries=metadata=0
    methods=('forward','state_dict','_save_to_state_dict','get_extra_state')
    hooks=('_forward_hooks','_forward_pre_hooks','_backward_hooks','_backward_pre_hooks','_state_dict_hooks','_state_dict_pre_hooks')
    def keys_preflight(mapping):
        nonlocal entries,metadata
        entries+=len(mapping)
        if entries>limits.max_registration_entries:
            raise IdentityHeld('complete direct registration count exceeds preallocation bound')
        # Reserve both retained item tuples and the final identity receipt.
        metadata+=128*len(mapping)
        if metadata>limits.max_registration_metadata_bytes:
            raise IdentityHeld('complete registration metadata exceeds preallocation bound')
        for key in mapping:
            if type(key) is not str or 6*len(key)+2>limits.max_registration_key_bytes:
                raise IdentityHeld('direct registration key metadata exceeds preallocation bound')
            metadata+=6*len(key)+2
            if metadata>limits.max_registration_metadata_bytes:
                raise IdentityHeld('complete registration metadata exceeds preallocation bound')
    def walk(module,path,depth):
        nonlocal metadata
        if depth>limits.max_depth or len(result)>=limits.max_module_paths or id(module) in active:
            raise IdentityHeld('module path/depth/cycle bound exceeded')
        if type(module) not in packer._MODULE_FORWARDS or type(module.training) is not bool:
            raise IdentityHeld('closed actual decoder module type required')
        metadata+=512+6*len(path)+2
        if metadata>limits.max_registration_metadata_bytes:
            raise IdentityHeld('complete module registration metadata exceeds preallocation bound')
        mappings=tuple((name,getattr(module,name)) for name in ('_modules','_parameters','_buffers'))
        for name,mapping in mappings:
            if type(mapping) is not dict:
                raise IdentityHeld('exact ordered native module registration dictionaries required')
            keys_preflight(mapping)
        if type(module._non_persistent_buffers_set) is not set:
            raise IdentityHeld('exact persistent-buffer registration flags required')
        keys_preflight(module._non_persistent_buffers_set)
        # Retain direct entries only AFTER aggregate count/key/metadata preflight.
        maps=tuple((name,id(mapping),tuple(mapping.items())) for name,mapping in mappings)
        if any(type(getattr(module,name)) is not dict or bool(getattr(module,name)) for name in hooks):
            # PyTorch uses OrderedDict for hooks; exact fixed standard type is
            # permitted below, with emptiness retained as the actual guard.
            from collections import OrderedDict
            if any(type(getattr(module,name)) not in (dict,OrderedDict) or bool(getattr(module,name)) for name in hooks):
                raise IdentityHeld('no decoder forward/state-dict callbacks allowed')
        binding=tuple((name,getattr(getattr(module,name),'__func__',None)) for name in methods)
        if any(function is None or not _bound(module,name,function) for name,function in binding):
            raise IdentityHeld('closed actual method receivers required')
        if (not _bound(module,'state_dict',nn.Module.state_dict)
                or not _bound(module,'_save_to_state_dict',nn.Module._save_to_state_dict)
                or not _bound(module,'get_extra_state',nn.Module.get_extra_state)):
            raise IdentityHeld('no custom state-dict/extra-state producer admitted')
        result.append((path,module,type(module),module.training,tuple(maps),
            id(module._non_persistent_buffers_set),frozenset(module._non_persistent_buffers_set),binding,
            tuple((name,id(getattr(module,name))) for name in hooks)))
        active.add(id(module))
        for name,child in module._modules.items():
            if child is not None:
                if 6*(len(path)+len(name)+1)+2>limits.max_registration_key_bytes:
                    raise IdentityHeld('complete module path metadata exceeds preallocation bound')
                walk(child,path+name+'.',depth+1)
        active.remove(id(module))
    walk(model,'',0)
    # Do not compare tensors by __eq__; registration identity is exact.
    return tuple((path,id(module),kind,training,
        tuple((name,identity,tuple((key,id(value)) for key,value in mapping)) for name,identity,mapping in maps),
        flag_id,flags,tuple((name,_method_stamp(fn)) for name,fn in binding),hook_ids)
        for path,module,kind,training,maps,flag_id,flags,binding,hook_ids in result),tuple(row[1] for row in result)


def _tensors(modules,limits):
    values=[];seen=set()
    for module in modules:
        for mapping in (module._parameters,module._buffers):
            for value in mapping.values():
                if value is None or id(value) in seen:continue
                if type(value) not in (torch.Tensor,nn.Parameter) or value.device.type!='cpu' or value.layout!=torch.strided or torch.is_inference(value):
                    raise IdentityHeld('ordinary CPU tensor/Parameter only in this candidate')
                values.append(value);seen.add(id(value))
    if (sum(value.untyped_storage().nbytes() for value in values)>limits.max_tensor_bytes
            or sum(value.numel()*value.element_size() for value in values)>limits.max_tensor_bytes):
        raise IdentityHeld('complete logical/backing tensor byte bound exceeded before content hash')
    return tuple(values)


def _tensor_meta(value):
    return (id(value),value.data_ptr(),value.untyped_storage()._cdata,value.untyped_storage().nbytes(),value.storage_offset(),
        tuple(value.shape),tuple(value.stride()),str(value.dtype),str(value.device),value._version,value.requires_grad)


def _tensor_state(value,cap,expected=None):
    meta=_tensor_meta(value)
    if value.numel()*value.element_size()>cap or expected is not None and meta!=expected[:-1]:
        raise IdentityHeld('tensor metadata/logical payload changed before any hash copy')
    raw=value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return (*meta,hashlib.sha256(raw).hexdigest())


class FrozenDecoderIdentity:
    def __init__(self,model,*,limits,extra_sources=()):
        _module_verify()
        if type(self) is not FrozenDecoderIdentity or type(model) is not core.SharedDecoder or type(limits) is not IdentityLimits:
            raise IdentityHeld('exact candidate/model/explicit limits required')
        limits.checked();self._held=False;self._closed=False;self._model=model;self._limits=limits
        self._limit_values=tuple((field.name,getattr(limits,field.name)) for field in fields(limits))
        if type(extra_sources) is not tuple or any(type(key) is not str or type(path) is not _PATH_TYPE for key,path in extra_sources):
            raise IdentityHeld('closed explicit additional source paths required')
        self._extra=extra_sources;self._source=_source_state(extra_sources,limits)
        self._config=_config_entry(model.config,limits)
        packer._decoder_guard(model,model.config)
        self._registration,self._modules=_registrations(model,limits)
        self._module_method_refs=tuple((module,tuple(_keep_method(getattr(module,name).__func__)
            for name in ('forward','state_dict','_save_to_state_dict','get_extra_state'))) for module in self._modules)
        self._tensor_refs=_tensors(self._modules,limits);self._tensor=tuple(_tensor_state(v,limits.max_tensor_bytes) for v in self._tensor_refs)
        state=model.state_dict()
        if sum(v.numel()*v.element_size() for v in state.values())>limits.max_state_dict_bytes:
            raise IdentityHeld('complete state-dict alias byte bound exceeded')
        self._state_schema=tuple((name,tuple(v.shape),str(v.dtype),v.data_ptr(),v.storage_offset()) for name,v in state.items())
        self._maps=(id(model._heads),tuple(model._heads.items()),id(model._operations),tuple(model._operations.items()),model.role)
        self._fingerprint=model.fingerprint(max_tensor_bytes=limits.max_state_dict_bytes)
        self._receiver=(id(self),id(model),id(limits));self.verify()

    @property
    def fingerprint(self):
        return self._fingerprint

    def verify(self):
        try:
            _module_verify()
            if any(getattr(self._limits,name) is not value for name,value in self._limit_values):
                raise IdentityHeld('caller allocation/deadline limits changed before reads/hashes')
            self._limits.checked()
            if self._held or self._closed or self._receiver!=(id(self),id(self._model),id(self._limits)):
                raise IdentityHeld('closed/held or rebound decoder identity')
            if self._source!=_source_state(self._extra,self._limits):raise IdentityHeld('fresh exact source set/content changed')
            _config_verify(self._model.config,self._config)
            registration,modules=_registrations(self._model,self._limits)
            if registration!=self._registration:raise IdentityHeld('ordered module/parameter/buffer/alias registration or method changed')
            if self._maps!=(id(self._model._heads),tuple(self._model._heads.items()),id(self._model._operations),tuple(self._model._operations.items()),self._model.role):
                raise IdentityHeld('decoder head/operation/role map changed')
            current=_tensors(modules,self._limits)
            if len(current)!=len(self._tensor) or tuple(_tensor_state(v,self._limits.max_tensor_bytes,old) for v,old in zip(current,self._tensor))!=self._tensor:
                raise IdentityHeld('tensor identity/storage/version/grad/content changed')
            return self.fingerprint
        except BaseException:
            self._held=True;raise

    def finish(self):
        self.verify()
        if self._model.fingerprint(max_tensor_bytes=self._limits.max_state_dict_bytes)!=self.fingerprint:
            self._held=True;raise IdentityHeld('independent final legacy fingerprint mismatch')
        self._closed=True
        return {'legacy_fingerprint':self.fingerprint,'complete':True,'config':self._config[3],
            'module_paths':len(self._registration),'state_dict_names':len(self._state_schema),'source_files':len(self._source),
            'neural_execution_counted_here':False,'training_admitted':False}


def continuation_binding():
    """Original source-authenticated passive getter; no supplied callbacks."""
    _module_verify()
    return _CONTINUATION_API


_SOURCE_SHA=sha(__file__)
_FUNCTIONS=_functions()
_FUNCTION_REFS=_keep_functions()

_CONTINUATION_API=(
    (FrozenDecoderIdentity,IdentityLimits),
    (FrozenDecoderIdentity.__init__,FrozenDecoderIdentity.verify,FrozenDecoderIdentity.finish,
     FrozenDecoderIdentity.fingerprint.fget,IdentityLimits.checked))
