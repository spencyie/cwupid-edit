"""Core§18.2 exact registered look fields; metadata only, no neural/renderer.

Selections and value laws are executable probability/config primitives. This
single-call adapter does not claim a complete policy or admit a whole program.
"""
import copy
from dataclasses import asdict
import hashlib
import itertools
from pathlib import Path
import torch
from action_units_v2 import digest
from action_units_v2.contract import require_sha
from policy_decoder_v1 import HeadSpec, QueryKey
from policy_edit_coverage_v1 import EditCompiler
from policy_edit_coverage_v1 import compiler as coverage
from policy_masks_v3 import MAX_MASKS, MAX_CALLS

VERSION='exact-look-metadata-events/1'
FIELDS=('OverrideLookVignette','amount','name')
VALUE_HEADS={'name':'coverage_look_name','amount':'coverage_look_amount',
             'OverrideLookVignette':'coverage_look_flag'}


class LookHeld(ValueError):pass


def _code():
    return {'own/'+p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')} | {
        'coverage/'+k:v for k,v in coverage._code().items()} | {
        'resource_owner/'+name:hashlib.sha256(Path(__file__).parent.parent.joinpath(name).read_bytes()).hexdigest()
        for name in ('jpath_looks.py','jpath_looks_census.py','policy_renderer_v3.py')}


class LookRegistry:
    def __init__(self,schema):
        self.schema=copy.deepcopy(schema);compiler=EditCompiler(schema)
        self.layout=compiler.layout;self.definition=copy.deepcopy(compiler.params['look'])
        if set(self.definition['properties'])!={*FIELDS,'target'} or self.definition['required']!=['name']:
            raise LookHeld('complete exact native look fields required')
        self.names=tuple(self.definition['properties']['name']['enum'])
        self.heads={name:copy.deepcopy(compiler.heads[name]) for name in VALUE_HEADS.values()}
        self.fieldsets=tuple(tuple(sorted(('name',*selected))) for n in range(3)
            for selected in itertools.combinations(('OverrideLookVignette','amount'),n))
        self.selection=HeadSpec('look_fields','categorical',('S',),values=self.fieldsets).checked()
        self.presence=HeadSpec('look_presence','presence',('S',)).checked()
        self.identity={'schema':VERSION,'schema_sha256':digest(self.schema),'code_sha256':_code(),
            'names':self.names,'definition':self.definition,'fieldsets':self.fieldsets,
            'heads':{k:asdict(v) for k,v in self.heads.items()},'selection':asdict(self.selection),
            'presence':asdict(self.presence),'layout_identity_sha256':self.layout.sha256,
            'resource_scope':'schema support only; actual catalog/profile/resource binding is separate',
            'default_or_production_activation':False}
        self._identity_sha=digest(self.identity)

    def verify(self):
        names=('verify','value_head','value_field','fieldset_observed','fieldset_selected','config_heads','slots','project_call')
        if (type(self) is not LookRegistry
                or any(getattr(getattr(self,name),'__self__',None) is not self
                    or getattr(getattr(self,name),'__func__',None) is not LookRegistry.__dict__[name] for name in names)
                or digest(self.identity)!=self._identity_sha or digest(self.schema)!=self.identity['schema_sha256']
                or _code()!=self.identity['code_sha256'] or tuple(self.names)!=tuple(self.identity['names'])
                or self.definition!=self.identity['definition'] or digest(self.fieldsets)!=digest(self.identity['fieldsets'])
                or {k:asdict(v) for k,v in self.heads.items()}!=self.identity['heads']
                or asdict(self.selection)!=self.identity['selection'] or asdict(self.presence)!=self.identity['presence']
                or self.layout.sha256!=self.identity['layout_identity_sha256']):
            raise LookHeld('look schema/head/fieldset/source identity drift')
        self.layout.verify()

    def value_head(self,field):
        if field not in VALUE_HEADS:raise LookHeld('registered look field required')
        return VALUE_HEADS[field]

    def value_field(self,head):
        names=[field for field,name in VALUE_HEADS.items() if name==head]
        if len(names)!=1:raise LookHeld('registered exact look value head required')
        return names[0]

    def fieldset_observed(self,fields):
        if type(fields) not in (list,tuple) or tuple(fields) not in self.fieldsets:
            raise LookHeld('complete canonical look fieldset with required name needed')
        return tuple(fields)

    def fieldset_selected(self,fields):return self.fieldset_observed(fields)

    def config_heads(self):
        self.verify();return (self.presence,self.selection,*tuple(self.heads.values()))

    def slots(self,masks):
        self.verify()
        if type(masks) is not int or not 0<=masks<=MAX_MASKS:raise LookHeld('actual mask count required')
        return tuple(slot for slot in (-1,*range(masks)) if ('look',slot) in self.layout.slots)

    def project_call(self,call,*,mask_names,call_index,original_program_sha256):
        self.verify();require_sha(original_program_sha256,'original program')
        if (type(call) is not dict or set(call)!={'op','params'} or call['op']!='look'
                or type(call['params']) is not dict or type(call_index) is not int or not 0<=call_index<MAX_CALLS
                or type(mask_names) is not tuple or len(mask_names)>MAX_MASKS
                or any(type(n) is not str or not n for n in mask_names)
                or tuple(sorted(set(mask_names)))!=mask_names):
            raise LookHeld('one complete literal look call and actual sorted mask-name binding required')
        params=call['params'];fields=tuple(sorted(set(params)-{'target'}));self.fieldset_observed(fields)
        if 'target' in params:
            if type(params['target']) is not str or params['target'] not in mask_names:
                raise LookHeld('local look requires an actual named source mask; global is not a magic alias')
            slot=mask_names.index(params['target'])
        else:slot=-1
        if slot not in self.slots(len(mask_names)):raise LookHeld('look target outside actual schema slots')
        for field in fields:
            value=params[field]
            # Normal primitives reject bool and unsupported categorical values
            # retain distinct Boolean/string representations.
            head=self.heads[self.value_head(field)]
            if not bool(torch.isfinite(head.distribution(torch.zeros(head.output_width,dtype=torch.float64)).log_prob(value))):
                raise LookHeld('literal look field has no declared support')
        return LookProjection(self,call,mask_names,call_index,original_program_sha256,slot,fields)


class LookProjection:
    def __init__(self,registry,call,mask_names,call_index,original_sha,slot,fields):
        if type(registry) is not LookRegistry:raise LookHeld('exact source-bound look registry required')
        self.registry=registry;self._call=copy.deepcopy(call)
        self._registry_id=id(registry)
        self._events=[];self._observed={}
        for field in fields:
            query=QueryKey(registry.value_head(field),'look',slot);path=query.event_path('V')
            self._events.append({'stage':'V','query':asdict(query),'event_path':path,'field':field,'call_index':call_index})
            self._observed[path]=copy.deepcopy(call['params'][field])
        self._binding={'schema':VERSION,'registry_sha256':registry._identity_sha,
            'original_program_sha256':original_sha,'original_call_sha256':digest(call),
            'mask_names':mask_names,'call_index':call_index,'target_slot':slot,'fields':fields,
            'source_call':copy.deepcopy(call),'events':copy.deepcopy(self._events),
            'observed':copy.deepcopy(self._observed),'resource_scope':'not asserted; explicit inventory/profile binding required'}
        self._state_sha=digest(self._binding)

    def verify(self):
        if type(self.registry) is not LookRegistry or id(self.registry)!=self._registry_id:
            raise LookHeld('look registry receiver changed')
        self.registry.verify()
        if (digest(self._binding)!=self._state_sha or digest(self._call)!=self._binding['original_call_sha256']
                or self._binding['registry_sha256']!=self.registry._identity_sha
                or self._events!=self._binding['events'] or self._observed!=self._binding['observed']):
            raise LookHeld('look source/receiver/event/observation binding changed')

    @property
    def packet(self):
        self.verify();return {**copy.deepcopy(self._binding),'projection_sha256':self._state_sha}

    @property
    def events(self):self.verify();return copy.deepcopy(self._events)

    @property
    def observations(self):self.verify();return copy.deepcopy(self._observed)

    def materialize(self,values):
        self.verify()
        if type(values) is not dict or set(values)!=set(self._observed):
            raise LookHeld('every actual selected look field exactly once; no dropping or invented fields')
        call=copy.deepcopy(self._call)
        for event in self._events:
            value=values[event['event_path']];head=self.registry.heads[event['query']['head']]
            if not bool(torch.isfinite(head.distribution(torch.zeros(head.output_width,dtype=torch.float64)).log_prob(value))):
                raise LookHeld('sampled field has no declared look support')
            call['params'][event['field']]=copy.deepcopy(value)
        return call
