"""Normalized native-mask S/T event harness, with a shared scalar parameter bank.

This standalone arithmetic harness has NO neural calls. Its per-stage/head raw
vectors are shared across node/record addresses. It is not a neural query plan,
controller replacement, full action likelihood or adoption of a trained law.
Counts are scored before dependent dab-field choices. Necessary-count checkpoints
can stop that exact prefix without drawing descendant events or resampling.
"""
import copy
from dataclasses import asdict
import hashlib
import itertools
from pathlib import Path
import torch
from action_units_v2 import digest
from policy_decoder_v1 import HeadSpec,QueryKey
from policy_mask_layout_v1 import encode_mask_layout
from policy_masks_v3 import MAX_MASKS,MAX_DEPTH,MAX_POINTS
from policy_probability_v1 import TraceSession,completion_bound

STAGES=('S','T1','T2','T3','T4')
KINDS=('linear','radial','polygon','brush','luminance','color','combine')
MODES=('add','subtract','intersect')


class StructureHeld(ValueError):pass


def _code():
    import policy_mask_layout_v1.layout as layout,policy_masks_v3
    return {m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (layout,policy_masks_v3)} | {
        name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('__init__.py','structure.py')}


def _subsets(fields):
    fields=tuple(sorted(fields))
    return tuple(tuple(c) for n in range(len(fields)+1) for c in itertools.combinations(fields,n))


class StructureRegistry:
    def __init__(self,schema):
        self.schema=copy.deepcopy(schema);self.heads={};self.variants={};self.required={};self.counts={}
        if (MAX_MASKS,MAX_DEPTH,MAX_POINTS)!=(16,4,1024):raise StructureHeld('actual native cap identities differ')
        atoms=schema['$defs']['mask_atoms']['oneOf']
        if schema['$defs']['mask4']!={'$ref':'#/$defs/mask_atoms'}:raise StructureHeld('actual depth-four support differs')
        combine=[]
        for depth in range(4):
            value=copy.deepcopy(schema['$defs']['mask'+str(depth)]['oneOf'][1])
            if value['properties']['components']['items']['properties']!={'mode':{'enum':list(MODES)},'spec':{'$ref':'#/$defs/mask'+str(depth+1)}}:
                raise StructureHeld('actual combine child/mode support differs')
            value['properties']['components']['items']['properties']['spec']={'$ref':'NEXT_DEPTH'};combine.append(value)
        if any(v!=combine[0] for v in combine):raise StructureHeld('depth-specific combine domains differ')
        options=[*atoms,combine[0]]
        for definition in options:
            kind=definition['properties']['kind']['const'];key=kind
            if kind=='color':key+='_'+('point' if 'point' in definition['required'] else 'rgb')
            if key in self.variants or definition.get('additionalProperties') is not False:
                raise StructureHeld('unique closed actual native variant required')
            self.variants[key]=copy.deepcopy(definition)
            required=tuple(sorted(definition['required']));self.required[key]=required
            optional=set(definition['properties'])-set(required)
            stages=STAGES[:-1] if kind=='combine' else STAGES
            self.heads['fields_'+key]=HeadSpec('fields_'+key,'categorical',stages,values=_subsets(optional)).checked()
            count_field={'brush':'dabs','polygon':'points','combine':'components'}.get(kind)
            if count_field:
                array=definition['properties'][count_field];low,high=array['minItems'],array['maxItems']
                self.counts[key]=(count_field,low,high)
                self.heads['count_'+key]=HeadSpec('count_'+key,'categorical',stages,values=tuple(range(low,high+1))).checked()
        expected={'linear','radial','polygon','brush','luminance','color_point','color_rgb','combine'}
        if set(self.variants)!=expected:raise StructureHeld('complete native kind/anchor variants required')
        dab=self.variants['brush']['properties']['dabs']['items']
        if set(dab['required'])!={'point','radius'} or dab.get('additionalProperties') is not False:
            raise StructureHeld('actual complete dab required/optional support differs')
        self.dab_required=tuple(sorted(dab['required']))
        self.heads.update({h.name:h.checked() for h in (
            HeadSpec('mask_count','categorical',('S',),values=tuple(range(17))),
            HeadSpec('node_kind','categorical',STAGES[:-1],values=KINDS),
            HeadSpec('leaf_kind','categorical',('T4',),values=KINDS[:-1]),
            HeadSpec('color_source','categorical',STAGES,values=('point','rgb')),
            HeadSpec('invert_value','presence',STAGES),
            HeadSpec('edge_mode','categorical',STAGES[1:],values=MODES),
            HeadSpec('dab_fields','categorical',STAGES,values=_subsets(set(dab['properties'])-set(dab['required']))))})
        self.identity={'schema':'native-mask-structure-scalar-bank-registry/1','schema_sha256':digest(schema),
            'heads':{k:asdict(v) for k,v in sorted(self.heads.items())},'required':self.required,'counts':self.counts,
            'dab_required':self.dab_required,'code':_code(),
            'neural_query_plan_implemented':False,'whole_action_policy_implemented':False}
        self._sha=digest(self.identity)

    def verify(self):
        if (digest(self.schema)!=self.identity['schema_sha256'] or digest(self.identity)!=self._sha or _code()!=self.identity['code']
                or {k:asdict(v) for k,v in sorted(self.heads.items())}!=self.identity['heads']
                or self.required!=self.identity['required'] or self.counts!=self.identity['counts']
                or self.dab_required!=self.identity['dab_required']):
            raise StructureHeld('native schema/source/structural registry drift')

    def zero_bank(self,*,dtype=torch.float64,requires_grad=False):
        self.verify()
        return {stage:{name:torch.zeros(head.output_width,dtype=dtype,requires_grad=requires_grad)
            for name,head in self.heads.items() if stage in head.stages} for stage in STAGES}


def project_structure(specs,schema):
    if type(specs) not in (list,tuple) or len(specs)>16:raise StructureHeld('literal at-most-sixteen-mask sequence required')
    before=digest(specs);nodes=[]
    for slot,spec in enumerate(specs):
        packet=encode_mask_layout(spec,schema,mask_slot=slot)
        def visit(value,path=(),mode=None):
            kind=value['kind'];field={'brush':'dabs','polygon':'points','combine':'components'}.get(kind)
            row={'mask_slot':slot,'tree_path':list(path),'stage':'S' if not path else 'T'+str(len(path)),
                'kind':kind,'present_fields':sorted(value),'incoming_mode':mode,
                'record_count':len(value[field]) if field else None,
                'inversion':{'present':'invert' in value,'value':value.get('invert')},
                'color_source':('point' if 'point' in value else 'rgb') if kind=='color' else None,
                'dab_fields':[sorted(d) for d in value['dabs']] if kind=='brush' else None}
            nodes.append(row)
            if kind=='combine':
                for i,child in enumerate(value['components']):visit(child['spec'],path+(i,),child['mode'])
        visit(spec)
    nodes.sort(key=lambda row:(len(row['tree_path']),row['mask_slot'],row['tree_path']))
    if digest(specs)!=before:raise StructureHeld('original specs changed during structural projection')
    return {'mask_count':len(specs),'nodes':nodes}


def _raw_identity(bank):
    return {stage:{name:{'dtype':str(raw.dtype),'device':str(raw.device),'shape':list(raw.shape),
        'sha256':hashlib.sha256(raw.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()}
        for name,raw in sorted(values.items())} for stage,values in bank.items()}


def run_structure(registry,bank,*,teacher_specs=None,generator=None,replay=None):
    if type(registry) is not StructureRegistry or sum(x is not None for x in (teacher_specs,generator,replay))!=1:
        raise StructureHeld('one exact native registry and explicit collection mode required')
    registry.verify()
    if type(bank) is not dict or set(bank)!=set(STAGES):raise StructureHeld('complete predeclared stage parameter bank required')
    tensors=[]
    for stage in STAGES:
        required={name for name,head in registry.heads.items() if stage in head.stages}
        if type(bank[stage]) is not dict or set(bank[stage])!=required:raise StructureHeld('all kind/optional/count parameters required before RNG')
        for name,raw in bank[stage].items():
            if (not isinstance(raw,torch.Tensor) or raw.ndim!=1 or len(raw)!=registry.heads[name].output_width
                    or not raw.is_floating_point() or not bool(torch.isfinite(raw).all())):
                raise StructureHeld('complete finite typed head vectors required before RNG')
            tensors.append(raw)
    if len({(str(raw.device),raw.dtype) for raw in tensors})!=1:raise StructureHeld('one literal bank device and dtype required')
    before=_raw_identity(bank);versions=tuple((id(raw),raw._version,raw.requires_grad) for raw in tensors)
    original=project_structure(teacher_specs,registry.schema) if teacher_specs is not None else None
    original_sha=digest(teacher_specs) if teacher_specs is not None else None
    observed={(r['mask_slot'],tuple(r['tree_path'])):r for r in original['nodes']} if original else {}
    grammar=digest({'registry':registry.identity,'algorithm':'breadth-first S/T; count checkpoint before dependent dab fields; shared perstage/head scalarbank; no neuralcalls',
        'count_limits':{'calls':128,'points':1024,'masks':16}})
    trace=TraceSession(grammar,digest(before),anchor=tensors[0].sum()*0,replay=replay['trace'] if replay is not None else None)
    def decide(stage,name,slot=0,path=(),record=0,value=None):
        q=QueryKey(name,'mask',slot,tree_path=path,record_index=record)
        return trace.decision(q.event_path(stage),stage,registry.heads[name].distribution(bank[stage][name]),
            generator=generator,teacher_forced=teacher_specs is not None,observed=value if teacher_specs is not None else None)
    count=decide('S','mask_count',value=original['mask_count'] if original else None)
    frontier=[(slot,(),None) for slot in range(count)];nodes=[];fixed_points=0;complete=True
    for depth,stage in enumerate(STAGES):
        if depth and not frontier:break
        current=[];following=[]
        for slot,path,parent in frontier:
            target=observed.get((slot,path),{})
            mode=decide(stage,'edge_mode',slot,path,value=target.get('incoming_mode')) if depth else None
            kind=decide(stage,'leaf_kind' if depth==4 else 'node_kind',slot,path,value=target.get('kind'))
            source=decide(stage,'color_source',slot,path,value=target.get('color_source')) if kind=='color' else None
            key=kind+'_'+source if source else kind
            optional=decide(stage,'fields_'+key,slot,path,
                value=tuple(k for k in target.get('present_fields',[]) if k not in registry.required[key]))
            fields=sorted((*registry.required[key],*optional));invert=None
            if 'invert' in fields:invert=decide(stage,'invert_value',slot,path,value=target.get('inversion',{}).get('value'))
            record_count=None
            if key in registry.counts:record_count=decide(stage,'count_'+key,slot,path,value=target.get('record_count'))
            row={'mask_slot':slot,'tree_path':list(path),'stage':stage,'kind':kind,'present_fields':fields,
                'incoming_mode':mode,'record_count':record_count,'inversion':{'present':'invert' in fields,'value':invert},
                'color_source':source,'dab_fields':[] if kind=='brush' else None}
            current.append(row)
            if kind=='combine':following.extend((slot,path+(i,),row) for i in range(record_count))
            else:fixed_points+=record_count if kind in ('brush','polygon') else 2 if kind in ('linear','radial') else 1
        bound=completion_bound({'calls':128,'points':1024,'masks':16},operation_calls=0,masks=count,fixed_points=fixed_points,
            unresolved=('leaf',)*len(following))
        nodes.extend(current)
        # Same-stage arithmetic checkpoint: no additional neural pass, no drop
        # or invalid resampling, and stopped attempts retain exactly this prefix.
        if not trace.checkpoint(stage,bound):complete=False;break
        for row in current:
            if row['kind']!='brush':continue
            slot=row['mask_slot'];path=tuple(row['tree_path']);target=observed.get((slot,path),{})
            for index in range(row['record_count']):
                optional=decide(stage,'dab_fields',slot,path,index,value=tuple(k for k in target.get('dab_fields',[[]]*row['record_count'])[index]
                    if k not in registry.dab_required))
                row['dab_fields'].append(sorted((*registry.dab_required,*optional)))
        if any(row['kind']=='brush' for row in current):trace.checkpoint(stage,bound)
        frontier=following
    structure={'mask_count':count,'nodes':nodes}
    if complete and frontier:raise StructureHeld('actual depth-four frontier must terminate')
    receipt=trace.finish();scores=trace.scores();registry.verify()
    if (before!=_raw_identity(bank) or versions!=tuple((id(raw),raw._version,raw.requires_grad) for raw in tensors)
            or teacher_specs is not None and digest(teacher_specs)!=original_sha):raise StructureHeld('raw bank/graph/original changed during trace')
    if teacher_specs is not None and complete and structure!=original:raise StructureHeld('complete original structural projection differs')
    return {'trace':receipt,'scores':scores,'structure':structure,'terminal':'complete' if complete else 'stopped',
        'source_originals_changed':False,'G_values_scored':False,'neural_calls':0,'neural_query_plan_implemented':False,
        'mask_structure_event_laws_implemented':True,'whole_action_policy_implemented':False,
        'scope':'Standalone normalized S/T native structure scalar-bank arithmetic; no neural controller integration, G/V, rendering, labels or training'}
