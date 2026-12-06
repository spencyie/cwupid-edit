"""Round13 §§2-4.2 one parallel G pass with fixed literal mask structure.

This component conditions on exact S/T fields; it does not sample or score
those fields. It pools every mask's G events BEFORE stage averaging. Native
rasters are still mandatory before any later V pass. No optimizer or admission.
"""
import copy
from dataclasses import asdict
import hashlib
from itertools import combinations
from pathlib import Path
import torch
from action_units_v2 import digest
from action_units_v2.contract import require_sha
from policy_decoder_v1 import DecoderConfig,HeadSpec,OperationSpec,QueryKey,PrefixDecision,SharedDecoder,MemoryBank
from policy_mask_geometry_events_v1 import GeometryRegistry
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_mask_geometry_events_v1.geometry import prototypes,KINDS
from policy_masks_v3 import MAX_MASKS,MAX_POINTS
from policy_probability_v1 import TraceSession,completion_bound
from policy_probability_v1.audit_support import resolve
from policy_symbols_v1.binding import ALIASES

STAGES=('S','T1','T2','T3','T4')


class ConditionalGeometryHeld(RuntimeError):pass


def _code():
    import policy_mask_geometry_events_v1.geometry as geometry
    return {'geometry':hashlib.sha256(Path(geometry.__file__).read_bytes()).hexdigest(),
        **{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in ('__init__.py','controller.py')}}


def _subsets(fields):
    fields=tuple(sorted(fields))
    return tuple(tuple(v) for k in range(len(fields)+1) for v in combinations(fields,k))


def _structural(schema):
    heads=[HeadSpec('struct_mask_count','uniform_integer',('S',),low=0,high=MAX_MASKS),
        HeadSpec('struct_kind','categorical',STAGES,values=KINDS),
        HeadSpec('struct_invert','presence',STAGES),
        HeadSpec('struct_records','uniform_integer',STAGES,low=1,high=MAX_POINTS),
        HeadSpec('struct_children','uniform_integer',STAGES,low=1,high=MAX_MASKS),
        HeadSpec('struct_color_source','categorical',STAGES,values=('point','rgb')),
        HeadSpec('struct_edge','categorical',STAGES[1:],values=('add','subtract','intersect'))]
    metadata={};optional={};dab_fields=None
    for spec in prototypes():
        definition=resolve(spec,schema['$defs']['mask0'],schema)
        kind=spec['kind'];anchor=('point' if 'point' in spec else 'rgb') if kind=='color' else None
        required=set(definition['required']);fields=tuple(sorted(set(definition['properties'])-required))
        if kind in optional and optional[kind]!=fields:raise ValueError('native optional field alternatives disagree')
        optional[kind]=fields;metadata[(kind,anchor)]=required
        if kind=='brush':
            dab=definition['properties']['dabs']['items'];dab_fields=tuple(sorted(set(dab['properties'])-set(dab['required'])))
            if set(dab['required'])!={'point','radius'}:raise ValueError('native brush record support changed')
    for kind in KINDS:heads.append(HeadSpec('struct_fields_'+kind,'categorical',STAGES,values=_subsets(optional[kind])))
    heads.append(HeadSpec('struct_dab_fields','categorical',STAGES,values=_subsets(dab_fields)))
    return tuple(heads),metadata,optional,dab_fields


def geometry_config(schema,*,memory_width,memory_layers,width,layers,attention_heads,feedforward_width):
    registry=GeometryRegistry(schema);structure,_,_,_=_structural(schema)
    return DecoderConfig(memory_width=memory_width,memory_layers=memory_layers,width=width,layers=layers,
        attention_heads=attention_heads,feedforward_width=feedforward_width,
        operations=(OperationSpec('mask',False,True),),
        heads=tuple(registry.heads[k] for k in sorted(registry.heads))+structure)


def _template_node(template,path):
    for index in path:template=template['components'][index]['spec']
    return template


def _prefixes(prepared,schema):
    _,required,optional,dab_fields=_structural(schema);result=[]
    if prepared:result.append(PrefixDecision('S',QueryKey('struct_mask_count','mask',0),len(prepared)))
    for slot,events in enumerate(prepared):
        packet=events.packet
        for node in packet['nodes']:
            stage=node['stage'];path=tuple(node['tree_path']);kind=node['kind']
            def add(head,value,record=0):
                result.append(PrefixDecision(stage,QueryKey(head,'mask',slot,tree_path=path,record_index=record),value))
            anchor=node['color_source'];present=set(node['present_fields'])
            fields=tuple(f for f in optional[kind] if f in present)
            if present-required[(kind,anchor)]!=set(fields):raise ValueError('incomplete fixed structural field layout')
            add('struct_kind',kind);add('struct_fields_'+kind,fields)
            if node['inversion']['present']:add('struct_invert',node['inversion']['value'])
            if node['incoming_mode'] is not None:add('struct_edge',node['incoming_mode'])
            if kind=='combine':add('struct_children',node['record_count'])
            if kind in ('brush','polygon'):add('struct_records',node['record_count'])
            if kind=='color':add('struct_color_source',anchor)
            if kind=='brush':
                # Only marker-template KEYS enter earlier-stage features.
                # Erase/opacity/hardness values remain exclusively in G.
                template=_template_node(packet['template'],path)
                for i,dab in enumerate(template['dabs']):
                    selected=tuple(f for f in dab_fields if f in dab)
                    if set(dab)-{'point','radius'}!=set(selected):raise ValueError('unsupported fixed dab field layout')
                    add('struct_dab_fields',selected,i)
    result.sort(key=lambda p:(STAGES.index(p.stage),p.query.target_slot,p.query.tree_path,
        p.query.head,p.query.record_index,p.query.component_index))
    return tuple(result)


def _signature(decoder):
    try:
        return (decoder.role,tuple((n,m.training) for n,m in decoder.named_modules()),
            tuple((n,id(p),p.data_ptr(),str(p.device),str(p.dtype),tuple(p.shape),p._version,p.requires_grad) for n,p in decoder.named_parameters()))
    except RuntimeError as error:raise ConditionalGeometryHeld('ordinary decoder tensors required') from error


def run_geometry(decoder,memory,specs,schema,*,expected_source_sha256,max_G_queries,max_prefix_events,
                 max_fingerprint_bytes,numerical_profile,teacher_forced=False,generator=None,replay=None):
    require_sha(expected_source_sha256,'immutable original source')
    if type(numerical_profile) is not DecoderNumericalProfile:
        raise ConditionalGeometryHeld('explicit source-bound decoder numerical profile required')
    numerical_identity=numerical_profile.verify()
    if (type(decoder) is not SharedDecoder or type(memory) is not MemoryBank or decoder.training
            or decoder.role!=memory.role or memory.source_sha256!=(expected_source_sha256,)
            or type(specs) is not list or len(specs)>MAX_MASKS
            or type(teacher_forced) is not bool
            or sum((teacher_forced,generator is not None,replay is not None))!=1
            or any(type(v) is not int or v<0 for v in (max_G_queries,max_prefix_events))):
        raise ConditionalGeometryHeld('one exact own-role source, fixed mask structure, budget and collection mode required')
    memory.verify()
    if decoder.role=='reference' and (any(p.requires_grad for p in decoder.parameters())
            or any(t.requires_grad for t in memory.hidden_states)):
        raise ConditionalGeometryHeld('independent reference parameters/memory must remain frozen')
    dims={k:getattr(decoder.config,k) for k in ('memory_width','memory_layers','width','layers','attention_heads','feedforward_width')}
    if digest(geometry_config(schema,**dims).to_dict())!=digest(decoder.config.to_dict()):
        raise ConditionalGeometryHeld('actual native G and literal structure head registry differs')
    registry=GeometryRegistry(schema);original=copy.deepcopy(specs);original_sha=digest(original)
    prepared=[registry.prepare(spec,mask_slot=i) for i,spec in enumerate(specs)]
    prefixes=_prefixes(prepared,schema)
    entries=[(slot,index,entry) for slot,events in enumerate(prepared) for index,entry in enumerate(events.packet['queries'])]
    points=sum(e.packet['physical_points'] for e in prepared)
    if len(entries)>max_G_queries or len(prefixes)>max_prefix_events or points>MAX_POINTS:
        raise ConditionalGeometryHeld('complete fixed geometry/prefix count exceeds declared bound before model forward')
    code=_code();signature=_signature(decoder);before=decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
    geometry_condition={'schema_sha256':digest(schema),'source_sha256':expected_source_sha256,
        'actual_context_sha256':memory.context_sha256,'fixed_structures':[e.structure_sha256 for e in prepared],
        'literal_structural_prefix':[asdict(p) for p in prefixes],
        'max_G_queries':max_G_queries,'max_prefix_events':max_prefix_events,
        'decoder_numerical_profile':numerical_identity}
    grammar=digest({'condition':geometry_condition,'registry':registry.identity,'code':code,
        'scope':'conditional fixed-structure G; no S/T probability law'})
    distribution_id=digest({'decoder':before,'own_backbone_component':memory.component_sha256,
        'context':memory.context_sha256})
    trace=TraceSession(grammar,distribution_id,anchor=decoder.query_head.weight.sum()*0,
        replay=replay['trace'] if replay is not None else None)
    queries=[]
    for _,_,entry in entries:
        q=copy.deepcopy(entry['query']);q['tree_path']=tuple(q['tree_path']);queries.append(QueryKey(**q))
    numerical_profile.verify()
    if queries:
        raws=decoder('G',(tuple(queries),),memory,prefixes=(prefixes,))[0]
    else:raws=()
    if len(raws)!=len(entries):raise ConditionalGeometryHeld('complete one-pass G head outputs required')
    local_values=[[] for _ in prepared]
    for (slot,index,entry),query,raw in zip(entries,queries,raws):
        event=prepared[slot]._event(index,raw,local_values[slot])
        value=trace.decision(query.event_path('G'),'G',event,generator=generator,
            teacher_forced=teacher_forced,observed=entry['value'] if teacher_forced else None)
        local_values[slot].append(value)
    if queries:
        trace.checkpoint('G',completion_bound({'calls':128,'points':1024,'masks':16},
            operation_calls=0,masks=len(prepared),fixed_points=points))
    receipt=trace.finish();scores=trace.scores()
    materialized=[events.materialize(values) for events,values in zip(prepared,local_values)]
    if teacher_forced and digest(materialized)!=original_sha:
        raise ConditionalGeometryHeld('original fixed-mask controls/types/omissions changed')
    memory.verify();registry.verify();numerical_profile.verify()
    after=decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
    if before!=after or _signature(decoder)!=signature or _code()!=code or digest(specs)!=original_sha:
        raise ConditionalGeometryHeld('decoder, source structure, code or mode changed during conditional G')
    return {'trace':receipt,'scores':scores,'raws':raws,'values_by_mask':local_values,
        'specs':materialized,'mask_calls':[{'op':'mask','params':{'name':ALIASES[i],'spec':spec}}
            for i,spec in enumerate(materialized)],'geometry_condition':geometry_condition,
        'geometry_condition_sha256':digest(geometry_condition),'neural_passes':int(bool(queries)),
        'G_queries':len(queries),'literal_prefix_events':len(prefixes),'physical_points':points,
        'decoder_fingerprint_before':before,'decoder_fingerprint_after':after,
        'conditional_on_fixed_structure':True,'S_T_probability_implemented':False,
        'full_neural_grammar_qualified':False,'full_program_legality_checked':False,
        'actual_raster_required_before_V':True,'source_photo_calls':0,
        'stage_aggregation':'one pooled G mean over all scored geometry events across all masks',
        'optimizer_steps':0,'training_updates':0}
