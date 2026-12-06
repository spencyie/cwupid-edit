"""Round13 §§2–4/core§18.2 conditional fixed-structure G→native raster→V.

All mask kinds and twenty global/local numeric operations, original fields,
order and aliases preserved. S/T structure and operation/field selection are
LITERAL CONDITIONS, not scored decisions or unit-probability actions. Do not
use these conditional likelihoods as a whole-program RL policy likelihood.
"""
import copy
import itertools
from dataclasses import asdict
import hashlib
from pathlib import Path
import torch
import recipe_renderer
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from policy_decoder_v1 import DecoderConfig,HeadSpec,OperationSpec,QueryKey,PrefixDecision,SharedDecoder,MemoryBank,observe_rasters
from policy_decoder_numeric_v1 import DecoderNumericalProfile
from policy_mask_geometry_events_v1 import GeometryRegistry
from policy_mask_geometry_decoder_v1.controller import geometry_config,_prefixes,_signature
from policy_native_numeric_profile_v1.controller import OPERATIONS as BASE_OPERATIONS,_fields as _base_fields,EXTRA as BASE_EXTRA
from policy_probability_v1 import TraceSession,completion_bound
from policy_probability_v1.integer_transport import encode_integer_observations,restore_integer_observations
from policy_symbols_v1 import encode_mask_symbols,restore_mask_symbols
from policy_symbols_v1.binding import ALIASES




TYPED=('bw','grain')
EXTRA=(*BASE_EXTRA,*TYPED)
OPERATIONS=tuple(sorted((*BASE_OPERATIONS,*TYPED)))
BOOLEAN_VALUES=(False,True,'False','True')


def _fields(schema):
    from policy_grain_profile_v1.controller import defaults as grain_defaults
    layout,definitions,defaults=_base_fields(schema)
    for op in TYPED:
        definition=next(x for x in schema['$defs']['call']['oneOf'] if x['properties']['op']['const']==op)['properties']['params']
        names=layout.subsets[op].fields
        if definition.get('required') or definition['additionalProperties'] is not False:raise ValueError('complete native mixed optional field-set domain required')
        definitions[op]={name:copy.deepcopy(definition['properties'][name]) for name in names};defaults[op]={}
        for name,spec in definitions[op].items():
            if op=='grain':
                if name=='GrainSeed':
                    if spec!={'type':'integer','minimum':0,'maximum':2147483647}:raise ValueError('exact native integer seed support required')
                    defaults[op][name]=None
                else:
                    if spec!={'type':'number','minimum':0,'maximum':100}:raise ValueError('exact native grain interval required')
                    defaults[op][name]=grain_defaults()[name]
            elif name=='ConvertToGrayscale':
                if spec!={'oneOf':[{'type':'boolean'},{'enum':['True','False']}]}:raise ValueError('exact public bool/string flag support required')
                defaults[op][name]=None
            else:
                if spec!={'type':'number','minimum':-100,'maximum':100} or recipe_renderer.DEFAULTS.get(name,0)!=0:
                    raise ValueError('exact native BW numeric support/default required')
                defaults[op][name]=0
    return layout,definitions,defaults


def _value_head(op,field,spec,default):
    name=_head(op,field)
    if op=='grain' and field=='GrainSeed':return HeadSpec(name,'uniform_integer',('V',),low=0,high=2147483647)
    if op=='bw' and field=='ConvertToGrayscale':return HeadSpec(name,'categorical',('V',),values=BOOLEAN_VALUES)
    return HeadSpec(name,'normal',('V',),low=spec['minimum'],high=spec['maximum'],defaults=() if default is None else(default,))


def _head(op,field):return op+'__'+field if op in EXTRA else field

def _field(op,head):
    prefix=op+'__'
    if op in EXTRA:
        if not head.startswith(prefix):raise MixedValuesHeld('qualified native value head required')
        return head[len(prefix):]
    return head


def _fieldsets(schema,op,layout):
    if op not in BASE_EXTRA:return layout.subsets[op].categorical_values(max_categories=16383)
    definition=next(x for x in schema['$defs']['call']['oneOf'] if x['properties']['op']['const']==op)['properties']['params']
    required=set(definition['required'])-{'target'}
    optional=tuple(sorted(set(definition['properties'])-{'target'}-required))
    return tuple(tuple(sorted(required|set(choice))) for n in range(len(optional)+1) for choice in itertools.combinations(optional,n))


class MixedValuesHeld(RuntimeError):pass


def _code():
    import recipe_renderer,policy_detail_v4.operators as detail
    import policy_renderer_v3,policy_colour_v9.runtime as colour,policy_colour_v9.operators as colour_ops
    import algorithmic_tools_20261022.resolution_v2.clarity_v2 as clarity
    import algorithmic_tools_20261022.colored_v2.dehaze_v2 as dehaze
    import policy_mask_geometry_decoder_v1.controller as geometry
    import policy_global_numeric_profile_v1.controller as numeric
    import policy_hsl_numeric_profile_v1.controller as hsl
    import policy_native_numeric_profile_v1.controller as native
    import policy_grain_profile_v1.controller as grain
    return {m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
        for m in (recipe_renderer,detail,geometry,numeric,hsl,native,grain,policy_renderer_v3,colour,colour_ops,clarity,dehaze)} | {
        n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
        for n in ('__init__.py','controller.py')}


def mixed_fixed_config(schema,*,memory_width,memory_layers,width,layers,attention_heads,feedforward_width):
    dims=dict(memory_width=memory_width,memory_layers=memory_layers,width=width,layers=layers,
        attention_heads=attention_heads,feedforward_width=feedforward_width)
    g=geometry_config(schema,**dims);layout,definitions,defaults=_fields(schema);heads=list(g.heads)
    operations=[OperationSpec('mask',False,True)]
    for op in OPERATIONS:
        local=any(name==op and slot>=0 for name,slot in layout.slots);global_allowed=(op,-1) in layout.slots
        operations.append(OperationSpec(op,global_allowed,local))
        # These heads encode already fixed literal conditions only. Their
        # outputs are never queried/scored; original field presence stays literal.
        heads.extend((HeadSpec('fixed_'+op+'_presence','presence',('S',)),
            HeadSpec('fixed_hsl_fields','knot_vector',('S',),size=24,minimum=1,maximum=24) if op=='hsl' else
            HeadSpec('fixed_'+op+'_fields','categorical',('S',),values=_fieldsets(schema,op,layout))))
        heads.extend(_value_head(op,f,s,defaults[op][f]) for f,s in definitions[op].items())
    return DecoderConfig(**dims,operations=tuple(operations),heads=tuple(heads))


def project_mixed_original(calls,schema):
    original_sha=digest(calls)
    if type(calls) is not list or any(type(c) is not dict or c.get('op') not in (*OPERATIONS,'mask') for c in calls):
        raise ValueError('whole original outside fixed mask/twenty-two mixed value operation scope; no field dropping')
    transport=encode_integer_observations(calls,schema)
    symbols=encode_mask_symbols(transport['semantic_calls'],schema);bound=symbols['bound_calls']
    _,definitions,_=_fields(schema)
    specs={c['params']['name']:copy.deepcopy(c['params']['spec']) for c in bound if c['op']=='mask'}
    if set(specs)!=set(ALIASES[:len(specs)]):raise ValueError('actual sorted original masks must occupy contiguous canonical slots')
    selected={}
    for index,call in enumerate(bound):
        if call['op']=='mask':continue
        op=call['op'];params=call['params'];target=-1 if 'target' not in params else ALIASES.index(params['target'])
        fields=tuple(sorted(set(params)-{'target'}))
        if not set(fields)<=set(definitions[op]):raise ValueError('unmapped original numeric field')
        key=(op,target)
        if key in selected:raise ValueError('duplicate absolute operation/target slot')
        selected[key]={'call_index':index,'fields':fields,'params':copy.deepcopy(params)}
    if digest(calls)!=original_sha:raise RuntimeError('original changed during projection')
    return {'transport':transport,'symbols':symbols,'calls':copy.deepcopy(bound),
        'mask_specs':[specs[ALIASES[i]] for i in range(len(specs))],
        'selected':selected,'original_sha256':original_sha}


def _fixed_prefix(prepared,selected,schema,config):
    result=list(_prefixes(prepared,schema));masks=len(prepared)
    for op in config.operations:
        if op.name=='mask':continue
        for slot in (*((-1,) if op.global_allowed else ()),*(range(masks) if op.local_allowed else ())):
            key=(op.name,slot);present=key in selected
            result.append(PrefixDecision('S',QueryKey('fixed_'+op.name+'_presence',op.name,slot),present))
            if present:
                value=tuple(bool(f in selected[key]['fields']) for f in _fields(schema)[1]['hsl']) if op.name=='hsl' else selected[key]['fields']
                result.append(PrefixDecision('S',QueryKey('fixed_'+op.name+'_fields',op.name,slot),value))
    return tuple(result)


def run_mixed_fixed(decoder,memory,renderer,source_rgb,schema,*,fixed_calls,max_G_queries,max_V_queries,
              max_fixed_prefix_events,max_V_prefix_events,max_fingerprint_bytes,numerical_profile,
              teacher_forced=False,generator=None,replay=None):
    if (type(decoder) is not SharedDecoder or type(memory) is not MemoryBank or decoder.training or decoder.role!=memory.role
            or type(numerical_profile) is not DecoderNumericalProfile or memory.source_sha256!=(pixel_sha256(source_rgb),)
            or type(teacher_forced) is not bool or sum((teacher_forced,generator is not None,replay is not None))!=1
            or any(type(n) is not int or n<0 for n in (max_G_queries,max_V_queries,max_fixed_prefix_events,max_V_prefix_events))):
        raise MixedValuesHeld('one immutable own-role source, explicit numerical profile/mode/bounds required')
    numerical=numerical_profile.verify();memory.verify()
    if decoder.role=='reference' and (any(p.requires_grad for p in decoder.parameters()) or any(t.requires_grad for t in memory.hidden_states)):
        raise MixedValuesHeld('independent reference model and memory must be frozen')
    dims={k:getattr(decoder.config,k) for k in ('memory_width','memory_layers','width','layers','attention_heads','feedforward_width')}
    if digest(decoder.config.to_dict())!=digest(mixed_fixed_config(schema,**dims).to_dict()):raise MixedValuesHeld('complete fixed G/V registry differs')
    projection=project_mixed_original(fixed_calls,schema);registry=GeometryRegistry(schema)
    prepared=[registry.prepare(spec,mask_slot=i) for i,spec in enumerate(projection['mask_specs'])]
    prefix=_fixed_prefix(prepared,projection['selected'],schema,decoder.config)
    entries=[(slot,index,e) for slot,events in enumerate(prepared) for index,e in enumerate(events.packet['queries'])]
    gqueries=[]
    for _,_,entry in entries:
        query=copy.deepcopy(entry['query']);query['tree_path']=tuple(query['tree_path']);gqueries.append(QueryKey(**query))
    vqueries=tuple(QueryKey(_head(op,field),op,slot) for (op,slot),value in sorted(projection['selected'].items()) for field in value['fields'])
    if (len(gqueries)>max_G_queries or len(vqueries)>max_V_queries or len(prefix)>max_fixed_prefix_events
            or vqueries and len(prefix)+len(gqueries)>max_V_prefix_events):
        raise MixedValuesHeld('complete fixed G/V/prefix domain exceeds bound before neural work; no truncation')
    points=sum(e.packet['physical_points'] for e in prepared)
    bound=completion_bound({'calls':128,'points':1024,'masks':16},operation_calls=len(projection['selected']),masks=len(prepared),fixed_points=points)
    if not bound['necessary_count_bounds_fit']:raise MixedValuesHeld('fixed original count bound differs')
    source_sha=memory.source_sha256[0];renderer_sha=digest(renderer.identity);code=_code();signature=_signature(decoder)
    before=decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
    condition={'schema_sha256':digest(schema),'source_sha256':source_sha,'context_sha256':memory.context_sha256,
        'literal_prefix':[asdict(p) for p in prefix],'fixed_mask_structures':[e.structure_sha256 for e in prepared],
        'G_keys':[asdict(q) for q in gqueries],'V_keys':[asdict(q) for q in vqueries],
        'renderer_sha256':renderer_sha,'render_qualification_identity':copy.deepcopy(getattr(renderer,'qualification_identity',None)),
        'numerical_profile':numerical,'bounds':[max_G_queries,max_V_queries,max_fixed_prefix_events,max_V_prefix_events]}
    grammar=digest({'scope':'conditional fixed S/T plus fixed operation/field selection; joint G/V only','condition':condition,'registry':registry.identity,'code':code})
    trace=TraceSession(grammar,digest({'decoder':before,'component':memory.component_sha256,'context':memory.context_sha256}),
        anchor=decoder.query_head.weight.reshape(-1)[0],replay=replay['trace'] if replay is not None else None)
    def decide(query,stage,law,observed):
        return trace.decision(query.event_path(stage),stage,law,generator=generator,teacher_forced=teacher_forced,
            observed=observed if teacher_forced else None)
    numerical_profile.verify()
    graws=decoder('G',(tuple(gqueries),),memory,prefixes=(prefix,))[0] if gqueries else ()
    if len(graws)!=len(entries):raise MixedValuesHeld('one complete parallel G result required')
    values=[[] for _ in prepared];geometry_prefix=[]
    for (slot,index,entry),query,raw in zip(entries,gqueries,graws):
        value=decide(query,'G',prepared[slot]._event(index,raw,values[slot]),entry['value'])
        values[slot].append(value);geometry_prefix.append(PrefixDecision('G',query,value))
    if gqueries and not trace.checkpoint('G',bound):raise MixedValuesHeld('fixed structure unexpectedly stopped')
    specs=[events.materialize(v) for events,v in zip(prepared,values)]
    structural=[{'op':'mask','params':{'name':ALIASES[i],'spec':spec}} for i,spec in enumerate(specs)]
    raster=None;vraws=()
    if vqueries:
        # Round13§2: actual sampled geometry on immutable source, before V.
        numerical_profile.verify();memory.verify()
        raster=observe_rasters(renderer,source_rgb,structural,expected_renderer_sha256=renderer_sha)
        vraws=decoder('V',(vqueries,),memory,prefixes=(prefix+tuple(geometry_prefix),),
            rasters=(raster,),structural_program_sha256=(digest(structural),))[0]
    if len(vraws)!=len(vqueries):raise MixedValuesHeld('one complete parallel V result required')
    program=copy.deepcopy(projection['calls'])
    for call in program:
        if call['op']=='mask':call['params']['spec']=copy.deepcopy(specs[ALIASES.index(call['params']['name'])])
    for query,raw in zip(vqueries,vraws):
        entry=projection['selected'][(query.operation,query.target_slot)]
        law=decoder.config.heads[decoder._heads[query.head]].distribution(raw)
        field=_field(query.operation,query.head)
        program[entry['call_index']]['params'][field]=decide(query,'V',law,entry['params'][field])
    receipt=trace.finish();scores=trace.scores();restored=None
    if teacher_forced:
        symbols=copy.deepcopy(projection['symbols']);symbols['bound_calls']=program
        semantic=restore_mask_symbols(symbols,schema,original_program_sha256=projection['symbols']['original_program_sha256'])
        transport=copy.deepcopy(projection['transport']);transport['semantic_calls']=semantic
        restored=restore_integer_observations(transport,schema,original_program_sha256=projection['original_sha256'])
        if digest(restored)!=projection['original_sha256']:raise MixedValuesHeld('exact original restoration differs')
    memory.verify();numerical_profile.verify();registry.verify()
    for event in prepared:event.verify()
    after=decoder.fingerprint(max_tensor_bytes=max_fingerprint_bytes)
    if (before!=after or signature!=_signature(decoder) or code!=_code() or digest(renderer.identity)!=renderer_sha
            or digest(getattr(renderer,'qualification_identity',None))!=digest(condition['render_qualification_identity'])
            or pixel_sha256(source_rgb)!=source_sha or digest(fixed_calls)!=projection['original_sha256']):
        raise MixedValuesHeld('model, graph, source, renderer, code or original changed during fixed G/V')
    return {'trace':receipt,'scores':scores,'program':program,'restored_original_calls':restored,
        'condition':condition,'condition_sha256':digest(condition),'G_raws':graws,'V_raws':vraws,
        'neural_passes':int(bool(gqueries))+int(bool(vqueries)),'G_queries':len(gqueries),'V_queries':len(vqueries),
        'literal_prefix_events':len(prefix),'physical_points':points,'sampled_structural_program':structural,
        'raster_observation':raster.body if raster is not None else None,'structural_render_invocations':int(bool(vqueries)),
        'decoder_fingerprint_before':before,'decoder_fingerprint_after':after,
        'conditional_S_T_and_selection':True,'native_extra_numeric_operations':list(BASE_EXTRA),'additional_mixed_operations':list(TYPED),'GrainSeed_law':'fixed uniform integer0..2147483647, not learned','boolean_flag_values':BOOLEAN_VALUES,'HSL_selection_scored':False,'HSL_fields_condition_encoding':'literal24-bit vector; no joint-subset law activated','S_T_probability_implemented':False,
        'full_neural_grammar_qualified':False,'full_program_legality_checked':False,
        'stage_aggregation':'one pooled G mean plus one pooled V mean; literal conditions unscored',
        'optimizer_steps':0,'training_updates':0,'production_labels':0}
