"""Source-bound24 value-operation profile plus masks, sharing one neural trace.

The look metadata cannot qualify its own renderer. Entry and every engine guard
must compare this profile's data with the actual metered renderer/catalog. This
module does not broaden any production decoder or accept arbitrary callbacks.
"""
import copy
from dataclasses import asdict
import hashlib
from pathlib import Path

from action_units_v2 import digest, canonical
from policy_decoder_v1 import DecoderConfig, OperationSpec, QueryKey
from policy_joint_editor_v1 import controller as joint
from policy_joint_curve_editor_v1 import controller as curve
from policy_look_program_events_v1 import events as looks
from policy_look_program_events_v1.resources import profile_binding, verify_inventory
from policy_masks_v3 import MAX_MASKS
from policy_mask_structure_events_v1 import project_structure
from policy_probability_v1.integer_transport import encode_integer_observations
from policy_symbols_v1 import encode_mask_symbols
from policy_symbols_v1.binding import ALIASES

VERSION='coherent-all-observed-native-mask-editor/1'
OPERATIONS=tuple(sorted((*curve.OPERATIONS,'look')))
NUMERIC_METHODS=curve.NUMERIC_METHODS
PHASE_METHODS=curve.PHASE_METHODS


def _code():
    return {**{'curve/'+k:v for k,v in curve._code().items()},
            **{'look/'+k:v for k,v in looks._code().items()},
            **{'policy_joint_observed_editor_v1/'+name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in ('__init__.py','controller.py')}}


def _stats(paths):
    result={}
    for path in paths:
        try:stat=Path(path).stat()
        except OSError as error:raise joint.JointEditorHeld('bound look resource missing') from error
        result[path]=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    return result


def _runtime_equal(profile,renderer):
    # Data equality, not a replaceable instance callback. The exact-class engine
    # seam also repeats these predicates before forward/RNG and at every guard.
    return (type(getattr(renderer,'identity',None)) is dict
            and digest(renderer.identity)==profile.identity['renderer_identity_sha256']
            and renderer.identity.get('look_catalog_sha256')==profile.identity['catalog_sha256']
            and digest(getattr(renderer,'look_catalog',None))==profile.identity['catalog_sha256'])


class ObservedJointProfile:
    operations=OPERATIONS

    def __init__(self,schema,*,look_inventory,renderer_identity):
        self.schema=copy.deepcopy(schema);self.curve=curve.CurveJointProfile(schema)
        self.look=looks.LookRegistry(schema);self.layout=self.curve.layout
        self.inventory=verify_inventory(look_inventory)
        self.binding=profile_binding(self.look,self.inventory,renderer_identity)
        if not self.binding['catalog_matches_supplied_runtime_identity']:
            raise joint.JointEditorHeld('complete authenticated59-look resource/runtime identity required; no support narrowing')
        self._resource_stats=_stats(self.inventory['source_files'])
        self._projection_helper=getattr(curve,'_PROJECT_CURVE_ORIGINAL',None)
        self.identity={'version':VERSION,'schema_sha256':digest(self.schema),'operations':list(OPERATIONS),
            'curve_identity':copy.deepcopy(self.curve.identity),'look_identity':copy.deepcopy(self.look.identity),
            'resource_inventory_sha256':self.inventory['inventory_sha256'],
            'inventory_body_sha256':digest(self.inventory),'binding':copy.deepcopy(self.binding),
            'renderer_identity_sha256':self.binding['supplied_renderer_identity_sha256'],
            'catalog_sha256':self.inventory['catalog_sha256'],'code_sha256':_code(),
            'reviewed_projection_helper_available':self._projection_helper is not None,
            'phase_methods':list(PHASE_METHODS),'resource_stat_binding':copy.deepcopy(self._resource_stats),
            'scope':'explicit24 observed value operations plus masks; metadata constructor alone cannot qualify actual renderer',
            'default_or_production_activation':False,'training_admission':False}
        self._identity_sha=digest(self.identity)

    def verify(self,schema):
        if (not curve._bound(self.curve,curve.CurveJointProfile,(*NUMERIC_METHODS,*PHASE_METHODS))
                or type(self.look) is not looks.LookRegistry
                or digest(schema)!=self.identity['schema_sha256'] or digest(self.schema)!=self.identity['schema_sha256']
                or digest(self.identity)!=self._identity_sha or _code()!=self.identity['code_sha256']
                or self.operations!=OPERATIONS or list(self.operations)!=self.identity['operations']
                or digest(self.curve.identity)!=digest(self.identity['curve_identity'])
                or digest(self.look.identity)!=digest(self.identity['look_identity'])
                or digest(self.inventory)!=self.identity['inventory_body_sha256']
                or self.binding!=self.identity['binding'] or self.layout is not self.curve.layout
                or self._projection_helper is not getattr(curve,'_PROJECT_CURVE_ORIGINAL',None)
                or getattr(curve,'project_curve_original',None) is not self._projection_helper
                or (self._projection_helper is not None)!=self.identity['reviewed_projection_helper_available']
                or self._resource_stats!=self.identity['resource_stat_binding']
                or _stats(self.inventory['source_files'])!=self._resource_stats):
            raise joint.JointEditorHeld('observed profile source/schema/receiver/resource/domain identity drift')
        self.curve.verify(schema);self.look.verify()

    def slots(self,schema,masks):
        self.verify(schema)
        if type(masks) is not int or not 0<=masks<=MAX_MASKS:
            raise joint.JointEditorHeld('literal actual mask count required')
        return tuple(sorted((*self.curve.slots(schema,masks),*(('look',slot) for slot in self.look.slots(masks)))))

    def value_head(self,operation,field):
        return self.look.value_head(field) if operation=='look' else self.curve.value_head(operation,field)

    def value_field(self,operation,head):
        return self.look.value_field(head) if operation=='look' else self.curve.value_field(operation,head)

    def fieldset_observed(self,operation,fields):
        return self.look.fieldset_observed(fields) if operation=='look' else self.curve.fieldset_observed(operation,fields)

    def fieldset_selected(self,operation,fields):
        return self.look.fieldset_selected(fields) if operation=='look' else self.curve.fieldset_selected(operation,fields)

    def config(self,schema,**dimensions):
        self.verify(schema);base=self.curve.config(schema,**dimensions);definition=self.layout.operations['look']
        operations=tuple(sorted((*base.operations,OperationSpec('look',definition['global'],definition['local'])),key=lambda op:op.name))
        heads={h.name:h for h in base.heads};additional={h.name:h for h in self.look.config_heads()}
        if set(heads)&set(additional):raise joint.JointEditorHeld('look/curve shared head collision')
        heads.update(additional)
        return DecoderConfig(**dimensions,operations=operations,heads=tuple(heads.values())).checked()

    def resource_bounds(self,schema):
        self.verify(schema);bounds=self.curve.resource_bounds(schema);targets=len(self.look.slots(MAX_MASKS))
        bounds['max_prefix_events']+=2*targets
        bounds['max_stage_queries']+=3*targets
        return bounds

    def project_teacher(self,calls,schema):
        self.verify(schema)
        if self._projection_helper is None:raise joint.JointEditorHeld('reviewed shared pure whole-program projection helper not installed')
        return self._projection_helper(calls,schema,self.curve.curves,operations=OPERATIONS)

    def phase_S_queries(self,schema,masks):return self.curve.phase_S_queries(schema,masks)

    def phase_S_selection(self,selected,projection,choose):return self.curve.phase_S_selection(selected,projection,choose)

    def phase_bound(self,selected,selections,g_values,*,masks,noncurve_points,unresolved=(),limits):
        return self.curve.phase_bound(selected,selections,g_values,masks=masks,noncurve_points=noncurve_points,unresolved=unresolved,limits=limits)

    def phase_G_plan(self,selections):return self.curve.phase_G_plan(selections)

    def phase_V_plan(self,selections,g_values):return self.curve.phase_V_plan(selections,g_values)

    def phase_observed(self,projection,stage,entry):return self.curve.phase_observed(projection,stage,entry)

    def phase_validate_V(self,plan,raws,*,selections,g_values):
        return self.curve.phase_validate_V(plan,raws,selections=selections,g_values=g_values)

    def phase_V_law(self,entry,raw,*,selections,g_values,previous_values,context):
        return self.curve.phase_V_law(entry,raw,selections=selections,g_values=g_values,previous_values=previous_values,context=context)

    def phase_finish_V(self,context,actual_values):return self.curve.phase_finish_V(context,actual_values)

    def phase_sample_value(self,law,generator):return self.curve.phase_sample_value(law,generator)

    def phase_materialize(self,selections,g_values,v_values):return self.curve.phase_materialize(selections,g_values,v_values)

    def phase_points(self,g_values):return self.curve.phase_points(g_values)


def observed_joint_config(schema,*,look_inventory,renderer_identity,**dimensions):
    return ObservedJointProfile(schema,look_inventory=look_inventory,renderer_identity=renderer_identity).config(schema,**dimensions)


def resource_bounds(schema,*,look_inventory,renderer_identity):
    return ObservedJointProfile(schema,look_inventory=look_inventory,renderer_identity=renderer_identity).resource_bounds(schema)


def project_teacher(calls,schema,*,look_inventory,renderer_identity):
    return ObservedJointProfile(schema,look_inventory=look_inventory,renderer_identity=renderer_identity).project_teacher(calls,schema)


def _metadata_sidecars(item,original,schema,*,remaining_bytes):
    """Cross-bind fresh exact producer-owned sidecars, not an external label.

    The Curve producer has already performed the full public inverse/re-encode
    against the source original. This consumer adds cross-row/receipt binding
    and transfers that already-owned data without another whole deepcopy.
    Serialized bytes are bounded; this is not a Python/RSS allocation claim.
    """
    if type(remaining_bytes) is not int or remaining_bytes<0:
        raise joint.JointEditorHeld('literal remaining metadata sidecar-byte cap required')
    sidecars=item.get('sidecars')
    if type(sidecars) is not dict or set(sidecars)!={'transport','symbols','bound_calls'}:
        raise joint.JointEditorHeld('complete exact source-bound compiled metadata sidecars required')
    payload=canonical(sidecars);used=len(payload)
    if used>remaining_bytes:raise joint.JointEditorHeld('owned metadata sidecar serialized-byte cap exceeded')
    transport=sidecars['transport'];symbols=sidecars['symbols'];bound=sidecars['bound_calls']
    if (hashlib.sha256(payload).hexdigest()!=item.get('sidecars_sha256')
            or type(transport) is not dict or set(transport)!={'schema','schema_sha256','original_program_sha256',
                'semantic_calls','integer_float_representations','transport_sha256'}
            or type(symbols) is not dict or set(symbols)!={'schema','schema_sha256','original_program_sha256',
                'original_names_by_slot','bound_calls','binding_contract','binding_sha256'}
            or type(bound) is not list):
        raise joint.JointEditorHeld('metadata sidecar shape/digest differs')
    original_sha=digest(original);schema_sha=digest(schema)
    if (item.get('original_sha256')!=original_sha or digest(item.get('restored_calls'))!=original_sha
            or transport['schema']!='original-integer-event-transport/1'
            or transport['schema_sha256']!=schema_sha or transport['original_program_sha256']!=original_sha
            or digest({k:v for k,v in transport.items() if k!='transport_sha256'})!=transport['transport_sha256']
            or symbols['schema']!='reversible-mask-symbols/1' or symbols['schema_sha256']!=schema_sha
            or symbols['original_program_sha256']!=digest(transport['semantic_calls'])
            or digest({k:v for k,v in symbols.items() if k!='binding_sha256'})!=symbols['binding_sha256']
            or digest(symbols['bound_calls'])!=digest(bound) or digest(bound)!=item.get('bound_calls_sha256')):
        raise joint.JointEditorHeld('metadata sidecar source/schema/transport/symbol/row binding differs')
    return transport,symbols,bound,used


def _metadata_batch_receipt(batch,calls_batch,*,registry_sha256,schema_name,ceilings):
    fields={'schema','registry_sha256','input_sha256','records','records_count','input_bytes','calls',
        'curve_points','ceilings','complete','source_photo_calls','renderer_calls','neural_calls'}
    if (type(batch) is not dict or set(batch)!=fields or type(batch.get('records')) is not list
            or type(batch.get('records_count')) is not int
            or batch['records_count']!=len(calls_batch) or len(batch['records'])!=len(calls_batch)
            or batch.get('complete') is not True or batch.get('input_sha256')!=digest(calls_batch)
            or batch.get('registry_sha256')!=registry_sha256 or batch.get('schema')!=schema_name
            or type(batch.get('ceilings')) is not list or batch['ceilings']!=ceilings
            or type(batch.get('input_bytes')) is not int or batch['input_bytes']!=len(canonical(calls_batch))
            or any(type(batch.get(k)) is not int or batch[k]!=0 for k in ('source_photo_calls','renderer_calls','neural_calls'))):
        raise joint.JointEditorHeld('complete exact metadata producer batch/input/row receipt required')
    return batch['records']


_REVIEWED_METADATA_SIDECARS=_metadata_sidecars
_REVIEWED_METADATA_RECEIPT=_metadata_batch_receipt


def metadata_batch(profile,calls_batch,*,max_records,max_input_bytes,max_total_calls,max_total_curve_points,
                   max_owned_sidecar_bytes=2**26):
    """Explicit bounded metadata composition, distinct from public single prepare.

    Reuse the verified Curve batch restoration and independently bind complete
    native symbols/integer presentation and this profile's selections/queries.
    No model, raw logits, probability, raster or renderer is evaluated.
    """
    if (not curve._bound(profile,ObservedJointProfile,(*NUMERIC_METHODS,*PHASE_METHODS))
            or _metadata_sidecars is not _REVIEWED_METADATA_SIDECARS
            or _metadata_batch_receipt is not _REVIEWED_METADATA_RECEIPT):
        raise joint.JointEditorHeld('exact observed profile metadata receiver/helper required')
    if type(max_owned_sidecar_bytes) is not int or max_owned_sidecar_bytes<=0:
        raise joint.JointEditorHeld('explicit positive metadata sidecar serialized-byte cap required')
    profile.verify(profile.schema)
    if type(calls_batch) not in (list,tuple) or any(type(calls) is not list or any(
            type(call) is not dict or call.get('op') not in (*OPERATIONS,'mask') for call in calls) for calls in calls_batch):
        raise joint.JointEditorHeld('whole original outside explicit observed24 metadata batch; no dropping')
    batch=profile.curve.curves.metadata_batch(calls_batch,max_records=max_records,max_input_bytes=max_input_bytes,
        max_total_calls=max_total_calls,max_total_curve_points=max_total_curve_points)
    producer_records=_metadata_batch_receipt(batch,calls_batch,registry_sha256=profile.curve.curves._sha,
        schema_name=profile.curve.curves.identity['schema']+'/metadata_batch',
        ceilings=[max_records,max_input_bytes,max_total_calls,max_total_curve_points])
    records=[];owned_sidecar_bytes=0
    for original,item in zip(calls_batch,producer_records):
        if digest(original)!=item['original_sha256'] or digest(item['restored_calls'])!=item['original_sha256']:
            raise joint.JointEditorHeld('whole original/restored batch identity differs')
        transport,symbols,bound,used=_metadata_sidecars(item,original,profile.schema,
            remaining_bytes=max_owned_sidecar_bytes-owned_sidecar_bytes)
        owned_sidecar_bytes+=used
        selected={};masks={};ordinary_queries=[];s_values=[]
        for index,call in enumerate(bound):
            op=call['op'];params=call['params']
            if op=='mask':masks[params['name']]=copy.deepcopy(params['spec']);continue
            target=-1 if 'target' not in params else ALIASES.index(params['target']);key=(op,target)
            if key in selected:raise joint.JointEditorHeld('duplicate absolute operation/target slot')
            fields=tuple(sorted(set(params)-{'target'}))
            selection=profile.fieldset_observed(op,fields)
            if profile.fieldset_selected(op,selection)!=fields:
                raise joint.JointEditorHeld('exact profile field-selection transport differs')
            selected[key]={'call_index':index,'fields':fields,'params':copy.deepcopy(params)}
            s_values.append({'operation':op,'target_slot':target,'presence':True,'field_selection':selection})
        ordinary_queries=[asdict(QueryKey(profile.value_head(op,field),op,target))
            for (op,target),row in sorted(selected.items()) if op!='curves' for field in row['fields']]
        s_values.sort(key=lambda row:(row['operation'],row['target_slot']))
        if set(masks)!=set(ALIASES[:len(masks)]):raise joint.JointEditorHeld('contiguous canonical original masks required')
        specs=[masks[ALIASES[index]] for index in range(len(masks))]
        projection={'transport':transport,'symbols':symbols,'calls':bound,'specs':specs,'mask_specs':copy.deepcopy(specs),
            'structure':project_structure(specs,profile.schema),'selected':selected,'original_sha256':item['original_sha256'],
            'curve_original':{'S':item['S_values'],'G':item['G_values'],'V':item['V_values']}}
        records.append({'projection':projection,'selected_S_values':s_values,'ordinary_V_queries':ordinary_queries,
            'curve_G_plan':item['G_plan'],'curve_V_plan':item['V_plan'],'count_bound':item['count_bound'],
            'whole_original_restored':True})
    if (not curve._bound(profile,ObservedJointProfile,(*NUMERIC_METHODS,*PHASE_METHODS))
            or _metadata_sidecars is not _REVIEWED_METADATA_SIDECARS
            or _metadata_batch_receipt is not _REVIEWED_METADATA_RECEIPT):
        raise joint.JointEditorHeld('observed metadata receiver/function/helper binding changed before publication')
    profile.verify(profile.schema)
    if digest(calls_batch)!=batch['input_sha256']:
        raise joint.JointEditorHeld('original metadata batch changed before publication')
    return {'schema':VERSION+'/metadata_batch','profile_sha256':profile._identity_sha,
        'input_sha256':batch['input_sha256'],'records':records,'records_count':len(records),
        'input_bytes':batch['input_bytes'],'calls':batch['calls'],'curve_points':batch['curve_points'],
        'owned_sidecar_canonical_bytes':owned_sidecar_bytes,'max_owned_sidecar_bytes':max_owned_sidecar_bytes,
        'complete':True,'scope':'bounded complete metadata projection/selection/query readiness; distinct from public single prepare and neural/probability qualification',
        'source_photos':0,'renderer_calls':0,'neural_calls':0,'optimizer_steps':0}


def run_joint_observed_editor(decoder,memory,renderer,source_rgb,schema,*,look_inventory,**options):
    if '_numeric_profile' in options:raise joint.JointEditorHeld('observed wrapper owns its exact source-bound profile')
    profile=ObservedJointProfile(schema,look_inventory=look_inventory,renderer_identity=renderer.identity)
    if not _runtime_equal(profile,renderer):raise joint.JointEditorHeld('actual renderer object/catalog differs from bound look resources')
    result=joint.run_joint_editor(decoder,memory,renderer,source_rgb,schema,_numeric_profile=profile,**options)
    verify_inventory(profile.inventory);profile.verify(schema)
    if not _runtime_equal(profile,renderer):raise joint.JointEditorHeld('actual renderer/catalog changed during attempt')
    result['profile_version']=VERSION;result['native_value_operations']=list(OPERATIONS)
    result['authenticated_look_resource_binding']=copy.deepcopy(profile.binding)
    result['default_or_production_activation']=False;result['training_admission']=False
    return result
