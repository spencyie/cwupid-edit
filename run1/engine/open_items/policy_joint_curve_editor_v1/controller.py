"""Source-bound23 domain/curve phase registry for one shared neural trace.

No decoder forward, RNG or rendering is owned here. The shared engine owns
all attempted/stopped events and stage collection; this exact profile supplies
pure plans/laws and the already guarded native split sampler.
"""
import copy
import hashlib
from pathlib import Path

from action_units_v2 import digest
from policy_decoder_v1 import DecoderConfig, OperationSpec
from policy_joint_editor_v1 import controller as joint
from policy_joint_mixed_editor_v1 import controller as numeric
from policy_curve_program_events_v1 import events as curves
from policy_mask_structure_events_v1 import project_structure
from policy_masks_v3 import MAX_MASKS
from policy_parametric_split_events_v1.events import PreparedSplits
from policy_symbols_v1.binding import ALIASES

VERSION='coherent-mixed-native-mask-curve-twenty-three-editor/1'
OPERATIONS=tuple(sorted((*numeric.OPERATIONS,'curves')))
NUMERIC_METHODS=('verify','slots','config','project_teacher','resource_bounds','value_head',
                 'value_field','fieldset_observed','fieldset_selected')
PHASE_METHODS=('phase_S_queries','phase_S_selection','phase_bound','phase_G_plan','phase_V_plan',
               'phase_observed','phase_validate_V','phase_V_law','phase_sample_value',
               'phase_materialize','phase_points','phase_finish_V')


def _code():
    return {**{'mixed/'+k:v for k,v in numeric._code().items()},
            **{'curves/'+k:v for k,v in curves._code().items()},
            **{'joint/'+k:v for k,v in joint._code().items()},
            **{'policy_joint_curve_editor_v1/'+n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
               for n in ('__init__.py','controller.py')}}


def _bound(owner,cls,names):
    return type(owner) is cls and all(getattr(getattr(owner,n,None),'__self__',None) is owner
        and getattr(getattr(owner,n,None),'__func__',None) is cls.__dict__[n] for n in names)


def _templates(registry):
    result=[]
    for fields,template in sorted(registry._split_templates.items()):
        if not _bound(template,PreparedSplits,('verify','factor')) or template.registry is not registry.splits:
            raise joint.JointEditorHeld('exact own-registry split template/receiver required')
        result.append({'fields':list(fields),'condition':template.condition})
    return result


def _context_owner(context,registry):
    return (_bound(context,getattr(curves,'PreparedCurveValueContext',None),('verify','law','finish'))
            and context.registry is registry)


def project_curve_original(calls,schema,registry,*,operations):
    if (type(registry) is not curves.CurveProgramRegistry or type(operations) is not tuple
            or digest(schema)!=registry.identity['schema_sha256']
            or operations!=tuple(sorted(set(operations)))
            or not set(OPERATIONS)<=set(operations) or not set(operations)<=set((*OPERATIONS,'look'))):
        raise joint.JointEditorHeld('exact registered curve registry and explicit23/24 operation domain required')
    if type(calls) is not list or any(type(c) is not dict or c.get('op') not in (*operations,'mask') for c in calls):
        raise joint.JointEditorHeld('whole original outside explicit source-bound profile; no call/field dropping')
    prepared=registry.prepare(calls);bound=prepared.bound_calls;selected={};masks={}
    for index,call in enumerate(bound):
        op=call['op'];params=call['params']
        if op=='mask':masks[params['name']]=copy.deepcopy(params['spec']);continue
        target=-1 if 'target' not in params else ALIASES.index(params['target']);key=(op,target)
        if key in selected:raise joint.JointEditorHeld('duplicate absolute operation/target slot')
        selected[key]={'call_index':index,'fields':tuple(sorted(set(params)-{'target'})),'params':copy.deepcopy(params)}
    if set(masks)!=set(ALIASES[:len(masks)]):raise joint.JointEditorHeld('contiguous canonical original masks required')
    specs=[masks[ALIASES[i]] for i in range(len(masks))]
    return {'transport':prepared.transport,'symbols':prepared.symbols,'calls':bound,'specs':specs,
        'mask_specs':copy.deepcopy(specs),'structure':project_structure(specs,schema),'selected':selected,
        'original_sha256':prepared.original_sha256,
        'curve_original':{'S':prepared.original_S,'G':prepared.original_G,'V':prepared.original_V}}


_PROJECT_CURVE_ORIGINAL=project_curve_original

class CurveJointProfile:
    operations=OPERATIONS

    def __init__(self,schema):
        self.schema=copy.deepcopy(schema);self.numeric=numeric.MixedJointProfile(schema)
        self.curves=curves.CurveProgramRegistry(schema);self.layout=self.numeric.layout
        self.context_limits={'max_events':1024+7*len(self.curves.slots),
                             'max_raw_bytes':2**23,'max_plan_bytes':2**22}
        self.identity={'version':VERSION,'schema_sha256':digest(self.schema),'operations':list(OPERATIONS),
            'numeric_identity':copy.deepcopy(self.numeric.identity),'curve_identity':copy.deepcopy(self.curves.identity),
            'split_template_conditions':_templates(self.curves),
            'prepared_V_limits':copy.deepcopy(self.context_limits),
            'code_sha256':_code(),'phase_methods':list(PHASE_METHODS),
            'ordering':'S potential channels; G curve x/count checks then mask geometry; V query order independent of native scalar dependency order',
            'scope':'explicit mixed22 plus curves; no look/default/production activation'}
        self._identity_sha=digest(self.identity)

    def verify(self,schema):
        registry_methods=('verify','S_plan','selection','selections','G_plan','V_plan','value_law',
            'completion_bound','materialize','prepare','validate_collection','validate_value_collection',
            'prepare_value_context')
        if (not _bound(self.numeric,numeric.MixedJointProfile,NUMERIC_METHODS)
                or not _bound(self.curves,curves.CurveProgramRegistry,registry_methods)
                or self.curves.sample_value is not curves.CurveProgramRegistry.sample_value
                or digest(schema)!=self.identity['schema_sha256'] or digest(self.schema)!=self.identity['schema_sha256']
                or digest(self.identity)!=self._identity_sha or _code()!=self.identity['code_sha256']
                or self.operations!=OPERATIONS or list(self.operations)!=self.identity['operations']
                or digest(self.numeric.identity)!=digest(self.identity['numeric_identity'])
                or digest(self.curves.identity)!=digest(self.identity['curve_identity'])
                or digest(_templates(self.curves))!=digest(self.identity['split_template_conditions'])
                or self.context_limits!=self.identity['prepared_V_limits']
                or self.layout is not self.numeric.layout):
            raise joint.JointEditorHeld('curve profile source/schema/receiver/domain identity drift')
        self.numeric.verify(schema);self.curves.verify()

    def slots(self,schema,masks):
        self.verify(schema)
        if type(masks) is not int or not 0<=masks<=MAX_MASKS:
            raise joint.JointEditorHeld('literal actual mask count required')
        return tuple(sorted((*self.numeric.slots(schema,masks),
            *(('curves',slot) for slot in self.curves.slots if slot==-1 or 0<=slot<masks))))

    def value_head(self,operation,field):
        return self.numeric.value_head(operation,field)

    def value_field(self,operation,head):
        return self.numeric.value_field(operation,head)

    def fieldset_observed(self,operation,fields):
        if operation!='curves':return self.numeric.fieldset_observed(operation,fields)
        if type(fields) is not tuple or fields!=curves.FIELD_DOMAIN.decode(curves.FIELD_DOMAIN.encode(fields)):
            raise joint.JointEditorHeld('complete canonical curve top-field subset required')
        return fields

    def fieldset_selected(self,operation,value):
        if operation!='curves':return self.numeric.fieldset_selected(operation,value)
        if type(value) not in (tuple,list):raise joint.JointEditorHeld('literal curve fieldset transport required')
        return self.fieldset_observed(operation,tuple(value))

    def config(self,schema,**dimensions):
        self.verify(schema);base=self.numeric.config(schema,**dimensions)
        definition=self.layout.operations['curves'];operations=tuple(sorted(
            (*base.operations,OperationSpec('curves',definition['global'],definition['local'])),key=lambda op:op.name))
        heads={h.name:h for h in base.heads}
        if set(heads)&set(self.curves.heads):raise joint.JointEditorHeld('curve/numeric shared head collision')
        heads.update(self.curves.heads)
        return DecoderConfig(**dimensions,operations=operations,heads=tuple(heads.values())).checked()

    def resource_bounds(self,schema):
        self.verify(schema);bounds=self.numeric.resource_bounds(schema)
        targets=len(self.curves.slots)
        # Presence/fields/channel events plus one G vector for each of four
        # channels. V values do not enter a later-stage prefix.
        bounds['max_prefix_events']+=7*targets
        # Existing16,384 allowance exceeds mask G10,240+68curve x and the
        # native point-budget-limited y/parametric/numeric V collection.
        bounds['max_stage_queries']=max(bounds['max_stage_queries'],10240+4*targets)
        return bounds

    def project_teacher(self,calls,schema):
        self.verify(schema)
        if project_curve_original is not _PROJECT_CURVE_ORIGINAL:
            raise joint.JointEditorHeld('reviewed whole-program projection helper callable changed')
        return project_curve_original(calls,schema,self.curves,operations=OPERATIONS)

    def phase_S_queries(self,schema,masks):
        self.verify(schema)
        return tuple(curves.query(self.curves.S_plan(slot)[2]) for op,slot in self.slots(schema,masks) if op=='curves')

    def phase_S_selection(self,selected,projection,choose):
        result=[]
        for (op,slot),fields in sorted(selected.items()):
            if op!='curves':continue
            channels=None
            if 'curves' in fields:
                entry=self.curves.S_plan(slot)[2]
                observed=self.phase_observed(projection,'S',entry)
                channels=choose('curves_channels',slot,value=observed,operation='curves')
                if type(channels) not in (tuple,list):raise joint.JointEditorHeld('complete literal curve channel subset required')
                channels=tuple(channels)
            result.append(self.curves.selection(fields,channels,target_slot=slot))
        return result

    def phase_bound(self,selected,selections,g_values,*,masks,noncurve_points,unresolved=(),limits):
        return self.curves.completion_bound(selections,actual_G=g_values,
            noncurve_operation_calls=sum(op!='curves' for op,slot in selected),masks=masks,
            noncurve_points=noncurve_points,unresolved=unresolved,limits=limits)

    def phase_G_plan(self,selections):return self.curves.G_plan(selections)

    def phase_V_plan(self,selections,g_values):return self.curves.V_plan(selections,g_values)

    def phase_observed(self,projection,stage,entry):
        return None if projection is None else copy.deepcopy(projection['curve_original'][stage][entry['event_path']])

    def phase_validate_V(self,plan,raws,*,selections,g_values):
        context=self.curves.prepare_value_context(selections,g_values,raws,**self.context_limits)
        if not _context_owner(context,self.curves):raise joint.JointEditorHeld('exact own-registry prepared curve value context required')
        return context

    def phase_V_law(self,entry,raw,*,selections,g_values,previous_values,context):
        if not _context_owner(context,self.curves):raise joint.JointEditorHeld('exact own-registry prepared curve value context required')
        return context.law(entry,previous_values=previous_values)

    def phase_finish_V(self,context,actual_values):
        if not _context_owner(context,self.curves):raise joint.JointEditorHeld('exact own-registry prepared curve value context required')
        return context.finish(actual_values)

    def phase_sample_value(self,law,generator):return self.curves.sample_value(law,generator)

    def phase_materialize(self,selections,g_values,v_values):return self.curves.materialize(selections,g_values,v_values)

    def phase_points(self,g_values):return sum(sum(vector) for vector in g_values.values())


def curve_joint_config(schema,**dimensions):return CurveJointProfile(schema).config(schema,**dimensions)


def resource_bounds(schema):return CurveJointProfile(schema).resource_bounds(schema)


def project_teacher(calls,schema):return CurveJointProfile(schema).project_teacher(calls,schema)


def run_joint_curve_editor(decoder,memory,renderer,source_rgb,schema,**options):
    if '_numeric_profile' in options:raise joint.JointEditorHeld('curve wrapper owns its explicit source-bound profile')
    result=joint.run_joint_editor(decoder,memory,renderer,source_rgb,schema,_numeric_profile=CurveJointProfile(schema),**options)
    result['profile_version']=VERSION;result['native_numeric_operations']=list(OPERATIONS)
    result['default_or_production_activation']=False
    return result
