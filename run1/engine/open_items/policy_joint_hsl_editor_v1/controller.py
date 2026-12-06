"""Core§18.2 shared S/T/G/raster/V with native20 and exact nonempty HSL law.

The24-wide HSL selection is a normalized conditioned product family. Its
support covers every nonempty field subset; it is not an arbitrary categorical
distribution over16,777,215subsets. No exponential fieldset table is created.
"""
import copy
from dataclasses import asdict
import hashlib
from pathlib import Path

from action_units_v2 import digest
from policy_decoder_v1 import DecoderConfig, HeadSpec, OperationSpec
from policy_joint_editor_v1 import controller as joint
from policy_native_numeric_profile_v1 import controller as native
from policy_mask_structure_events_v1 import StructureRegistry, project_structure
from policy_mask_geometry_events_v1 import GeometryRegistry
from policy_masks_v3 import MAX_MASKS

VERSION = 'coherent-native-mask-twenty-numeric-hsl-editor/1'
OPERATIONS = native.OPERATIONS


def _code():
    return {**{'native/'+k:v for k,v in native._code().items()},
        **{'joint/'+k:v for k,v in joint._code().items()}, **{
        'policy_joint_hsl_editor_v1/'+name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ('__init__.py', 'controller.py')}}


class HSLJointProfile:
    """Exact approved source-bound20-domain and reversible subset presentation."""
    operations = OPERATIONS

    def __init__(self, schema):
        self.schema = copy.deepcopy(schema)
        self.layout, definitions, defaults = native._fields(schema)
        self.definitions = {op: copy.deepcopy(definitions[op]) for op in OPERATIONS}
        self.defaults = {op: copy.deepcopy(defaults[op]) for op in OPERATIONS}
        self.hsl_fields = tuple(self.definitions['hsl'])
        if len(self.hsl_fields) != 24 or self.hsl_fields != self.layout.subsets['hsl'].fields:
            raise joint.JointEditorHeld('complete actual source-ordered native24 HSL fields required')
        # Never call categorical_values for HSL's16,777,215nonempty subsets.
        self.fieldsets = {op: native._fieldsets(schema,op,self.layout) for op in OPERATIONS if op != 'hsl'}
        self.heads = {}
        for op in OPERATIONS:
            for field,spec in self.definitions[op].items():
                default=self.defaults[op][field]
                head=HeadSpec(native._head(op,field),'normal',('V',),low=spec['minimum'],high=spec['maximum'],
                              defaults=() if default is None else (default,)).checked()
                self.heads[head.name]=head
        self.identity={'version':VERSION,'schema_sha256':digest(self.schema),'operations':list(OPERATIONS),
            'source_sha256':_code(),'numeric_definitions':copy.deepcopy(self.definitions),
            'defaults':copy.deepcopy(self.defaults),'categorical_fieldsets':copy.deepcopy(self.fieldsets),
            'value_heads':{k:asdict(v) for k,v in self.heads.items()},'hsl_field_order':list(self.hsl_fields),
            'hsl_selection':{'kind':'knot_vector','size':24,'minimum':1,'maximum':24,
                'family':'independent Bernoulli conditioned on nonempty; exact normalizer',
                'arbitrary_subset_categorical_equivalent':False,'enumerated_subset_table':False},
            'schema_slots':[list(key) for key in self.layout.slots if key[0] in OPERATIONS],
            'scope':'explicit native20 coherent development profile; no default/production activation'}
        self._identity_sha256=digest(self.identity)

    def verify(self,schema):
        if (digest(schema)!=self.identity['schema_sha256'] or digest(self.schema)!=self.identity['schema_sha256']
                or digest(self.identity)!=self._identity_sha256 or _code()!=self.identity['source_sha256']
                or self.operations!=OPERATIONS or list(self.operations)!=self.identity['operations']
                or self.definitions!=self.identity['numeric_definitions'] or self.defaults!=self.identity['defaults']
                or digest(self.fieldsets)!=digest(self.identity['categorical_fieldsets'])
                or {k:asdict(v) for k,v in self.heads.items()}!=self.identity['value_heads']
                or list(self.hsl_fields)!=self.identity['hsl_field_order']
                or self.hsl_fields!=self.layout.subsets['hsl'].fields
                or [list(key) for key in self.layout.slots if key[0] in OPERATIONS]!=self.identity['schema_slots']):
            raise joint.JointEditorHeld('HSL numerical profile/schema/source/default/fieldset drift')
        self.layout.verify()

    def slots(self,schema,masks):
        self.verify(schema)
        if type(masks) is not int or not 0<=masks<=MAX_MASKS:
            raise joint.JointEditorHeld('literal actual mask count required')
        return tuple((op,target) for op in OPERATIONS
                     for target in (*((-1,) if (op,-1) in self.layout.slots else ()),
                                    *(range(masks) if (op,0) in self.layout.slots else ())))

    def value_head(self,operation,field):
        if operation not in OPERATIONS or field not in self.definitions[operation]:
            raise joint.JointEditorHeld('complete declared native numeric field required')
        return native._head(operation,field)

    def value_field(self,operation,head):
        if operation not in OPERATIONS:
            raise joint.JointEditorHeld('declared native numeric operation required')
        field=native._field(operation,head)
        if field not in self.definitions[operation] or self.value_head(operation,field)!=head:
            raise joint.JointEditorHeld('exact declared native head/field binding required')
        return field

    def fieldset_observed(self,operation,fields):
        if (operation not in OPERATIONS or type(fields) is not tuple or not fields
                or any(type(f) is not str for f in fields) or tuple(sorted(set(fields)))!=fields
                or not set(fields)<=set(self.definitions[operation])):
            raise joint.JointEditorHeld('complete nonempty canonical literal native fields required')
        return tuple(field in fields for field in self.hsl_fields) if operation=='hsl' else fields

    def fieldset_selected(self,operation,value):
        # Trace receipts use exact JSON transport; native subset values can
        # arrive as lists on replay. Only the container changes, never values.
        if type(value) not in (list,tuple):
            raise joint.JointEditorHeld('complete literal list/tuple field selection required')
        value=tuple(value)
        if operation=='hsl':
            if len(value)!=len(self.hsl_fields) or any(type(v) is not bool for v in value) or not any(value):
                raise joint.JointEditorHeld('complete nonempty actual HSL boolean vector required')
            return tuple(field for field,on in zip(self.hsl_fields,value) if on)
        # Other nineteen heads keep exactly their original categorical values.
        self.fieldset_observed(operation,value)
        return value

    def config(self,schema,*,memory_width,memory_layers,width,layers,attention_heads,feedforward_width):
        self.verify(schema);structure=StructureRegistry(schema);geometry=GeometryRegistry(schema)
        heads=[structure.heads[n] for n in sorted(structure.heads)]
        heads.extend(geometry.heads[n] for n in sorted(geometry.heads));operations=[OperationSpec('mask',True,True)]
        for op in OPERATIONS:
            operations.append(OperationSpec(op,(op,-1) in self.layout.slots,(op,0) in self.layout.slots))
            selection=(HeadSpec(op+'_fields','knot_vector',('S',),size=24,minimum=1,maximum=24) if op=='hsl' else
                       HeadSpec(op+'_fields','categorical',('S',),values=self.fieldsets[op]))
            heads.extend((HeadSpec(op+'_presence','presence',('S',)),selection))
            heads.extend(self.heads[self.value_head(op,field)] for field in self.definitions[op])
        return DecoderConfig(memory_width,memory_layers,width,layers,attention_heads,feedforward_width,
                             tuple(operations),tuple(heads)).checked()

    def resource_bounds(self,schema):
        self.verify(schema);bounds=joint.resource_bounds(schema);slots=self.slots(schema,MAX_MASKS)
        bounds['max_prefix_events']+=2*(len(slots)-len(joint._slots(schema,MAX_MASKS)))
        s_count=len(joint.potential_queries(StructureRegistry(schema),'S',[(i,()) for i in range(MAX_MASKS)]))
        v_count=sum(len(self.definitions[op]) for op,target in slots)
        bounds['max_stage_queries']=max(bounds['max_stage_queries'],s_count+2*len(slots),v_count)
        return bounds

    def project_teacher(self,calls,schema):
        self.verify(schema)
        if type(calls) is not list or any(type(c) is not dict or c.get('op') not in (*OPERATIONS,'mask') for c in calls):
            raise joint.JointEditorHeld('whole original outside twenty-family native/HSL scope; no field dropping')
        packet=native.project_native_original(calls,schema);packet['specs']=packet['mask_specs']
        packet['structure']=project_structure(packet['specs'],schema)
        return packet


def hsl_joint_config(schema,**dimensions):
    return HSLJointProfile(schema).config(schema,**dimensions)


def resource_bounds(schema):
    return HSLJointProfile(schema).resource_bounds(schema)


def project_teacher(calls,schema):
    return HSLJointProfile(schema).project_teacher(calls,schema)


def run_joint_hsl_editor(decoder,memory,renderer,source_rgb,schema,**options):
    if '_numeric_profile' in options:
        raise joint.JointEditorHeld('HSL wrapper owns its explicit numerical profile')
    result=joint.run_joint_editor(decoder,memory,renderer,source_rgb,schema,
                                  _numeric_profile=HSLJointProfile(schema),**options)
    result['profile_version']=VERSION;result['native_numeric_operations']=list(OPERATIONS)
    result['hsl_selection_family']='independent Bernoulli conditioned on nonempty; exact normalizer'
    result['arbitrary_hsl_subset_categorical']=False;result['default_or_production_activation']=False
    return result
