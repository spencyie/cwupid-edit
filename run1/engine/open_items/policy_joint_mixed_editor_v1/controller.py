"""Core§18.2 coherent S/T/G/raster/V with22 native mixed-value operations.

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
from policy_mixed_values_profile_v1 import controller as mixed
from policy_mask_structure_events_v1 import StructureRegistry, project_structure
from policy_mask_geometry_events_v1 import GeometryRegistry
from policy_masks_v3 import MAX_MASKS

VERSION = 'coherent-native-mask-twenty-two-mixed-editor/3-immutable-support-guard'
OPERATIONS = mixed.OPERATIONS
POWERSET_METADATA = 'ordered-nonempty-fieldset-powerset/1'


def _descriptor_context(operation,schema_sha256,layout_sha256):
    if type(operation)is not str or not operation or len(operation)>64:
        raise joint.JointEditorHeld('exact bounded operation context required')
    for value in (schema_sha256,layout_sha256):
        if type(value)is not str or len(value)!=64 or any(char not in '0123456789abcdef'for char in value):
            raise joint.JointEditorHeld('exact canonical descriptor context digest required')


def _powerset_fields(fields):
    # Preflight metadata/hash expansion; this never defines a new policy law.
    if (type(fields)is not tuple or not 1<=len(fields)<=14
            or any(type(field)is not str or not field or len(field)>256 for field in fields)
            or tuple(sorted(set(fields)))!=fields):
        raise joint.JointEditorHeld('complete bounded ordered powerset fields required')
    categories=(1<<len(fields))-1
    bound=(1<<(len(fields)-1))*sum(6*len(field)+2 for field in fields)
    bound+=3*categories+len(fields)*(1<<(len(fields)-1))+2
    if bound>2**26:raise joint.JointEditorHeld('powerset canonical metadata expansion bound exceeded')
    return categories,bound


def _powerset_descriptor(values,fields,*,operation,schema_sha256,layout_sha256):
    _descriptor_context(operation,schema_sha256,layout_sha256)
    categories,unused=_powerset_fields(fields)
    if type(values)is not tuple or len(values)!=categories:
        raise joint.JointEditorHeld('complete original powerset tuple table required')
    for category,value in enumerate(values):
        expected=tuple(field for index,field in enumerate(fields)if(category+1)&(1<<index))
        if (type(value)is not tuple or len(value)!=len(expected)
                or any(type(field)is not str for field in value)or value!=expected):
            raise joint.JointEditorHeld('original categorical support/order differs from powerset descriptor')
    body={'schema':POWERSET_METADATA,'operation':operation,'schema_sha256':schema_sha256,
        'layout_sha256':layout_sha256,'fields':list(fields),'categories':categories,
        'index':'category = ordered nonempty field bitset minus one; least-significant field first',
        'values_container':'tuple','category_container':'tuple','field_type':'str',
        'full_values_canonical_sha256':digest(values),
        'creator_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return {**body,'descriptor_sha256':digest(body)}


def _fieldset_identity_metadata(fieldsets,layout,schema_sha256):
    # Required-field BASE_EXTRA tables use cardinality/combinations ordering;
    # they stay literal. Only actual FieldSetDomain tables use mask+1 order.
    result={};total_bound=0
    for operation,values in fieldsets.items():
        if operation not in mixed.BASE_EXTRA and operation in layout.subsets:
            fields=layout.subsets[operation].fields
            unused,bound=_powerset_fields(fields);total_bound+=bound
            if total_bound>2**26:raise joint.JointEditorHeld('aggregate fieldset metadata expansion bound exceeded')
            result[operation]=_powerset_descriptor(values,fields,operation=operation,
                schema_sha256=schema_sha256,layout_sha256=layout.sha256)
        else:result[operation]=copy.deepcopy(values)
    return result


def _expand_powerset(fields,categories):
    return tuple(tuple(field for index,field in enumerate(fields)if(category+1)&(1<<index))for category in range(categories))


def _restore_powerset_descriptor(descriptor,*,fields,operation,schema_sha256,layout_sha256):
    """Bounded metadata inverse only; does not construct or change a policy head."""
    _descriptor_context(operation,schema_sha256,layout_sha256)
    keys={'schema','operation','schema_sha256','layout_sha256','fields','categories','index',
          'values_container','category_container','field_type','full_values_canonical_sha256',
          'creator_source_sha256','descriptor_sha256'}
    if (type(descriptor)is not dict or len(descriptor)!=len(keys)
            or any(type(key)is not str for key in descriptor)or set(descriptor)!=keys):
        raise joint.JointEditorHeld('exact closed descriptor mapping required')
    # Only exact string keys have been hashed above. All values/context types
    # are checked before equality, content hashing or support expansion.
    for key,maximum in (('schema',128),('operation',64),('index',256),
                        ('values_container',16),('category_container',16),('field_type',16)):
        value=descriptor[key]
        if type(value)is not str or not value or len(value)>maximum:
            raise joint.JointEditorHeld('exact bounded descriptor string required')
    for key in ('schema_sha256','layout_sha256','full_values_canonical_sha256','creator_source_sha256','descriptor_sha256'):
        value=descriptor[key]
        if type(value)is not str or len(value)!=64 or any(char not in '0123456789abcdef'for char in value):
            raise joint.JointEditorHeld('canonical powerset digest required')
    if (type(descriptor['categories'])is not int or not 1<=descriptor['categories']<=16383
            or type(descriptor['fields'])is not list or not 1<=len(descriptor['fields'])<=14
            or any(type(value)is not str or not value or len(value)>256 for value in descriptor['fields'])):
        raise joint.JointEditorHeld('exact bounded descriptor category/field types required')
    categories,unused=_powerset_fields(fields)
    if (descriptor['schema']!=POWERSET_METADATA or len(descriptor['fields'])!=len(fields)
            or tuple(descriptor['fields'])!=fields or descriptor['categories']!=categories
            or descriptor['operation']!=operation or descriptor['schema_sha256']!=schema_sha256
            or descriptor['layout_sha256']!=layout_sha256
            or descriptor['index']!='category = ordered nonempty field bitset minus one; least-significant field first'
            or descriptor['values_container']!='tuple' or descriptor['category_container']!='tuple'
            or descriptor['field_type']!='str'
            or descriptor['creator_source_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise joint.JointEditorHeld('powerset descriptor type/order/source/context binding differs')
    if descriptor['descriptor_sha256']!=digest({key:value for key,value in descriptor.items()if key!='descriptor_sha256'}):
        raise joint.JointEditorHeld('powerset descriptor digest differs')
    values=_expand_powerset(fields,categories)
    if digest(values)!=descriptor['full_values_canonical_sha256']:
        raise joint.JointEditorHeld('complete original powerset support digest differs')
    return values


def _code():
    return {**{'mixed/'+k:v for k,v in mixed._code().items()},
        **{'joint/'+k:v for k,v in joint._code().items()}, **{
        'policy_joint_mixed_editor_v1/'+name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ('__init__.py', 'controller.py')}}


class MixedJointProfile:
    """Exact approved22-domain, typed values and reversible HSL subset presentation."""
    operations = OPERATIONS

    def __init__(self, schema):
        self.schema = copy.deepcopy(schema)
        self.layout, definitions, defaults = mixed._fields(schema)
        self.definitions = {op: copy.deepcopy(definitions[op]) for op in OPERATIONS}
        self.defaults = {op: copy.deepcopy(defaults[op]) for op in OPERATIONS}
        self.hsl_fields = tuple(self.definitions['hsl'])
        if len(self.hsl_fields) != 24 or self.hsl_fields != self.layout.subsets['hsl'].fields:
            raise joint.JointEditorHeld('complete actual source-ordered native24 HSL fields required')
        # Never call categorical_values for HSL's16,777,215nonempty subsets.
        self.fieldsets = {op: mixed._fieldsets(schema,op,self.layout) for op in OPERATIONS if op != 'hsl'}
        self.heads = {}
        for op in OPERATIONS:
            for field,spec in self.definitions[op].items():
                default=self.defaults[op][field]
                # Existing source-owned typed laws retain four BW flag forms,
                # zero-width integer seed outputs and exact continuous atoms.
                head=mixed._value_head(op,field,spec,default).checked()
                self.heads[head.name]=head
        self.identity={'version':VERSION,'schema_sha256':digest(self.schema),'operations':list(OPERATIONS),
            'source_sha256':_code(),'numeric_definitions':copy.deepcopy(self.definitions),
            'defaults':copy.deepcopy(self.defaults),
            'categorical_fieldsets':_fieldset_identity_metadata(self.fieldsets,self.layout,digest(self.schema)),
            'categorical_fieldsets_full_canonical_sha256':digest(self.fieldsets),
            'categorical_fieldset_metadata_encoding':POWERSET_METADATA,
            'value_heads':{k:asdict(v) for k,v in self.heads.items()},'hsl_field_order':list(self.hsl_fields),
            'hsl_selection':{'kind':'knot_vector','size':24,'minimum':1,'maximum':24,
                'family':'independent Bernoulli conditioned on nonempty; exact normalizer',
                'arbitrary_subset_categorical_equivalent':False,'enumerated_subset_table':False},
            'schema_slots':[list(key) for key in self.layout.slots if key[0] in OPERATIONS],
            'scope':'explicit native22 mixed-value coherent development profile; no default/production activation'}
        self._identity_sha256=digest(self.identity)

    def verify(self,schema):
        if (digest(schema)!=self.identity['schema_sha256'] or digest(self.schema)!=self.identity['schema_sha256']
                or digest(self.identity)!=self._identity_sha256 or _code()!=self.identity['source_sha256']
                or self.operations!=OPERATIONS or list(self.operations)!=self.identity['operations']
                or self.definitions!=self.identity['numeric_definitions'] or self.defaults!=self.identity['defaults']
                or digest(self.fieldsets)!=self.identity['categorical_fieldsets_full_canonical_sha256']
                or self.identity['categorical_fieldset_metadata_encoding']!=POWERSET_METADATA
                or {k:asdict(v) for k,v in self.heads.items()}!=self.identity['value_heads']
                or list(self.hsl_fields)!=self.identity['hsl_field_order']
                or self.hsl_fields!=self.layout.subsets['hsl'].fields
                or [list(key) for key in self.layout.slots if key[0] in OPERATIONS]!=self.identity['schema_slots']):
            raise joint.JointEditorHeld('mixed numerical profile/schema/source/default/fieldset drift')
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
        return mixed._head(operation,field)

    def value_field(self,operation,head):
        if operation not in OPERATIONS:
            raise joint.JointEditorHeld('declared native numeric operation required')
        field=mixed._field(operation,head)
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
        # Other twenty-one heads keep exactly their original categorical values.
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
            raise joint.JointEditorHeld('whole original outside twenty-two-family mixed-value scope; no field dropping')
        packet=mixed.project_mixed_original(calls,schema);packet['specs']=packet['mask_specs']
        packet['structure']=project_structure(packet['specs'],schema)
        return packet


def mixed_joint_config(schema,**dimensions):
    return MixedJointProfile(schema).config(schema,**dimensions)


def resource_bounds(schema):
    return MixedJointProfile(schema).resource_bounds(schema)


def project_teacher(calls,schema):
    return MixedJointProfile(schema).project_teacher(calls,schema)


def run_joint_mixed_editor(decoder,memory,renderer,source_rgb,schema,**options):
    if '_numeric_profile' in options:
        raise joint.JointEditorHeld('mixed wrapper owns its explicit typed numerical profile')
    result=joint.run_joint_editor(decoder,memory,renderer,source_rgb,schema,
                                  _numeric_profile=MixedJointProfile(schema),**options)
    result['profile_version']=VERSION;result['native_numeric_operations']=list(OPERATIONS)
    result['hsl_selection_family']='independent Bernoulli conditioned on nonempty; exact normalizer'
    result['arbitrary_hsl_subset_categorical']=False;result['default_or_production_activation']=False
    result['additional_mixed_operations']=list(mixed.TYPED)
    result['boolean_flag_values']=mixed.BOOLEAN_VALUES
    result['GrainSeed_law']='fixed uniform integer0..2147483647, not learned'
    return result


def _bind_full_support_authority():
    """Private per-instance proof; no registry/cache references are exported.

    This changes only how one existing digest predicate is established.
    A witness miss always computes the complete original digest again.
    No mutable/replaced table is resealed on verify.
    """
    import threading
    import weakref
    owner_type = MixedJointProfile
    original_initialize = owner_type.__dict__['__init__']
    records = {}
    record_lock = threading.RLock()
    max_records = 64
    class MapAnchor:
        __slots__ = ('mapping','__weakref__')
        def __init__(self,mapping): self.mapping=mapping

    def snapshot(values):
        # Failure to prove exact immutable ownership is a legacy fallback,
        # never a new constructor refusal or an approximate support claim.
        if type(values) is not dict or not 1 <= len(values) <= 64:
            return None
        keys = tuple(values)
        if any(type(key) is not str or not key or len(key) > 64 for key in keys):
            return None
        entries = []; fields = 0
        for key in keys:
            table = dict.__getitem__(values,key)
            if type(table) is not tuple or not 1 <= len(table) <= 16383:
                return None
            for category in table:
                if type(category) is not tuple or len(category) > 64:
                    return None
                fields += len(category)
                if fields > 262144:
                    return None
                if any(type(field) is not str or not field or len(field) > 256 for field in category):
                    return None
            entries.append((key,table))
        # The owner-held map anchor and strong original table refs own the exact
        # immutable tuple/tuple/str tree. Numeric ids alone never certify support.
        return values,keys,tuple(entries)

    def __init__(self,schema):
        original_initialize(self,schema)
        if type(self) is not owner_type:
            return
        sealed = snapshot(self.fieldsets)
        if sealed is None:
            return
        expected = self.identity['categorical_fieldsets_full_canonical_sha256']
        initial = digest(self.fieldsets)
        if type(expected) is not str or initial != expected:
            raise joint.JointEditorHeld('full-support initial canonical digest differs')
        key = id(self)
        def collected(reference):
            with record_lock:
                old = records.get(key)
                if old is not None and old[0] is reference:
                    del records[key]
        reference = weakref.ref(self,collected)
        with record_lock:
            if key not in records and len(records) >= max_records:
                return
            # Registry never strongly retains the mutable mapping: a rejected
            # mapping->owner cycle must remain collectable with its owner.
            anchor=MapAnchor(sealed[0])
            def anchor_collected(anchor_reference):
                with record_lock:
                    old=records.get(key)
                    if old is not None and old[1] is anchor_reference:
                        del records[key]
            anchor_reference=weakref.ref(anchor,anchor_collected)
            self.__dict__['_full_support_anchor']=anchor
            records[key] = reference,anchor_reference,id(sealed[0]),sealed[1],sealed[2],initial,self._identity_sha256

    def full_support_matches(current,expected):
        return digest(current) == expected

    def support_matches(owner,current,expected):
        # All registry authority is retained in this definition-time closure,
        # not a replaceable owner._snapshot/cache/token field or caller input.
        if type(owner) is owner_type and type(current) is dict and type(expected) is str:
            with record_lock:
                record = records.get(id(owner))
                if record is not None and record[0]() is owner:
                    anchor=record[1]();keys=record[3];entries=record[4]
                    if (type(anchor) is MapAnchor
                            and dict.get(owner.__dict__,'_full_support_anchor') is anchor
                            and current is anchor.mapping and id(current)==record[2]
                            and len(current) == len(keys)
                            and type(owner._identity_sha256) is str
                            and owner._identity_sha256 == record[6] and expected == record[5]):
                        actual_keys = tuple(current)
                        # Exact key types precede equality or mapping lookup.
                        if (all(type(key) is str for key in actual_keys)
                                and actual_keys == keys
                                and all(dict.__getitem__(current,key) is table for key,table in entries)):
                            return True
        # Preserve all existing canonical tuple/list, map-order and equal
        # replacement acceptance. Do NOT promote this mutable/replaced state.
        return full_support_matches(current,expected)

    def verify(self,schema):
        if (digest(schema)!=self.identity['schema_sha256'] or digest(self.schema)!=self.identity['schema_sha256']
                or digest(self.identity)!=self._identity_sha256 or _code()!=self.identity['source_sha256']
                or self.operations!=OPERATIONS or list(self.operations)!=self.identity['operations']
                or self.definitions!=self.identity['numeric_definitions'] or self.defaults!=self.identity['defaults']
                or not support_matches(self,self.fieldsets,self.identity['categorical_fieldsets_full_canonical_sha256'])
                or self.identity['categorical_fieldset_metadata_encoding']!=POWERSET_METADATA
                or {k:asdict(v) for k,v in self.heads.items()}!=self.identity['value_heads']
                or list(self.hsl_fields)!=self.identity['hsl_field_order']
                or self.hsl_fields!=self.layout.subsets['hsl'].fields
                or [list(key) for key in self.layout.slots if key[0] in OPERATIONS]!=self.identity['schema_slots']):
            raise joint.JointEditorHeld('mixed numerical profile/schema/source/default/fieldset drift')
        self.layout.verify()

    return __init__,verify


MixedJointProfile.__init__,MixedJointProfile.verify = _bind_full_support_authority()
