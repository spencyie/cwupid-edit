"""Core §§3.1,18.2 / adopted S/T/G/raster/V,19 numerical families.

The original fifteen families plus clarity/dehaze/local hue/local toning share
one complete neural trace. HSL/curves/look/typed grain/BW remain outside this
declared profile. No whole-program target is partially admitted.
"""
import copy
from dataclasses import asdict
import hashlib
from pathlib import Path

from action_units_v2 import digest
from policy_decoder_v1 import DecoderConfig, HeadSpec, OperationSpec
from policy_global_numeric_profile_v1.controller import OPERATIONS as BASE_OPERATIONS
from policy_native_numeric_profile_v1 import controller as native
from policy_joint_editor_v1 import controller as joint
from policy_mask_structure_events_v1 import StructureRegistry, project_structure
from policy_mask_geometry_events_v1 import GeometryRegistry
from policy_masks_v3 import MAX_MASKS

VERSION = 'coherent-native-mask-nineteen-numeric-editor/1'
OPERATIONS = tuple(sorted((*BASE_OPERATIONS, *native.EXTRA)))


def _code():
    return {**{'native/'+k:v for k,v in native._code().items()},
        **{'joint/'+k:v for k,v in joint._code().items()}, **{
        'policy_joint_native_editor_v1/'+name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ('__init__.py', 'controller.py')}}


class NativeJointProfile:
    """Source/schema-bound numerical domain; engine retains control and trace."""
    operations = OPERATIONS

    def __init__(self, schema):
        self.schema = copy.deepcopy(schema)
        self.layout, definitions, defaults = native._fields(schema)
        self.definitions = {op: copy.deepcopy(definitions[op]) for op in OPERATIONS}
        self.defaults = {op: copy.deepcopy(defaults[op]) for op in OPERATIONS}
        self.fieldsets = {op: native._fieldsets(schema, op, self.layout) for op in OPERATIONS}
        self.heads = {}
        for op in OPERATIONS:
            for field, spec in self.definitions[op].items():
                default = self.defaults[op][field]
                head = HeadSpec(native._head(op, field), 'normal', ('V',), low=spec['minimum'],
                                high=spec['maximum'], defaults=() if default is None else (default,)).checked()
                self.heads[head.name] = head
        self.identity = {'version': VERSION, 'schema_sha256': digest(self.schema),
            'operations': list(OPERATIONS), 'source_sha256': _code(),
            'numeric_definitions': copy.deepcopy(self.definitions), 'defaults': copy.deepcopy(self.defaults),
            'fieldsets': copy.deepcopy(self.fieldsets), 'value_heads': {k: asdict(v) for k,v in self.heads.items()},
            'schema_slots': [list(key) for key in self.layout.slots if key[0] in OPERATIONS],
            'required_native_controls': 'no invented default atom; dehaze optional color retains native1',
            'scope': 'source-bound nineteen-family domain for shared coherent engine; no default/production activation'}
        self._identity_sha256 = digest(self.identity)

    def verify(self, schema):
        if (digest(schema) != self.identity['schema_sha256'] or digest(self.schema) != self.identity['schema_sha256']
                or digest(self.identity) != self._identity_sha256 or _code() != self.identity['source_sha256']
                or self.operations != OPERATIONS or list(self.operations) != self.identity['operations']
                or self.definitions != self.identity['numeric_definitions'] or self.defaults != self.identity['defaults']
                or digest(self.fieldsets) != digest(self.identity['fieldsets'])
                or {k: asdict(v) for k,v in self.heads.items()} != self.identity['value_heads']
                or [list(key) for key in self.layout.slots if key[0] in OPERATIONS] != self.identity['schema_slots']):
            raise joint.JointEditorHeld('native numerical profile/schema/source/default/fieldset drift')
        self.layout.verify()

    def slots(self, schema, masks):
        self.verify(schema)
        if type(masks) is not int or not 0 <= masks <= MAX_MASKS:
            raise joint.JointEditorHeld('literal actual mask count required')
        return tuple((op, target) for op in OPERATIONS
                     for target in (*((-1,) if (op,-1) in self.layout.slots else ()),
                                    *(range(masks) if (op,0) in self.layout.slots else ())))

    def value_head(self, operation, field):
        if operation not in OPERATIONS or field not in self.definitions[operation]:
            raise joint.JointEditorHeld('complete declared native numeric field required')
        return native._head(operation, field)

    def value_field(self, operation, head):
        if operation not in OPERATIONS:
            raise joint.JointEditorHeld('declared native numeric operation required')
        field = native._field(operation, head)
        if field not in self.definitions[operation] or self.value_head(operation, field) != head:
            raise joint.JointEditorHeld('exact declared native head/field binding required')
        return field

    def config(self, schema, *, memory_width, memory_layers, width, layers, attention_heads, feedforward_width):
        self.verify(schema)
        structure = StructureRegistry(schema); geometry = GeometryRegistry(schema)
        heads = [structure.heads[n] for n in sorted(structure.heads)]
        heads.extend(geometry.heads[n] for n in sorted(geometry.heads))
        operations = [OperationSpec('mask', True, True)]
        for op in OPERATIONS:
            operations.append(OperationSpec(op, (op,-1) in self.layout.slots, (op,0) in self.layout.slots))
            heads.extend((HeadSpec(op+'_presence','presence',('S',)),
                          HeadSpec(op+'_fields','categorical',('S',),values=self.fieldsets[op])))
            heads.extend(self.heads[self.value_head(op,field)] for field in self.definitions[op])
        return DecoderConfig(memory_width,memory_layers,width,layers,attention_heads,feedforward_width,
                             tuple(operations),tuple(heads)).checked()

    def resource_bounds(self, schema):
        self.verify(schema)
        bounds = joint.resource_bounds(schema)
        extra = 2*(len(self.slots(schema,MAX_MASKS))-len(joint._slots(schema,MAX_MASKS)))
        bounds['max_prefix_events'] += extra
        # All potential new S slot heads precede RNG; existing T/G allowance is
        # still larger. No original call/point/mask/byte limit is changed.
        s_count = len(joint.potential_queries(StructureRegistry(schema),'S',[(i,()) for i in range(MAX_MASKS)]))
        bounds['max_stage_queries'] = max(bounds['max_stage_queries'],s_count+2*len(self.slots(schema,MAX_MASKS)))
        return bounds

    def project_teacher(self, calls, schema):
        self.verify(schema)
        if type(calls) is not list or any(type(c) is not dict or c.get('op') not in (*OPERATIONS,'mask') for c in calls):
            raise joint.JointEditorHeld('whole original outside nineteen-family native joint scope; no field dropping')
        # Existing reversible native projection owns integer presentations,
        # original aliases/order, exact fields and actual operation/target slots.
        packet = native.project_native_original(calls,schema)
        packet['specs'] = packet['mask_specs']
        packet['structure'] = project_structure(packet['specs'],schema)
        return packet


def native_joint_config(schema, **dimensions):
    return NativeJointProfile(schema).config(schema,**dimensions)


def resource_bounds(schema):
    return NativeJointProfile(schema).resource_bounds(schema)


def project_teacher(calls,schema):
    return NativeJointProfile(schema).project_teacher(calls,schema)


def run_joint_native_editor(decoder,memory,renderer,source_rgb,schema,**options):
    if '_numeric_profile' in options:
        raise joint.JointEditorHeld('native wrapper owns its explicit numerical profile')
    profile = NativeJointProfile(schema)
    result = joint.run_joint_editor(decoder,memory,renderer,source_rgb,schema,
                                    _numeric_profile=profile,**options)
    result['profile_version'] = VERSION
    result['native_numeric_operations'] = list(OPERATIONS)
    result['extra_native_numeric_operations'] = list(native.EXTRA)
    result['default_or_production_activation'] = False
    return result
