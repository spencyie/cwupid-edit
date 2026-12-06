"""Round13 §§2-4.2 conditional native G events on an exact fixed mask structure.

No learned S/T law, full neural grammar, admission or renderer default changes.
Geometry/optional record support comes from the actual reversible mask layout;
only present G values are scored. Inversion/kinds/fieldsets/counts/edges remain
literal committed structure. They are NOT silently assigned unit probabilities.
"""
import copy
from dataclasses import asdict
import hashlib
from pathlib import Path
import torch
from action_units_v2 import digest
from action_units_v2.contract import require_sha
from policy_decoder_v1 import HeadSpec,QueryKey
from policy_mask_layout_v1 import encode_mask_layout,restore_mask_layout
from policy_mask_layout_v1.layout import MARKER
from policy_masks_v3 import MAX_POINTS,point_count,validate as native_validate
from policy_probability_v1 import TraceSession,completion_bound,LuminanceCensoring
from policy_tools_v4.validation import validate

KINDS=('linear','radial','brush','polygon','luminance','color','combine')
# Native policy_masks_v3.validate/rasterize defaults; Core §13.3 keeps literal
# omitted fields absent. Atoms apply only when that G field is actually present.
DEFAULTS={**{'mask_'+kind+'_opacity':(1.,) for kind in KINDS},
    'mask_radial_angle':(0.,),'mask_radial_feather':(.5,),
    'mask_polygon_feather':(0.,),'mask_brush_dab_opacity':(1.,),
    'mask_brush_dab_hardness':(.5,),'mask_color_radius':(20.,),
    'mask_color_softness':(.5,)}


def _code():
    import policy_masks_v3,policy_mask_layout_v1.layout as layout,policy_decoder_v1.core as core
    return {str(m.__name__):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
        for m in (policy_masks_v3,layout,core)} | {
        n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
        for n in ('__init__.py','geometry.py')}


def prototypes():
    common={'invert':False,'opacity':1.}
    linear={'kind':'linear','zero':[0,0],'full':[1,0],**common}
    return [linear,{'kind':'radial','center':[.5,.5],'radius':[.2,.3],
        'angle':0.,'feather':.5,**common},
        {'kind':'brush','dabs':[{'point':[.2,.3],'radius':.1,'opacity':1.,'hardness':.5,'erase':False}],**common},
        {'kind':'polygon','points':[[0,0],[1,0],[0,1]],'feather':0.,**common},
        {'kind':'luminance','range':[0,.25,.75,1.],**common},
        {'kind':'color','point':[.2,.3],'radius':20.,'softness':.5,**common},
        {'kind':'color','rgb':[.1,.2,.3],'radius':20.,'softness':.5,**common},
        {'kind':'combine','components':[{'mode':'add','spec':linear}],**common}]


class GeometryRegistry:
    def __init__(self,schema):
        self.schema=copy.deepcopy(schema);self.heads={};self.ordered=set()
        for spec in prototypes():
            packet=encode_mask_layout(spec,self.schema,mask_slot=0)
            for entry in packet['queries']:
                name=entry['query']['head'];support=entry['support']
                if support['kind']=='boolean':head=HeadSpec(name,'presence',('G',))
                else:
                    head=HeadSpec(name,'normal',('G',),low=support['low'],high=support['high'],
                        defaults=DEFAULTS.get(name,()))
                    if 'constraint' in entry:self.ordered.add(name)
                head.checked()
                if name in self.heads and self.heads[name]!=head:
                    raise ValueError('one native G field has conflicting actual support')
                self.heads[name]=head
        if not set(DEFAULTS)<=set(self.heads):raise ValueError('native default has no actual G field')
        self.identity={'schema':'native-mask-conditional-G-registry/1','schema_sha256':digest(schema),
            'heads':{k:asdict(v) for k,v in sorted(self.heads.items())},
            'ordered_luminance_heads':sorted(self.ordered),'code_sha256':_code(),
            'structure_probability_implemented':False,'full_neural_grammar_qualified':False}
        self._sha=digest(self.identity)

    def verify(self):
        if (digest(self.identity)!=self._sha or digest(self.schema)!=self.identity['schema_sha256']
                or {k:asdict(v) for k,v in sorted(self.heads.items())}!=self.identity['heads']
                or sorted(self.ordered)!=self.identity['ordered_luminance_heads']
                or _code()!=self.identity['code_sha256']):
            raise RuntimeError('conditional mask G source/schema/head registry changed')

    def prepare(self,spec,*,mask_slot):
        self.verify();return GeometryEvents(self,spec,mask_slot=mask_slot)


class GeometryEvents:
    def __init__(self,registry,spec,*,mask_slot):
        self.registry=registry
        self._packet=encode_mask_layout(spec,registry.schema,mask_slot=mask_slot)
        assert digest(restore_mask_layout(self._packet,registry.schema,
            original_spec_sha256=digest(spec)))==digest(spec)
        for entry in self._packet['queries']:
            head=registry.heads[entry['query']['head']]
            support=entry['support']
            if (entry['stage']!='G' or support!={'kind':'boolean'} and
                    support!={'kind':'bounded_number','low':head.low,'high':head.high}):
                raise ValueError('actual native layout/query support differs from G registry')
            if ('constraint' in entry)!=(head.name in registry.ordered):
                raise ValueError('ordered luminance constraint missing or applied to another field')
        self._packet_sha=digest(self._packet)
        # G observations are provenance, never current-stage conditioning input.
        shape={k:self._packet[k] for k in ('schema_sha256','mask_slot','template','nodes','physical_points')}
        shape['queries']=[{k:v for k,v in row.items() if k!='value'} for row in self._packet['queries']]
        self.structure_sha256=digest(shape)
        self._structure_sha=self.structure_sha256

    @property
    def packet(self):return copy.deepcopy(self._packet)

    @property
    def widths(self):
        return tuple(self.registry.heads[e['query']['head']].output_width for e in self._packet['queries'])

    @property
    def original_values(self):return tuple(copy.deepcopy(e['value']) for e in self._packet['queries'])

    def verify(self):
        self.registry.verify()
        if digest(self._packet)!=self._packet_sha or self.structure_sha256!=self._structure_sha:
            raise RuntimeError('fixed mask structure or original G layout changed')

    def _event(self,index,raw,prior):
        entry=self._packet['queries'][index];head=self.registry.heads[entry['query']['head']]
        if not isinstance(raw,torch.Tensor) or raw.ndim!=1 or len(raw)!=head.output_width:
            raise ValueError('one complete actual raw head vector per G query required')
        if head.name in self.registry.ordered:
            predecessor=entry['constraint']['previous_query_index']
            if predecessor is None:previous=0.
            elif not 0<=predecessor<len(prior):raise ValueError('actual earlier luminance threshold required')
            else:previous=prior[predecessor]
            return LuminanceCensoring(previous,raw[0],raw[1])
        return head.distribution(raw)

    def distribution(self,index,raw,*,prior_values=()):
        self.verify()
        if type(index) is not int or not 0<=index<len(self._packet['queries']):
            raise ValueError('actual indexed G query required')
        return self._event(index,raw,prior_values)

    def materialize(self,values):
        self.verify()
        if len(values)!=len(self._packet['queries']):raise ValueError('complete G value vector required')
        def fill(value):
            if type(value) is dict:
                if set(value)=={MARKER}:return copy.deepcopy(values[value[MARKER]])
                return {k:fill(v) for k,v in value.items()}
            if type(value) is list:return [fill(v) for v in value]
            return copy.deepcopy(value)
        spec=fill(self._packet['template'])
        validate(spec,self.registry.schema['$defs']['mask0'],self.registry.schema);native_validate(spec)
        if point_count(spec)!=self._packet['physical_points'] or point_count(spec)>MAX_POINTS:
            raise ValueError('G values changed fixed physical record structure')
        return spec

    def run(self,raws,*,conditioning_sha256,distribution_identity_sha256,
            teacher_values=None,generator=None,replay=None):
        self.verify();require_sha(conditioning_sha256,'actual source/context condition')
        require_sha(distribution_identity_sha256,'caller-bound actual raw-head distribution')
        if (len(raws)!=len(self.widths) or not raws
                or sum(x is not None for x in (teacher_values,generator,replay))!=1
                or teacher_values is not None and len(teacher_values)!=len(raws)):
            raise ValueError('complete G outputs and exactly one teacher/sample/replay mode required')
        # Refuse an incomplete/nonfinite/mixed-role head bundle before any RNG.
        if (any(not isinstance(raw,torch.Tensor) or raw.ndim!=1 or len(raw)!=width
                or not raw.is_floating_point() or not bool(torch.isfinite(raw).all())
                for raw,width in zip(raws,self.widths))
                or len({(str(raw.device),raw.dtype) for raw in raws})!=1):
            raise ValueError('one finite complete G head bundle on one declared device/dtype required')
        grammar=digest({'registry':self.registry.identity,'structure_sha256':self.structure_sha256,
            'conditioning_sha256':conditioning_sha256,'scope':'conditional G only; S/T probabilities unresolved'})
        trace=TraceSession(grammar,distribution_identity_sha256,anchor=raws[0].sum()*0,
            replay=replay['trace'] if replay is not None else None)
        values=[]
        for i,(entry,raw) in enumerate(zip(self._packet['queries'],raws)):
            q=copy.deepcopy(entry['query']);q['tree_path']=tuple(q['tree_path']);query=QueryKey(**q)
            event=self._event(i,raw,values)
            values.append(trace.decision(query.event_path('G'),'G',event,
                teacher_forced=teacher_values is not None,
                observed=teacher_values[i] if teacher_values is not None else None,generator=generator))
        trace.checkpoint('G',completion_bound({'calls':128,'points':1024,'masks':16},
            operation_calls=0,masks=1,fixed_points=self._packet['physical_points']))
        receipt=trace.finish();scores=trace.scores();spec=self.materialize(values);self.verify()
        return {'trace':receipt,'scores':scores,'values':values,'spec':spec,
            'original_spec_sha256':self._packet['original_spec_sha256'],
            'structure_sha256':self.structure_sha256,'geometry_primitive_laws_implemented':True,
            'conditional_on_fixed_structure':True,'structure_probability_implemented':False,
            'full_neural_grammar_qualified':False,'full_program_legality_checked':False,
            'optimizer_steps':0,'training_updates':0}
