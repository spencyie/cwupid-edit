"""Finite policy-call search space, without target-derived masks or corrections.

The ranges below are engineering search bounds (PLACEHOLDER: no successor spec
defines an inverse-fit search). They do not claim equivalence to Adobe values.
Only the active executor's supported measured ranges are searched. Every emitted
program must compile and replay through the same public action executor as RL.
"""
from dataclasses import dataclass
import copy
import numpy as np
import recipe_renderer as rr

VERSION = 'joint-policy-space/20261023-v1'
IDENTITY_QUAD = [[0.,0.],[1.,0.],[1.,1.],[0.,1.]]


def geometry_enabled(identity):
    """Capability comes from the actual executor, never a requested CLI name."""
    return 'warp' in identity.get('geometry_ops',[]) and 'warp' in identity['legacy_op_order']


def geometry_dimensions(identity):
    if not geometry_enabled(identity):return []
    return [Dimension('warp',f'quad/{i}/{j}',0,1,value)
        for i,point in enumerate(IDENTITY_QUAD) for j,value in enumerate(point)]


@dataclass(frozen=True)
class Dimension:
    op: str
    key: str
    low: float
    high: float
    default: float = 0.
    target: str | None = None
    curve: str | None = None
    knot: int | None = None
    integer: bool = False
    inert: bool = False
    frozen: bool = False

    @property
    def name(self):
        return '/'.join(str(x) for x in (self.target, self.op, self.key, self.curve, self.knot) if x is not None)

    def actual(self, normalized):
        value = self.low + float(np.clip(normalized, 0., 1.)) * (self.high-self.low)
        return int(round(value)) if self.integer else value

    def normalized(self, value):
        return float(np.clip((float(value)-self.low)/(self.high-self.low), 0., 1.))


def global_dimensions(curve_knots=None,identity=None):
    dimensions=[]
    actionable=set((identity or {}).get('actionable_detail_tools',[]))
    def add(op, keys, low=-100., high=100., defaults=None, inert=False):
        for key in keys:
            default=(defaults or {}).get(key, rr.DEFAULTS.get(key,0.))
            dimensions.append(Dimension(op,key,low,high,default,inert=inert))
    add('wb',['IncrementalTemperature','IncrementalTint'])
    add('calibration',rr.CALIB_KEYS)
    add('exposure',['Exposure2012'],-3,3)
    for op,key in [('contrast','Contrast2012'),('highlights','Highlights2012'),('shadows','Shadows2012'),('whites','Whites2012'),('blacks','Blacks2012'),('texture','Texture')]: add(op,[key])
    add('vibsat',['Vibrance','Saturation'])
    add('curves',rr.PARAM_KEYS[:4])
    # Ordered splits are projected by calls(); each remains a searched control.
    for key,low,high,default in [('ParametricShadowSplit',1,97,25),('ParametricMidtoneSplit',2,98,50),('ParametricHighlightSplit',3,99,75)]:
        add('curves',[key],low,high,{key:default})
    for name in rr.CURVE_KEYS:
        for x in (curve_knots or {}).get(name,[0,32,64,96,128,160,192,224,255]):
            dimensions.append(Dimension('curves','curves',0,255,x,curve=name,knot=int(x),integer=True))
    add('hsl',rr.HSL_KEYS)
    add('bw',rr.MIXER_KEYS)
    for key in rr.GRADE_KEYS:
        if key.endswith('Hue'): add('grade',[key],0,360)
        elif key in ['SplitToningShadowSaturation','ColorGradeMidtoneSat','SplitToningHighlightSaturation','ColorGradeGlobalSat']: add('grade',[key],0,100)
        elif key=='ColorGradeBlending': add('grade',[key],0,100)
        else: add('grade',[key])
    add('nr_luminance',['LuminanceSmoothing'],0,100,inert='nr_luminance' not in actionable)
    add('nr_colour',['ColorNoiseReduction'],0,100,inert='nr_colour' not in actionable)
    add('sharpen',['Sharpness'],0,150,inert='sharpen' not in actionable)
    add('sharpen',['SharpenRadius'],.5,3,inert='sharpen' not in actionable)
    add('sharpen',['SharpenDetail','SharpenEdgeMasking'],0,100,inert='sharpen' not in actionable)
    add('vignette',['PostCropVignetteAmount'],-100,100)
    add('vignette',['PostCropVignetteMidpoint','PostCropVignetteFeather','PostCropVignetteHighlightContrast'],0,100)
    add('vignette',['PostCropVignetteRoundness'],-100,100)
    add('grain',['GrainAmount'],0,100,inert='grain' not in actionable)
    add('grain',['GrainSize'],0,100,inert='grain' not in actionable)
    add('grain',['GrainFrequency'],0,100,inert='grain' not in actionable)
    if 'grain' in actionable:dimensions.append(Dimension('grain','GrainSeed',0,2147483647,0,integer=True,frozen=True))
    if 'blur' in actionable:
        dimensions += [Dimension('blur','radius',0,32,0),Dimension('blur','boost',0,1,0),Dimension('blur','shape',0,1,0,integer=True)]
    dimensions += [Dimension('dehaze','amount',-1,1),Dimension('dehaze','color',0,1,1),Dimension('clarity','amount',-1,1)]
    return dimensions


class PolicySpace:
    """Represent controls as executable calls, using an explicit resource catalog.

    Local dimensions/calls are supplied by the shared policy adapter. This
    module never embeds parsed native corrections or target-derived masks.
    Categorical look names must be registered by the shared executor; a source
    look alone is not treated as permission to select any unregistered table.
    """
    def __init__(self, identity, source_calls=(), look_names=(), local_adapter=None,seed_programs=None):
        self.identity=copy.deepcopy(identity)
        self.source_calls=copy.deepcopy(list(source_calls))
        self.look_names=[None,*sorted(set(look_names))]
        self.local_adapter=local_adapter
        self.seed_programs=copy.deepcopy(seed_programs or {})
        self.initial_only_seed_programs=set()
        allowed=set(identity['legacy_op_order'])|set(identity['new_tool_order'])|{'mask'}
        self.unrepresented_source_ops=sorted({c['op'] for c in source_calls if c['op'] not in allowed})
        curve_points={}
        for call in source_calls:
            if call['op']=='curves' and 'target' not in call['params']:
                for name,points in call['params'].get('curves',{}).items():
                    curve_points[name]=sorted({0,32,64,96,128,160,192,224,255,*[int(p[0]) for p in points]})
        # Geometry is an original-source prefix. Local primitives deliberately
        # use global_dimensions() without these global-only quad controls.
        self.dimensions=geometry_dimensions(identity)+global_dimensions(curve_points,identity)
        self.dimensions.append(Dimension('look','amount',0,2,1))
        if local_adapter is not None: self.dimensions+=list(local_adapter.dimensions())
        self.names=[d.name for d in self.dimensions]
        if len(self.names)!=len(set(self.names)): raise ValueError('duplicate search dimension')
        self.active=np.array([i for i,d in enumerate(self.dimensions) if not d.inert and not d.frozen],int)
        self.default=np.array([d.normalized(d.default) for d in self.dimensions],float)
        self.source=self.encode(source_calls)
        self.source_look=next((c['params']['name'] for c in source_calls if c['op']=='look' and 'target' not in c['params']),None)
        if self.source_look not in self.look_names: self.source_look=None
        if geometry_enabled(identity):
            controls=[copy.deepcopy(c) for c in source_calls if c['op'] not in {'mask','warp'} and 'target' not in c['params']]
            quads={
                'inset-2pct':[[.02,.02],[.98,.02],[.98,.98],[.02,.98]],
                'inset-10pct':[[.1,.1],[.9,.1],[.9,.9],[.1,.9]],
                'horizontal-inset':[[.05,0.],[.95,0.],[.95,1.],[.05,1.]],
                'vertical-inset':[[0.,.05],[1.,.05],[1.,.95],[0.,.95]],
                'top-inset':[[.08,0.],[.92,0.],[1.,1.],[0.,1.]],
                'bottom-inset':[[0.,0.],[1.,0.],[.92,1.],[.08,1.]],
            }
            for name,quad in quads.items():
                key='generic-public-quad/'+name
                self.seed_programs.setdefault(key,[{'op':'warp','params':{'quad':quad}}]+copy.deepcopy(controls))
                self.initial_only_seed_programs.add(key)

    def encode(self,calls):
        by={c['op']:c['params'] for c in calls if c['op']!='mask' and 'target' not in c['params']};vector=self.default.copy()
        for i,d in enumerate(self.dimensions):
            if d.target is not None: continue
            params=by.get(d.op,{})
            if d.curve is not None:
                points=params.get('curves',{}).get(d.curve)
                if points:
                    points=sorted(points);value=np.interp(d.knot,[p[0] for p in points],[p[1] for p in points])
                else:value=d.default
            elif d.op=='warp':
                _,corner,axis=d.key.split('/')
                value=params.get('quad',IDENTITY_QUAD)[int(corner)][int(axis)]
            elif d.op=='blur' and d.key=='shape':value=1 if params.get('shape')=='disk' else 0
            else:value=params.get(d.key,d.default)
            vector[i]=d.normalized(value)
        if self.local_adapter is not None: vector=self.local_adapter.encode(calls,vector,self.dimensions)
        return vector

    def calls(self,vector,look=None,bw=False):
        if len(vector)!=len(self.dimensions) or not np.isfinite(vector).all(): raise ValueError('invalid finite search vector')
        params={};curves={};quad=copy.deepcopy(IDENTITY_QUAD)
        for d,value in zip(self.dimensions,vector):
            if d.target is not None:continue
            actual=d.actual(value)
            if d.op=='warp':
                _,corner,axis=d.key.split('/');quad[int(corner)][int(axis)]=actual
            elif d.curve is not None:curves.setdefault(d.curve,[]).append([d.knot,actual])
            elif d.op=='look':
                if look is not None: params.setdefault('look',{}).update(name=look,amount=actual)
            elif d.op=='blur' and d.key=='shape':
                if actual!=0:params.setdefault('blur',{})['shape']='disk'
            elif d.inert:
                # Explicitly represented and recorded as inert, not spent on
                # during search. Their source values remain in finite witnesses.
                if actual!=d.default:params.setdefault(d.op,{})[d.key]=actual
            elif actual!=d.default or d.op in {'dehaze','clarity'}:
                params.setdefault(d.op,{})[d.key]=actual
        for name,points in curves.items():
            if any(x!=y for x,y in points):params.setdefault('curves',{}).setdefault('curves',{})[name]=points
        if geometry_enabled(self.identity) and quad!=IDENTITY_QUAD:
            # Validate the finite public quad before rendering. Derived mapping
            # matrices remain internal executor receipts, never policy tokens.
            from policy_geometry_v5.operators import mapping
            quad,_,_=mapping(quad);params['warp']={'quad':quad}
        if 'curves' in params:
            splitkeys=rr.PARAM_KEYS[4:];values=[params['curves'].get(k,rr.DEFAULTS[k]) for k in splitkeys]
            ordered=sorted(values);ordered[1]=max(ordered[1],ordered[0]+1);ordered[2]=max(ordered[2],ordered[1]+1)
            if ordered[2]>99:ordered=[min(v,97+i) for i,v in enumerate(ordered)]
            for key,value in zip(splitkeys,ordered):
                if value!=rr.DEFAULTS[key]:params['curves'][key]=value
        # Saturation/hue and split positions must be present together when an
        # active grading component would otherwise inherit an absent default.
        if bw:params.setdefault('bw',{})['ConvertToGrayscale']=True
        else:params.pop('bw',None)
        if 'dehaze' in params:params['dehaze'].setdefault('amount',0.);params['dehaze'].setdefault('color',1.)
        if 'blur' in params:params['blur'].setdefault('radius',0.);params['blur'].setdefault('shape','gaussian');params['blur'].setdefault('boost',0.)
        order=self.identity['legacy_op_order']+self.identity['new_tool_order']
        calls=[{'op':op,'params':params[op]} for op in order if params.get(op)]
        if self.local_adapter is not None:calls=self.local_adapter.calls(vector,self.dimensions,calls,self.identity)
        return calls

    def receipt(self):
        from dataclasses import asdict
        from action_units_v2 import digest
        return {'version':VERSION,'dimensions':[asdict(d) for d in self.dimensions],
                'look_names':self.look_names,'categorical':['look','ConvertToGrayscale'],
                'source_calls_sha256':digest(self.source_calls),'additional_seed_programs_sha256':{name:digest(calls) for name,calls in self.seed_programs.items()},
                'initial_only_seed_programs':sorted(self.initial_only_seed_programs),
                'unrepresented_source_ops':self.unrepresented_source_ops,
                'inert_at_canonical512':[d.name for d in self.dimensions if d.inert],
                'fixed_search_controls':[d.name for d in self.dimensions if d.frozen],
                'fixed_grain_seed':'source seed retained or zero; random seed is not optimized as a continuous magnitude',
                'geometry_search':{'enabled':geometry_enabled(self.identity),'parameters':'global original-source quad only; positive convex source coordinates in [0,1]',
                    'mask_coordinates':'explicit finite policy masks use the edited-source frame; native alignment is not inherited'},
                'scope':'finite bounded parameterization; search failure is not proof of impossibility',
                'local_adapter':None if self.local_adapter is None else self.local_adapter.receipt()}
