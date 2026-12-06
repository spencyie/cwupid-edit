"""Finite geometric masks and local controls emitted as public v3 policy calls.

Geometry is optimized by the same target loss as slider values. The witness
contains explicit, bounded coordinates; no hidden raster/target image is used.
"""
from dataclasses import replace
import copy
import numpy as np
from .space import Dimension,global_dimensions


def _geometry_dimensions(name,spec,path=()):
    def dim(field,low,high,default,subpath=()):
        key='/'.join(str(v) for v in (*path,field,*subpath))
        return Dimension('mask',key,low,high,default,target=name)
    kind=spec['kind'];out=[]
    out.append(dim('opacity',0,1,spec.get('opacity',1)))
    inversion=dim('invert',0,1,1 if spec.get('invert',False) else 0)
    out.append(replace(inversion,integer=True))
    if kind in {'linear','radial'}:
        for field in ['zero','full'] if kind=='linear' else ['center']:
            out += [dim(field,-2,3,v,(i,)) for i,v in enumerate(spec[field])]
    if kind=='radial':
        out += [dim('radius',.0001,4,v,(i,)) for i,v in enumerate(spec['radius'])]
        out += [dim('angle',-180,180,spec.get('angle',0)),dim('feather',0,1,spec.get('feather',.5))]
    elif kind=='polygon':
        out += [dim('points',-2,3,v,(i,j)) for i,p in enumerate(spec['points']) for j,v in enumerate(p)]
        out.append(dim('feather',0,.25,spec.get('feather',0)))
    elif kind=='brush':
        for i,dab in enumerate(spec['dabs']):
            out += [dim('dabs',-2,3,v,(i,'point',j)) for j,v in enumerate(dab['point'])]
            for field,low,high,default in [('radius',.0001,2,.05),('opacity',0,1,1),('hardness',0,1,.5)]:
                out.append(dim('dabs',low,high,dab.get(field,default),(i,field)))
    elif kind=='luminance':out += [dim('range',0,1,v,(i,)) for i,v in enumerate(spec['range'])]
    elif kind=='color':
        field='point' if 'point' in spec else 'rgb'
        out += [dim(field,0,1,v,(i,)) for i,v in enumerate(spec[field])]
        out += [dim('radius',.01,150,spec.get('radius',20)),dim('softness',0,1,spec.get('softness',.5))]
    elif kind=='combine':
        for i,component in enumerate(spec['components']):out += _geometry_dimensions(name,component['spec'],(*path,'components',i,'spec'))
    return out


def _set_path(root,path,value):
    node=root
    parts=path.split('/')
    for key in parts[:-1]:
        key=int(key) if isinstance(node,list) else key
        node=node[key]
    key=int(parts[-1]) if isinstance(node,list) else parts[-1]
    node[key]=bool(value) if key in {'invert','erase'} else value


def _get_path(root,path,default):
    node=root
    try:
        for key in path.split('/'):node=node[int(key) if isinstance(node,list) else key]
    except (KeyError,IndexError,TypeError,ValueError):return default
    return node


def _ordered_ranges(spec):
    if spec['kind']=='luminance':spec['range']=sorted(spec['range'])
    if spec['kind']=='combine':
        for component in spec['components']:_ordered_ranges(component['spec'])


class LocalPolicySpace:
    """Local all-primitive controls and finite editable mask geometry.

    The shared v3 executor owns validation/limits and the actual rendering.
    This adapter emits no native corrections, table hashes or raster payloads.
    Native-only fields must be converted before constructing source_calls.
    """
    def __init__(self,mask_specs,source_calls=(),include_generic=True,look_names=(),identity=None):
        from policy_masks_v3 import validate,MAX_MASKS,MAX_POINTS,point_count
        self.mask_specs={name:validate(spec) for name,spec in mask_specs.items()}
        self.source_calls=copy.deepcopy(list(source_calls));self.look_names=[None,*sorted(set(look_names))]
        if include_generic:
            for name,spec in [('fit_linear',{'kind':'linear','zero':[.5,.2],'full':[.5,.8]}),
                              ('fit_radial',{'kind':'radial','center':[.5,.5],'radius':[.4,.4],'feather':.8})]:
                if len(self.mask_specs)<MAX_MASKS and name not in self.mask_specs and sum(point_count(s) for s in self.mask_specs.values())+point_count(spec)<=MAX_POINTS:self.mask_specs[name]=validate(spec)
        self._dimensions=[]
        for name,spec in sorted(self.mask_specs.items()):
            self._dimensions+=_geometry_dimensions(name,spec)
            knots={}
            for call in source_calls:
                if call['op']=='curves' and call['params'].get('target')==name:
                    for curve,points in call['params'].get('curves',{}).items():knots[curve]=sorted({0,32,64,96,128,160,192,224,255,*[int(p[0]) for p in points]})
            self._dimensions += [replace(d,target=name) for d in global_dimensions(knots,identity)]
            self._dimensions.append(Dimension('bw','ConvertToGrayscale',0,1,0,target=name,integer=True))
            if len(self.look_names)>1:
                self._dimensions += [Dimension('look','category',0,len(self.look_names)-1,0,target=name,integer=True),Dimension('look','amount',0,2,1,target=name)]
        self.names=[d.name for d in self._dimensions]
        if len(self.names)!=len(set(self.names)):raise ValueError('duplicate local dimension')

    def dimensions(self):return self._dimensions

    def encode(self,calls,vector,dimensions):
        lookup={(c['op'],c['params'].get('target')):c['params'] for c in calls if c['op']!='mask'}
        masks={c['params']['name']:c['params']['spec'] for c in calls if c['op']=='mask'}
        vector=np.array(vector,float,copy=True)
        for i,d in enumerate(dimensions):
            if d.target is None:continue
            if d.op=='mask':
                vector[i]=d.normalized(_get_path(masks.get(d.target,{}),d.key,d.default));continue
            p=lookup.get((d.op,d.target),{})
            if d.curve is not None:
                points=p.get('curves',{}).get(d.curve)
                value=d.default if not points else np.interp(d.knot,[p[0] for p in sorted(points)],[p[1] for p in sorted(points)])
            elif d.op=='look' and d.key=='category':value=self.look_names.index(p.get('name')) if p.get('name') in self.look_names else 0
            elif d.op=='bw' and d.key=='ConvertToGrayscale':value=1 if p.get(d.key) in [True,'True'] else 0
            elif d.op=='blur' and d.key=='shape':value=1 if p.get('shape')=='disk' else 0
            else:value=p.get(d.key,d.default)
            vector[i]=d.normalized(value)
        return vector

    def calls(self,vector,dimensions,global_calls,identity):
        specs=copy.deepcopy(self.mask_specs);by={};curves={}
        for d,value in zip(dimensions,vector):
            if d.target is None:continue
            actual=d.actual(value)
            if d.op=='mask':_set_path(specs[d.target],d.key,actual)
            elif d.curve is not None:curves.setdefault((d.target,d.curve),[]).append([d.knot,actual])
            elif d.op=='blur' and d.key=='shape':
                if actual!=0:by.setdefault(('blur',d.target),{})['shape']='disk'
            elif abs(actual-d.default)>1e-10:by.setdefault((d.op,d.target),{})[d.key]=actual
        for (target,curve),points in curves.items():
            if any(x!=y for x,y in points):by.setdefault(('curves',target),{}).setdefault('curves',{})[curve]=points
        for op,target in list(by):
            params=by[(op,target)]
            if op=='look':
                category=int(params.pop('category',0))
                if category==0:del by[(op,target)];continue
                params['name']=self.look_names[category];params.setdefault('amount',1.)
            elif op=='bw':
                enabled=bool(params.get('ConvertToGrayscale',False))
                if not enabled:del by[(op,target)];continue
                params['ConvertToGrayscale']=True
            if op=='dehaze':params.setdefault('amount',0.);params.setdefault('color',1.)
            elif op=='blur':params.setdefault('radius',0.);params.setdefault('shape','gaussian');params.setdefault('boost',0.)
            elif op=='clarity':params.setdefault('amount',0.)
            elif op=='curves':
                keys=['ParametricShadowSplit','ParametricMidtoneSplit','ParametricHighlightSplit'];defaults=[25,50,75]
                values=sorted(params.get(k,v) for k,v in zip(keys,defaults));values[1]=max(values[1],values[0]+1);values[2]=max(values[2],values[1]+1)
                for key,value,default in zip(keys,values,defaults):
                    if value!=default:params[key]=value
        for spec in specs.values():_ordered_ranges(spec)
        definitions=[{'op':'mask','params':{'name':name,'spec':spec}} for name,spec in sorted(specs.items())]
        all_calls=copy.deepcopy(global_calls)+[{'op':op,'params':{**params,'target':target}} for (op,target),params in by.items()]
        legacy=identity['legacy_op_order'];new=identity['new_tool_order']
        # v3 public order: all global legacy controls, then legacy local layers
        # by target name, then global/local Dehaze and global/local Clarity.
        def order(call):
            op=call['op'];target=call['params'].get('target')
            if op in new:return (2,new.index(op),'' if target is None else target)
            return (0,legacy.index(op),'') if target is None else (1,target,legacy.index(op))
        return definitions+sorted(all_calls,key=order)

    def receipt(self):
        from policy_masks_v3 import VERSION,MAX_MASKS,MAX_POINTS,MAX_CALLS,MAX_PROGRAM_BYTES
        return {'version':'joint-local-policy-space/20261023-v1','mask_version':VERSION,'mask_seeds':self.mask_specs,
            'geometry_coordinates':'all finite coordinates and feather/range/opacity optimized against target loss',
            'mask_topology':'fixed seed mask kinds, point counts and combine modes; coordinates are free',
            'caps':{'masks':MAX_MASKS,'points':MAX_POINTS,'calls':MAX_CALLS,'bytes':MAX_PROGRAM_BYTES},
            'limitations':['fixed seed mask topology; no claim of exhaustive geometry search'],
            'no_hidden_raster':True}
