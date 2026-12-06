"""Optional uncertain finite native geometry hypotheses, never aligned labels.

Source bytes/native/Heal guards belong to the unchanged caller. This module
requires the same original source hash, permits unknown coordinate alignment,
and emits only public geometry on an explicit identity-warp hypothesis.
"""
import copy,hashlib,time,math
from pathlib import Path
import numpy as np
from action_units_v2 import digest,canonical
from algorithmic_tools_20261022.resolution_v2.context import CanonicalWorkframe,pixel_sha256
from policy_masks_v3 import validate,point_count,rasterize,definitions,MAX_MASKS,MAX_POINTS,MAX_CALLS,MAX_PROGRAM_BYTES
import policy_seed_v3 as prior

VERSION='uncertain-finite-native-mask-proposals/20261023-v1'
IDENTITY_QUAD=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]]
MAX_HYPOTHESES=4


def _file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return {'sha256':h.hexdigest(),'bytes':Path(path).stat().st_size}


def _active(correction):
    amount=float(correction.get('amount',1))
    if not math.isfinite(amount):raise ValueError('nonfinite correction amount')
    return bool(correction.get('active',True)) and amount!=0 and bool(correction.get('sliders') or correction.get('curves'))


def _calls(correction,name):
    calls,pending=prior.local_calls(correction,name)
    # Native Dehaze/Clarity has no valid new-unit conversion. A zero-only
    # correction would leave its geometry inactive; this declared activation
    # is a finite search hypothesis, never a native amount label.
    nonzero=any(any(isinstance(v,(int,float)) and not isinstance(v,bool) and v!=0 for k,v in call['params'].items() if k!='target') or bool(call['params'].get('curves')) for call in calls)
    activation=None
    if not nonzero:
        calls=[call for call in calls if call['op'] not in {'dehaze','clarity'}]
        calls.append({'op':'exposure','params':{'Exposure2012':.25,'target':name}})
        activation={'op':'exposure','Exposure2012':.25,'meaning':'heuristic nonzero geometry activation; not native unit conversion'}
    return calls,pending,activation


def propose(context,recipe,base_calls,*,geometry_binding,model_dir=None,mask_inputs=None,deadline=None,native_xmp=None):
    """Return <=4 literal programs; no renderer invocation or target access.

    One composite tries EVERY active correction within actual public caps.
    Three source-order individual alternatives provide bounded fallbacks.
    Native raster evidence can guide contour geometry but never enters calls.
    """
    started=time.monotonic();renderer=context.renderer;original=getattr(context,'original',None)
    literal=copy.deepcopy(base_calls);binding=copy.deepcopy(geometry_binding)
    receipt={'version':VERSION,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'geometry_binding_unchanged':binding,'native_alignment_claim':False,'protection_claim':False,'training_admission':False,
        'coordinate_semantics':'uncertain edited-frame coordinate hypotheses on explicit identity warp; original native coordinate correspondence is unproven',
        'caps':{'hypotheses':4,'masks':MAX_MASKS,'points':MAX_POINTS,'calls':MAX_CALLS,'bytes':MAX_PROGRAM_BYTES},'corrections':[],
        'known_public_renderer_invocations':0,'dynamic_ai_callback_allowed':False}
    def finish(programs,status):
        receipt.update(status=status,seconds=time.monotonic()-started,programs={name:{'program_sha256':digest(calls),'calls':len(calls),'bytes':len(canonical(calls))} for name,calls in programs.items()})
        return {'literal_base':literal,'programs':programs,'receipt':receipt}
    if original is None:return finish({},'pending_original_source_array_unavailable')
    source_sha=pixel_sha256(original);receipt['original_source_sha256']=source_sha
    if binding.get('source_sha256_float32')!=source_sha:return finish({},'refused_original_source_hash_mismatch')
    if 'warp' not in renderer.identity.get('geometry_ops',[]) or 'warp' not in renderer.identity.get('legacy_op_order',[]):return finish({},'pending_explicit_identity_warp_unavailable')
    if mask_inputs is not None and getattr(mask_inputs,'ai_fn',None) is not None:return finish({},'refused_dynamic_ai_callback')
    if native_xmp is not None:
        receipt['parsed_xmp_sha256']=hashlib.sha256(native_xmp).hexdigest()
        try:
            import jpath_masks
            recipe=jpath_masks.attach(recipe,native_xmp)
        except Exception as error:
            receipt['native_parse_issue']=type(error).__name__+': '+str(error)
            return finish({},'pending_native_metadata_parse')
    receipt['provided_raster_evidence']={} if mask_inputs is None else {name:{'float32_sha256':pixel_sha256(np.asarray(value,np.float32)),'shape':list(np.asarray(value).shape)} for name,value in mask_inputs.rasters.items()}
    frame=CanonicalWorkframe.from_source(original,source_id=getattr(context,'source_id',None));receipt['original_frame']=frame.receipt()
    globals_=[copy.deepcopy(c) for c in base_calls if c['op'] not in {'mask','warp'} and 'target' not in c['params']]
    corrections=(recipe.get('local') or {}).get('corrections',[]);tables=(recipe.get('local') or {}).get('tables',{})
    receipt['source_local_payload_sha256']=digest(recipe.get('local'));receipt['source_native_helper_sha256']=hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()
    receipt['local_model_resources']={} if model_dir is None else {name:_file(Path(model_dir)/name) for name in ['local_manifest.json','local_geometry.json','local_ops.npz'] if (Path(model_dir)/name).is_file()}
    entries=[];model=None
    for position,correction in enumerate(corrections):
        row={'position':position,'source_correction_sha256':digest(correction),'native_group':correction.get('group'),'native_index':correction.get('index'),'old_alignment_status':'pending/unmodified; not used as a qualification gate here'};receipt['corrections'].append(row)
        try:active=_active(correction)
        except Exception as error:row.update(status='pending_malformed_correction',reason=str(error));continue
        if not active:row['status']='inert_source_correction';continue
        entry={'position':position,'correction':correction,'row':row,'spec':None,'weight':None};entries.append(entry)
        if deadline is not None and time.monotonic()>=deadline:row['status']='unattempted_preparation_wall';continue
        try:
            spec=prior.analytic_components(correction['masks'],frame.canonical_rgb.shape[:2])
            if correction.get('range'):raise ValueError('legacy correction range requires source raster approximation')
            entry['spec']=spec;row.update(status='analytic_hypothesis_converted',method='finite source analytic coordinates interpreted as uncertain identity-frame hypothesis',points=point_count(spec))
        except Exception as error:
            row['analytic_issue']=type(error).__name__+': '+str(error)
            try:
                import jpath_masks as jm
                if model_dir is None:raise ValueError('existing native geometry/table model missing')
                if model is None:model=jm.LocalModel(model_dir)
                inputs=jm.MaskInput(rasters={} if mask_inputs is None else dict(mask_inputs.rasters),image=frame.canonical_rgb)
                H,W=frame.canonical_rgb.shape[:2];weight=jm.combine(correction['masks'],H,W,model,inputs,tables,frame.canonical_rgb)
                if correction.get('range'):
                    if int(correction['range'].get('Type',0))!=2:raise ValueError('unsupported legacy non-luminance range')
                    weight*=jm.r_lumrange(correction['range'],frame.canonical_rgb)
                weight=np.asarray(weight,np.float32)
                if weight.shape!=(H,W) or not np.isfinite(weight).all() or weight.min()<0 or weight.max()>1:raise ValueError('invalid existing source mask raster')
                entry['weight']=weight;row.update(status='source_contour_evidence_ready',source_raster_sha256=pixel_sha256(weight),method='bounded source isocontours; never raster payload in policy')
            except Exception as dependency:row.update(status='pending_source_dependency',reason=type(dependency).__name__+': '+str(dependency))
    receipt['active_correction_count']=len(entries)
    analytic_points=sum(point_count(e['spec']) for e in entries if e['spec'] is not None)
    contours=[e for e in entries if e['weight'] is not None];share=max(0,(MAX_POINTS-4-analytic_points)//max(1,len(contours)))
    receipt['contour_point_allocation']={'analytic_points':analytic_points,'explicit_warp_points':4,'contour_corrections':len(contours),'equal_remaining_point_share':share,'total_limit':MAX_POINTS}
    for entry in contours:
        if deadline is not None and time.monotonic()>=deadline:entry['row']['status']='unattempted_contour_wall';continue
        try:
            if share<3:raise ValueError('no finite composite contour point capacity')
            entry['spec']=prior.polygon_seed(entry['weight'],share);entry['row'].update(status='contour_hypothesis_converted',points=point_count(entry['spec']),assigned_point_budget=share)
            approx=rasterize(entry['spec'],entry['weight'].shape,frame.canonical_rgb)
            entry['row']['mask_approximation']={'mse':float(np.mean((entry['weight']-approx)**2)),'threshold_half_iou':float(np.logical_and(entry['weight']>=.5,approx>=.5).sum()/max(1,np.logical_or(entry['weight']>=.5,approx>=.5).sum()))}
        except Exception as error:entry['row'].update(status='pending_contour_capacity',reason=type(error).__name__+': '+str(error))
    def program(selected):
        masks=[];controls=[];fates=[]
        for entry,spec in selected:
            name='hyp_native_%03d'%entry['position'];masks.append({'op':'mask','params':{'name':name,'spec':validate(spec)}})
            actions,pending,activation=_calls(entry['correction'],name);controls+=actions
            fates.append({'position':entry['position'],'target':name,'unconverted_native_operators':pending,'activation':activation})
        candidate=masks+[{'op':'warp','params':{'quad':copy.deepcopy(IDENTITY_QUAD)}}]+copy.deepcopy(globals_)+controls
        definitions(candidate);normalized=renderer.normalize(candidate)
        # Geometry normalization must not replace the declared identity start.
        warp=next((c for c in normalized if c['op']=='warp'),None)
        if warp is None or warp['params']['quad']!=IDENTITY_QUAD:raise ValueError('explicit identity warp not retained by public normalizer')
        return normalized,fates
    programs={};program_receipts={};seen=set()
    complete=bool(entries) and len(entries)<=MAX_MASKS and all(e['spec'] is not None for e in entries)
    if complete:
        try:
            calls,fates=program([(e,e['spec']) for e in entries]);programs['composite']=calls;seen.add(digest(calls));program_receipts['composite']={'covers_all_active_correction_geometries':True,'operator_values':'heuristic public starts, not native labels','correction_fates':fates}
        except Exception as error:receipt['composite']={'status':'pending_public_caps_or_normalization','reason':type(error).__name__+': '+str(error)};complete=False
    if not complete:receipt.setdefault('composite',{'status':'pending_incomplete_conversion_or_capacity','converted':sum(e['spec'] is not None for e in entries),'active':len(entries),'no_full_composite_claim':True})
    for entry in entries:
        if len(program_receipts)-int('composite' in program_receipts)>=3:break
        if deadline is not None and time.monotonic()>=deadline:entry['row']['individual_status']='unattempted_preparation_wall';continue
        spec=entry['spec']
        if spec is None and entry['weight'] is not None:
            try:spec=prior.polygon_seed(entry['weight'],MAX_POINTS-4)
            except Exception as error:entry['row']['individual_status']='pending_contour: '+str(error);continue
        if spec is None:continue
        try:
            calls,fates=program([(entry,spec)]);key=digest(calls)
            if key in seen:entry['row']['individual_status']='exact_duplicate';continue
            name='individual_%03d'%entry['position'];programs[name]=calls;seen.add(key);program_receipts[name]={'source_rank':entry['position'],'covers_all_active_correction_geometries':len(entries)==1,'correction_fates':fates};entry['row']['individual_status']='finite_public_hypothesis'
        except Exception as error:entry['row']['individual_status']='pending_public_caps_or_normalization: '+str(error)
    receipt['hypothesis_provenance']=program_receipts
    if len(programs)>MAX_HYPOTHESES:raise AssertionError('more than four finite hypotheses')
    return finish(programs,'finite_untrusted_initialization_only' if programs else 'pending_no_executable_hypothesis')
