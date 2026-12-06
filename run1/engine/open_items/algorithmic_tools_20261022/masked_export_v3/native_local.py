"""Extract native local new-tool evidence without inventing converted units.

The source recipe/XMP are never changed. Other local sliders, curves, masks,
tables and correction order survive in a cloned legacy scaffold. Actual new
amounts remain pending an executed inverse fit and root admission/replay.
"""
import copy,hashlib
import numpy as np
from .layers import MaskBinding,digest

VERSION='native-local-migration/20261023-v3'
FIELDS={'LocalDehaze':'dehaze','LocalClarity2012':'clarity'}
GROUPS={'MaskGroupBasedCorrections','GradientBasedCorrections','CircularGradientBasedCorrections','PaintBasedCorrections'}


def split_native_local(recipe,*,native_xmps):
    """Return clean legacy recipe and pending, source-bound local controls.

    native_xmps must supply real original before/after bytes and every other
    retained native role. The caller owns the complete retained-role inventory;
    this helper parses every supplied byte packet before processing corrections.
    """
    from training_scope import native_has_heal_remove
    if not isinstance(native_xmps,dict) or not {'before','after'}<=native_xmps.keys():raise ValueError('actual native before/after XMP bytes required')
    native_receipts={}
    for role,value in native_xmps.items():
        if not isinstance(role,str) or not isinstance(value,(bytes,bytearray)):raise ValueError('native roles require names and byte packets')
        raw=bytes(value)
        if native_has_heal_remove(raw):raise ValueError('whole native source excluded: Heal/Remove')
        native_receipts[role]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'heal_remove':False}
    clean=copy.deepcopy(recipe);local=clean.get('local')
    if local is None:
        if GROUPS.intersection(clean.get('elements') or {}):raise ValueError('native correction elements require parsed executable local data')
        return {'version':VERSION,'legacy_recipe':clean,'targets':[],'inert_native_tools':[],'native_xmps':native_receipts,'status':'no parsed local correction'}
    if not isinstance(local,dict) or not isinstance(local.get('corrections'),list):raise ValueError('parsed local correction list required')
    retained=[];targets=[];inert=[]
    for position,original in enumerate(recipe['local']['corrections']):
        correction=copy.deepcopy(original)
        if type(correction.get('active')) is not bool or not isinstance(correction.get('sliders'),dict) or not isinstance(correction.get('all'),dict):raise ValueError('unsupported parsed correction schema')
        amount=float(correction['amount'])
        if not np.isfinite(amount):raise ValueError('nonfinite native CorrectionAmount')
        if float(correction['sliders'].get('LocalClarity',0))!=0 or float(correction['all'].get('LocalClarity',0))!=0:raise ValueError('PV2010 LocalClarity has no qualified migration')
        found=[]
        for field,tool in FIELDS.items():
            value=float(correction['sliders'].get(field,0));raw=float(correction['all'].get(field,value))
            if not np.isfinite(value) or not np.isfinite(raw) or abs(value-raw)>1e-8:raise ValueError('native local slider evidence inconsistent')
            correction['sliders'].pop(field,None);correction['all'].pop(field,None)
            if value==0:continue
            item={'tool':tool,'native_field':field,'native_value':value,'native_correction_amount':amount,'effective_sign_only':int(np.sign(value*amount)),'normalized_action':None,'status':'pending executed inverse fit/replay; native magnitude is not a new-tool amount'}
            if original['active'] and amount!=0:found.append(item)
            else:inert.append({'position':position,'source_correction_sha256':digest(original),**item,'status':'inert native correction; no action emitted'})
        if found:
            identifier=f'local_{position:04d}_{digest(original)[:12]}'
            targets.append({'target':identifier,'position':position,'source_group':original['group'],'source_index':original['index'],'source_name':original.get('name'),'source_correction_sha256':digest(original),'source_correction':copy.deepcopy(original),'tools':found,'status':'pending mask binding, executed calibration and full replay'})
        if correction['sliders'] or correction.get('curves'):retained.append(correction)
    local['corrections']=retained
    # Parsed definitions now own executable local behavior. Empty new-tool-only
    # corrections must not leave opaque element counts that the planner rejects.
    clean['elements']={k:v for k,v in (clean.get('elements') or {}).items() if k not in GROUPS}
    return {'version':VERSION,'legacy_recipe':clean,'targets':targets,'inert_native_tools':inert,'native_xmps':native_receipts,'source_local_sha256':digest(recipe['local']),'legacy_local_sha256':digest(clean['local']),'preservation':'other slider/curve payloads, masks, tables and correction order preserved; new-tool evidence is separate','status':'migration candidates only; not calibrated or admitted'}


def rasterize_native_targets(migration,frame,F,*,geometry_binding,mask_inputs=None):
    """Bind explicit native mask pixels, deriving canonical masks once.

    Caller must establish that native definitions already use the oriented
    source frame. Cropped/warped/rotated masks need an explicit prior geometry
    conversion. Dynamic AI callbacks are refused; freeze rasters first.
    """
    import jpath_masks as jm
    if migration.get('version')!=VERSION:raise ValueError('unknown local migration version')
    if geometry_binding.get('source_sha256_float32')!=frame.source_sha256 or geometry_binding.get('framing_matches') is not True or geometry_binding.get('needs_homography') is not False:raise ValueError('explicit aligned original-source geometry binding required')
    if not {'before','after'}<=set(migration.get('native_xmps') or {}):raise ValueError('native source scope receipts missing')
    model=jm.LocalModel.find(F)
    if model is None:raise ValueError('qualified local mask geometry model required')
    if mask_inputs is not None and mask_inputs.ai_fn is not None:raise ValueError('freeze AI rasters before migration; dynamic callbacks are not source evidence')
    masks=jm.MaskInput(rasters={} if mask_inputs is None else dict(mask_inputs.rasters),image=frame.source_rgb)
    tables=(migration['legacy_recipe'].get('local') or {}).get('tables',{})
    bindings={};receipts=[];height,width=frame.source_rgb.shape[:2]
    for target in migration['targets']:
        correction=target['source_correction'];bad=jm.check([correction])
        if bad:raise ValueError('native target rasterization unsupported: '+'; '.join(bad))
        weight=jm.combine(correction['masks'],height,width,model,masks,tables,frame.source_rgb)
        binding=MaskBinding.from_native(frame,weight,target['target']);bindings[target['target']]=binding
        receipts.append({'target':target['target'],'source_correction_sha256':target['source_correction_sha256'],'geometry_binding':geometry_binding,'mask_binding':binding.receipt(frame),'rasterization':'native original frame, deterministic parsed components; canonical derived from this native raster','correction_amount':'retained native fitting evidence; not silently multiplied into either new units or opacity'})
    model_files={name:hashlib.sha256((model.dir/name).read_bytes()).hexdigest() for name in ['local_manifest.json','local_geometry.json','local_ops.npz']}
    return bindings,{'version':VERSION,'native_scope':copy.deepcopy(migration['native_xmps']),'local_model':{'path':str(model.dir),'sha256':model_files},'tables_sha256':digest(tables),'targets':receipts,'status':'bound masks; normalized controls remain pending executed calibration; supplied native roles do not prove complete retained-family scope'}
