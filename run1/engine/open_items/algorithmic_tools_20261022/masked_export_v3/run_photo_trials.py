"""Fixed v3 actual-original layer test, burner CPU only; no human-final score."""
import hashlib,json,sys,time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path('/path/to/lrxm/jpath/masked_export_v3_20261023')
sys.path.insert(0,str(ROOT))
from algorithmic_tools_20261022.masked_export_v3.layers import LayeredExport,MaskBinding,errors
from algorithmic_tools_20261022.resolution_v2.context import CanonicalWorkframe,pixel_sha256,fit_shape
from algorithmic_tools_20261022.colored_v2 import dehaze_v2
from algorithmic_tools_20261022.resolution_v2 import clarity_v2
sys.path[:0]=[str(ROOT/'legacy'),'/path/to/lrxm/sft_audit_code_20261022/research/jarvisevo_successor/units_translation_20261016']
import jpath_fast
from training_renderer_io import decode_srgb
from training_scope import native_has_heal_remove

IDS=['0abace9c_jpeg','0301af4a_jpeg','08a735d3_jpeg','07db7c09_jpeg','049ac5ac_jpeg','00cfba13_jpeg','0355bc71_jpeg','017bcba4_jpeg']
LAYERS=[('global_dehaze35','dehaze',35,None),('left_clarity65','clarity',65,'left'),('center_dehaze55','dehaze',55,'center'),('right_clarity_minus35','clarity',-35,'right')]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def u8(image):return np.rint(np.clip(image,0,1)*255).astype(np.uint8)


def sources():
    rows=json.loads(Path('/path/to/lrxm/jpath/clarity_algorithmic_20261022/scope_audit.json').read_text());result=[]
    for row in rows:
        if row['pid'] not in IDS:continue
        folder=Path(row['before_path']).parent;native={}
        for role in ['before','after']:
            path=folder/f'preview_{role}_settings.xmp';raw=path.read_bytes()
            if native_has_heal_remove(raw):raise ValueError('excluded native source: '+row['pid'])
            native[role]={'sha256':sha(path),'heal_remove':False}
        assert sha(row['before_path'])==row['before_sha256']
        result.append({**row,'native_checked_before_decode':native})
    assert len(result)==len(IDS)
    return result


def bindings(frame):
    h,w=frame.source_rgb.shape[:2];y,x=np.indices((h,w),dtype=np.float32);x=(x+.5)/w;y=(y+.5)/h
    left=(((x-.34)/.24)**2+((y-.5)/.36)**2<=1).astype(np.float32)*.6
    rho=np.sqrt(((x-.55)/.23)**2+((y-.42)/.27)**2);center=np.clip((1-rho)/.2,0,1)*.4
    right=np.clip(np.minimum.reduce([(x-.45)/.05,(.85-x)/.05,(y-.2)/.05,(.8-y)/.05]),0,1)*.7
    return {name:MaskBinding.from_native(frame,value,name) for name,value in [('left',left),('center',center),('right',right)]}


def tile(image,label,width=320,height=250):
    canvas=Image.new('RGB',(width,height),'white');im=Image.fromarray(u8(image));im.thumbnail((width,height-24),Image.Resampling.LANCZOS);canvas.paste(im,((width-im.width)//2,24+(height-24-im.height)//2));ImageDraw.Draw(canvas).text((3,4),label,fill='black');return canvas


def main():
    cv2.setNumThreads(1);out=ROOT/'photo_trial_v3';out.mkdir(exist_ok=False)
    protocol={'sources':IDS,'layers':LAYERS,'legacy_settings':{'IncrementalTemperature':3,'IncrementalTint':-2,'Exposure2012':.2,'Contrast2012':8},'sizes':[512,1024,'native'],'modes':['residual','projected_headroom_aligned'],'mask_program':'fixed source-normalized ellipses/feathered rectangle, overlapping fractional opacities .6/.4/.7; unselected frame corners','selection':'fixed engineering strength/geometry, no fitting or human-final scoring','checks':['finite','source/preimage identities','each layer exact native-zero protection','fractional opacity bound','canonical results independent of export grid/mode','deterministic repeated full replay on first source','inherited/layer contribution decomposition','unrestricted whole-program export leakage comparator']}
    write(out/'protocol.json',protocol);rows=sources();write(out/'scope.json',rows)
    write(out/'identity.json',{'v3_code':{p.name:sha(p) for p in (ROOT/'algorithmic_tools_20261022/masked_export_v3').glob('*.py')},'legacy_code':{p.name:sha(p) for p in (ROOT/'legacy').glob('*.py')},'cfg_sha256':sha(ROOT/'legacy_cfg.json'),'decoder_sha256':sha(ROOT/'legacy/training_renderer_io.py'),'runner_sha256':sha(__file__),'versions':{'opencv':cv2.__version__,'numpy':np.__version__},'threads':1})
    F=jpath_fast.Fast(ROOT/'legacy_cfg.json','/path/to/jpath_20261019/fast/models_s3g')
    recipe=jpath_fast.rr.recipe_from_settings(protocol['legacy_settings']);metrics=[];sheets={};crops={};all_receipts=[]
    for row in rows:
        source=decode_srgb(Path(row['before_path']));frame=CanonicalWorkframe.from_source(source,source_id=row['pid']);masks=bindings(frame)
        before=time.perf_counter();base,base_receipt=jpath_fast.render(frame.canonical_rgb,recipe,F);base_seconds=time.perf_counter()-before;base=np.clip(base,0,1)
        reference=None
        for size in [512,1024,'native']:
            shape=source.shape[:2] if size=='native' else fit_shape(source.shape[:2],size)
            for mode in protocol['modes']:
                started=time.perf_counter();state=LayeredExport(frame,base,shape,reconstruction=mode,base_receipt=base_receipt);base_native=state.native.copy();global_native=None
                for layer_id,tool,strength,mask_name in LAYERS:
                    before=state.canonical;full=dehaze_v2.process(before,strength,color=1) if tool=='dehaze' else clarity_v2.process(before,strength)
                    output,receipt=state.apply_layer(full,layer_id=layer_id,before_sha256=pixel_sha256(before),mask_binding=None if mask_name is None else masks[mask_name],tool_receipt={'tool':tool,'strength':strength,'color':1 if tool=='dehaze' else None})
                    if mask_name is None:global_native=output.copy()
                    if mask_name is not None:
                        weight=masks[mask_name].for_output(frame,shape)
                        assert receipt['mask_zero_exact'] and receipt['fractional_opacity_bound']
                    assert receipt['error_decomposition_max_codes']<.001
                seconds=time.perf_counter()-started
                if reference is None:reference=state.canonical.copy()
                assert np.array_equal(reference,state.canonical)
                union=np.maximum.reduce([m.for_output(frame,shape) for m in masks.values()]);outside=union==0
                assert np.array_equal(state.native[outside],global_native[outside])
                returned=cv2.resize(state.native,(state.canonical.shape[1],state.canonical.shape[0]),interpolation=cv2.INTER_AREA)
                # This comparator deliberately discards layer masks and is not
                # an admissible native masked export; quantify the old leak.
                unrestricted=frame.export(state.canonical,shape,reconstruction=mode)
                leakage=float(np.max(np.abs(unrestricted[outside]-global_native[outside]))*255) if outside.any() else None
                item={'pid':row['pid'],'size':size,'mode':mode,'seconds':seconds,'legacy_seconds':base_seconds,'native_to_canonical_error':errors(returned-state.canonical),'layers':[{'layer_id':r['layer_id'],'contribution':r['layer_contribution_error'],'inherited':r['inherited_native_to_canonical_error'],'projection':r['projection']} for r in state.layers],'outside_all_new_local_masks_exact':True,'unrestricted_comparator_outside_local_mask_max_codes':leakage,'finite':True,'canonical_export_independent':True,'canonical_sha256':pixel_sha256(state.canonical),'native_sha256':pixel_sha256(state.native)}
                metrics.append(item);all_receipts.append({'pid':row['pid'],'size':size,'mode':mode,'receipt':state.receipt()})
                if size=='native' and row['pid'] in ['0301af4a_jpeg','08a735d3_jpeg','07db7c09_jpeg','049ac5ac_jpeg']:
                    pictures=sheets.setdefault(row['pid'],{'source':frame.canonical_rgb,'target':state.canonical});pictures[mode]=returned
                    h,w=shape;side=min(256,h,w);ys=(h-side)//2;xs=(w-side)//2
                    pictures=crops.setdefault(row['pid'],{'global':global_native[ys:ys+side,xs:xs+side]});pictures[mode]=state.native[ys:ys+side,xs:xs+side]
                print('PHOTO',row['pid'],size,mode,round(seconds,3),item['native_to_canonical_error'],'old_leak',leakage,flush=True)
        # Repeat full canonical+native replay, including the source-bound masks.
        if row['pid']==rows[0]['pid']:
            repeat=LayeredExport(frame,base,reconstruction='projected_headroom_aligned')
            for layer_id,tool,strength,mask_name in LAYERS:
                before=repeat.canonical;full=dehaze_v2.process(before,strength,color=1) if tool=='dehaze' else clarity_v2.process(before,strength)
                repeat.apply_layer(full,layer_id=layer_id,before_sha256=pixel_sha256(before),mask_binding=None if mask_name is None else masks[mask_name])
            expected=next(r for r in metrics if r['pid']==row['pid'] and r['size']=='native' and r['mode']=='projected_headroom_aligned')
            assert pixel_sha256(repeat.native)==expected['native_sha256']
        print('SOURCE_COMPLETE',row['pid'],flush=True)
    write(out/'metrics.json',metrics);write(out/'receipts.json',all_receipts)
    canvas=Image.new('RGB',(5*320,4*250),'white');crop_canvas=Image.new('RGB',(4*280,4*280),'white')
    for i,(pid,images) in enumerate(sheets.items()):
        columns=[('source',images['source']),('canonical target',images['target']),('residual return512',images['residual']),('v3 projected return512',images['projected_headroom_aligned']),('v3 error x8',np.clip(.5+8*(images['projected_headroom_aligned']-images['target']),0,1))]
        for j,(label,image) in enumerate(columns):canvas.paste(tile(image,pid+' '+label),(j*320,i*250))
        images=crops[pid];columns=[('global predecessor',images['global']),('residual local layers',images['residual']),('v3 local layers',images['projected_headroom_aligned']),('v3-residual x8',np.clip(.5+8*(images['projected_headroom_aligned']-images['residual']),0,1))]
        for j,(label,image) in enumerate(columns):crop_canvas.paste(tile(image,pid+' '+label,280,280),(j*280,i*280))
    canvas.save(out/'masked_full_sheet.jpg',quality=94);crop_canvas.save(out/'masked_native_crop_sheet.jpg',quality=94)
    summary={}
    for size in protocol['sizes']:
        summary[str(size)]={}
        for mode in protocol['modes']:
            selected=[r for r in metrics if r['size']==size and r['mode']==mode]
            summary[str(size)][mode]={'n':len(selected),'mean_codes':float(np.mean([r['native_to_canonical_error']['mean_codes'] for r in selected])),'max_codes':max(r['native_to_canonical_error']['max_codes'] for r in selected),'median_seconds':float(np.median([r['seconds'] for r in selected])),'max_old_unrestricted_mask_leak_codes':max(r['unrestricted_comparator_outside_local_mask_max_codes'] for r in selected)}
    write(out/'summary.json',{'source_count':len(rows),'program_replays':len(metrics),'layers_per_replay':len(LAYERS),'all_finite_mask_opacity_identity_checks_passed':True,'summary':summary,'limits':'functional local-layer exports on fixed reused DEV originals; no fit, no human-final score, no training admission or general exploit-pass claim'})
    print('COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':main()
