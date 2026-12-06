"""Actual-native-source resolution/context decomposition; burner CPU only."""
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path('/path/to/lrxm/jpath/resolution_v2_20261022')
OI=Path('/path/to/lrxm/sft_audit_code_20261022/research/jarvisevo_successor/units_translation_20261016/open_items')
sys.path[:0]=[str(ROOT),str(OI),str(OI.parent)]
from algorithmic_tools_20261022.resolution_v2 import context,clarity_v2
from algorithmic_tools_20261022.clarity import clarity as v1
import recipe_renderer as rr
from training_scope import native_has_heal_remove

IDS=['0abace9c_jpeg','0301af4a_jpeg','08a735d3_jpeg','07db7c09_jpeg','049ac5ac_jpeg','00cfba13_jpeg','0355bc71_jpeg','017bcba4_jpeg']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def errors(value):return {'mean_codes':float(np.abs(value).mean()*255),'max_codes':float(np.abs(value).max()*255),'p99_codes':float(np.percentile(np.abs(value),99)*255)}
def reprojection(image,shape):return context.resize_field(image,shape)


def sources():
    old=json.loads(Path('/path/to/lrxm/jpath/clarity_algorithmic_20261022/scope_audit.json').read_text());rows=[]
    for row in old:
        if row['pid'] not in IDS:continue
        folder=Path(row['before_path']).parent
        native={}
        for role in ('before','after'):
            path=folder/f'preview_{role}_settings.xmp';native[role]={'sha256':sha(path),'heal_remove':native_has_heal_remove(path.read_bytes())}
        assert not any(v['heal_remove'] for v in native.values())
        assert sha(row['before_path'])==row['before_sha256']
        rows.append({**row,'native_checked_now':native})
    assert len(rows)==len(IDS)
    return rows


def contracts():
    checks=[];thin=[]
    for shape in [(2,4096),(4096,2),(5,2048),(2048,5),(32,2048),(31,512),(333,512),(1,512)]:
        yy,xx=np.indices(shape,dtype=np.float32);long=xx if shape[1]>=shape[0] else yy
        luma=.45+.04*np.sin(2*np.pi*long/max(shape)*16);image=np.repeat(luma[...,None],3,axis=-1)
        frame=context.CanonicalWorkframe.from_source(image,source_id=f'thin-{shape}')
        padded,pad=context.reflected_analysis(frame.canonical_rgb)
        assert max(frame.canonical_rgb.shape[:2])==512
        assert min(frame.canonical_rgb.shape[:2])==max(1,round(min(shape)*512/max(shape)))
        assert not frame.source_rgb.flags.writeable and not frame.canonical_rgb.flags.writeable
        output=clarity_v2.apply(image,75,context=frame)
        assert output.shape==image.shape and np.isfinite(output).all() and 0<=output.min()<=output.max()<=1
        assert np.array_equal(clarity_v2.apply(image,0,context=frame),image)
        assert np.array_equal(clarity_v2.apply(image,75,mask=np.zeros(shape,np.float32),context=frame),image)
        thin.append({'source_shape':list(shape),'canonical_shape':list(frame.canonical_rgb.shape[:2]),'padded_analysis_shape':list(padded.shape[:2]),'padding':list(pad),'image_was_stretched_to_32':False,'finite':True,'zero_and_mask_zero_exact':True})
    image=np.full((384,512,3),.4,np.float32);image[:,256:]=.6;frame=context.CanonicalWorkframe.from_source(image)
    canonical=frame.canonical_rgb;edited=clarity_v2.process(canonical,75)
    assert np.array_equal(clarity_v2.process(canonical,0),canonical)
    assert np.array_equal(frame.export(canonical),image)
    assert np.array_equal(frame.export(edited,mask=np.zeros(image.shape[:2],np.float32)),image)
    assert np.array_equal(frame.export(edited,mask=np.ones(image.shape[:2],np.float32)),edited)
    for v in [-1e-6,1e-6]:
        diff=errors(clarity_v2.process(canonical,v)-canonical);assert diff['max_codes']<.01
        checks.append({'check':'zero_continuity','strength':v,**diff})
    mutated=image.copy();mutated[0,0,0]+=.001
    try:frame.assert_view(mutated)
    except ValueError:checks.append({'check':'mismatched_context_source_rejected','passed':True})
    else:raise AssertionError('expected mismatch rejection')
    hue=canonical.copy();hue[...,0]=np.minimum(1,hue[...,0]+.1)
    try:frame.export(hue,(768,1024),reconstruction='luminance_gain')
    except ValueError:checks.append({'check':'colored_edit_not_silently_luminance_reconstructed','passed':True})
    else:raise AssertionError('expected non-scalar rejection')
    return {'checks':checks,'thin_shapes':thin}


def tile(image,label,width=320,height=250):
    result=Image.new('RGB',(width,height),'white');im=Image.fromarray(rr.to_u8(image));im.thumbnail((width,height-24),Image.Resampling.LANCZOS);result.paste(im,((width-im.width)//2,24+(height-24-im.height)//2));ImageDraw.Draw(result).text((3,4),label,fill='black');return result


def main():
    cv2.setNumThreads(1);out=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'trial_v2');out.mkdir(exist_ok=False)
    rows=sources();write(out/'scope.json',rows);write(out/'contracts.json',contracts())
    identity={'code':{str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'algorithmic_tools_20261022').rglob('*.py')},'runner_sha256':sha(__file__),'source_loader_sha256':sha(OI/'recipe_renderer.py'),'source_decode':'rr.read_before(gamut=clip): managed sRGB8, kept at actual original dimensions','scope':'both native before/after XML guarded before decoding; no locked outputs','strength':75,'sizes':[256,512,1024,'native'],'definition':'one native source/context; canonical action frame authoritative; independent reanalysis and export nonlinearities measured separately'}
    write(out/'identity.json',identity)
    metrics=[];timing=[];receipts=[];frozen_checks=[]
    sheet=Image.new('RGB',(5*320,4*250),'white');sheet_ids=['07db7c09_jpeg','0301af4a_jpeg','049ac5ac_jpeg','08a735d3_jpeg']
    for row in rows:
        source=rr.read_before(Path(row['before_path']).read_bytes());source_before=source.copy()
        start=time.perf_counter();frame=context.CanonicalWorkframe.from_source(source,source_id=row['pid']);prep=time.perf_counter()-start
        start=time.perf_counter();canonical=clarity_v2.process(frame.canonical_rgb,75);core_seconds=time.perf_counter()-start
        baseline_can=v1.apply(frame.canonical_rgb,75);delta=canonical-frame.canonical_rgb
        receipt=frame.receipt();receipt['pid']=row['pid'];receipts.append(receipt)
        native_outputs={}
        for size in [256,512,1024,'native']:
            shape=source.shape[:2] if size=='native' else context.fit_shape(source.shape[:2],size)
            # This independent-view source deliberately comes directly from
            # the original, exposing the old resize/reanalysis dependence.
            independent_view=context.resize(source,shape)
            old=v1.apply(independent_view,75);old_return=reprojection(old,frame.canonical_rgb.shape[:2]);old_source_return=reprojection(independent_view,frame.canonical_rgb.shape[:2])
            metrics.append({'pid':row['pid'],'size':size,'shape':list(shape),'mode':'v1_independent','total_difference':errors(old_return-baseline_can),'effect_difference':errors((old_return-old_source_return)-(baseline_can-frame.canonical_rgb)),'source_resampling_difference':errors(old_source_return-frame.canonical_rgb)})
            base=frame.view(shape)
            for mode in context.RECONSTRUCTIONS:
                start=time.perf_counter();output,export_receipt=frame.export(canonical,shape,reconstruction=mode,return_receipt=True);seconds=time.perf_counter()-start
                returned=reprojection(output,frame.canonical_rgb.shape[:2]);base_return=reprojection(base,frame.canonical_rgb.shape[:2])
                result={'pid':row['pid'],'size':size,'shape':list(shape),'mode':'shared_'+mode,'total_difference':errors(returned-canonical),'effect_difference':errors((returned-base_return)-delta),'source_resampling_difference':errors(base_return-frame.canonical_rgb),'export_seconds':seconds,'finite':bool(np.isfinite(output).all()),'zero_export_exact':bool(np.array_equal(frame.export(frame.canonical_rgb,shape,reconstruction=mode),base)),'receipt':export_receipt}
                assert result['finite'] and result['zero_export_exact']
                if mode=='residual':
                    field=context.resize_field(delta,shape);raw=base+field
                    source_term=base_return-frame.canonical_rgb
                    field_term=reprojection(field,frame.canonical_rgb.shape[:2])-delta
                    clipping_term=reprojection(np.clip(raw,0,1)-raw,frame.canonical_rgb.shape[:2])
                    predicted=source_term+field_term+clipping_term
                    result['decomposition']={'source_resampling':errors(source_term),'field_resampling':errors(field_term),'output_clipping':errors(clipping_term),'sum_identity_error':errors((returned-canonical)-predicted)}
                    assert result['decomposition']['sum_identity_error']['max_codes']<.01
                    if max(shape)<=512:
                        expected=context.resize(canonical,shape)
                        result['preview_difference_from_resized_canonical_edit']=errors(output-expected)
                metrics.append(result)
                if size=='native':native_outputs[mode]=output
            print('VIEW',row['pid'],size,flush=True)
        canonical_shape=frame.canonical_rgb.shape[:2]
        for strength in (0,1e-6,-1e-6,25,75,100):
            edited=clarity_v2.process(frame.canonical_rgb,strength)
            mask=np.zeros(canonical_shape,np.float32);mask[:,canonical_shape[1]//2:]=1
            masked=clarity_v2.process(frame.canonical_rgb,strength,mask=mask)
            assert np.array_equal(masked[mask==0],frame.canonical_rgb[mask==0])
            assert np.array_equal(masked[mask==1],edited[mask==1])
            assert np.isfinite(edited).all()
            if abs(strength)<=1e-6:assert errors(edited-frame.canonical_rgb)['max_codes']<.01
        assert np.array_equal(source,source_before)
        frozen_checks.append({'pid':row['pid'],'canonical_zero_and_mask_identity':True,'source_unchanged':True,'zero_continuity':True})
        times=[]
        for _ in range(5):
            start=time.perf_counter();clarity_v2.process(frame.canonical_rgb,75);times.append(time.perf_counter()-start)
        timing.append({'pid':row['pid'],'native_shape':list(source.shape[:2]),'canonical_shape':list(canonical_shape),'context_prepare_seconds':prep,'first_core_seconds':core_seconds,'warm_core_median_seconds':float(np.median(times))})
        if row['pid'] in sheet_ids:
            i=sheet_ids.index(row['pid']);reference=frame.canonical_rgb
            displays=[reference,canonical,reprojection(native_outputs['residual'],canonical_shape),reprojection(native_outputs['luminance_gain'],canonical_shape),reprojection(v1.apply(source,75),canonical_shape)]
            labels=['canonical before','canonical edit','native residual->512','native gain->512','v1 native->512']
            for j,(image,label) in enumerate(zip(displays,labels)):sheet.paste(tile(image,row['pid']+' '+label),(j*320,i*250))
        print('PHOTO_COMPLETE',row['pid'],flush=True)
    write(out/'metrics.json',metrics);write(out/'timing.json',timing);write(out/'context_receipts.json',receipts);write(out/'checks.json',frozen_checks);sheet.save(out/'resolution_sheet.jpg',quality=94)
    summary={}
    for mode in ['v1_independent','shared_residual','shared_luminance_gain']:
        summary[mode]={}
        for size in [256,512,1024,'native']:
            sub=[r for r in metrics if r['mode']==mode and r['size']==size]
            summary[mode][str(size)]={'mean_effect_difference_codes':float(np.mean([r['effect_difference']['mean_codes'] for r in sub])),'worst_photo_mean_effect_difference_codes':max(r['effect_difference']['mean_codes'] for r in sub),'max_effect_difference_codes':max(r['effect_difference']['max_codes'] for r in sub)}
    report={'source_count':len(rows),'clarity_v1_sha256_after':sha(Path(v1.__file__)),'clarity_v2_version':clarity_v2.VERSION,'summary':summary,'maximum_canonical_preview_error_codes':max(r.get('preview_difference_from_resized_canonical_edit',{'max_codes':0})['max_codes'] for r in metrics),'all_zero_masks_finite_and_source_checks_passed':True,'timing':timing,'conclusion':'canonical512 action environment removes independent preview reanalysis; native reconstruction remains approximate, with clipping/field-resampling/source covariance diagnosed rather than hidden'}
    write(out/'summary.json',report);print('COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':main()
