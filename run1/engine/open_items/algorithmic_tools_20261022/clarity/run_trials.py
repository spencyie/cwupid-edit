"""Burner-only mathematical and scope-checked photo trials, no native LR calls."""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path('/path/to/lrxm/jpath/clarity_algorithmic_20261022')
OI = Path('/path/to/lrxm/sft_audit_code_20261022/research/jarvisevo_successor/units_translation_20261016/open_items')
sys.path[:0] = [str(ROOT), str(OI), str(OI.parent)]
import clarity
import recipe_renderer as rr
import whole_recipe_check as wr
from training_scope import native_has_heal_remove


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def source_rows():
    work = Path('/path/to/jpath_20261019/DEV_final3')
    wr.configure(OI / 'whole_recipe_protocol_DEV.json')
    rows = wr.load_sel(work)['pairs']
    audit = []
    for row in rows:
        directory = work / 'cases' / row['variant']
        sidecars = {}
        for role in ('before', 'after'):
            path = directory / f'preview_{role}_settings.xmp'
            sidecars[role] = {'sha256': sha(path), 'heal_remove': native_has_heal_remove(path.read_bytes())}
        audit.append({'pid': wr.pair_id(row), 'variant': row['variant'], 'native_sidecars': sidecars, 'before_sha256': sha(directory / 'preview_before.jpg'), 'before_path': str(directory / 'preview_before.jpg')})
    write(ROOT / 'scope_audit.json', audit)
    accepted = [row for row in audit if not any(v['heal_remove'] for v in row['native_sidecars'].values())]
    return accepted


def read_photo(row):
    source = Path(row['before_path'])
    assert sha(source) == row['before_sha256']
    image = Image.fromarray(rr.to_u8(rr.read_before(source.read_bytes())))
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    return np.asarray(image, np.float32) / 255.


def tile(image, label, width=240, height=210):
    out = Image.new('RGB', (width, height), 'white')
    image = Image.fromarray(rr.to_u8(image))
    image.thumbnail((width, height - 22), Image.Resampling.LANCZOS)
    out.paste(image, ((width - image.width) // 2, 22 + (height - 22 - image.height) // 2))
    ImageDraw.Draw(out).text((4, 4), label, fill='black')
    return out


def catalog():
    rows = source_rows()
    sheet = Image.new('RGB', (8 * 180, ((len(rows) + 7) // 8) * 160), 'white')
    for i, row in enumerate(rows):
        sheet.paste(tile(read_photo(row), row['pid'], 180, 160), ((i % 8) * 180, (i // 8) * 160))
    sheet.save(ROOT / 'catalog.jpg', quality=88)
    print('CATALOG', len(rows), flush=True)


def fixtures():
    n = 512
    yy, xx = np.indices((n, n), dtype=np.float32)
    rgb = lambda v: np.broadcast_to(np.asarray(v)[..., None], (n, n, 3)).copy().astype(np.float32)
    out = {}
    for value in (0., .02, .25, .5, .98, 1.):
        out[f'flat_{value}'] = rgb(np.full((n, n), value))
    for period in (8, 16, 32, 64):
        out[f'sine_{period}'] = rgb(.5 + .03 * np.sin(2 * np.pi * xx / period))
    for lo, hi in ((.1, .9), (.4, .6), (0., 1.)):
        out[f'step_{lo}_{hi}'] = rgb(np.where(xx < 256, lo, hi))
    out['ramp'] = rgb(xx / (n - 1))
    out['sky'] = np.clip(rgb(.35 + .4 * yy / n + .035 * np.exp(-((xx - 350) ** 2 + (yy - 160) ** 2) / (2 * 50 ** 2))) * np.array([.72, .85, 1.], np.float32), 0, 1)
    rng = np.random.default_rng(20261022)
    for sigma in (2 / 255, 8 / 255):
        out[f'noise_{sigma}'] = rgb(np.clip(.5 + rng.normal(0, sigma, (n, n)), 0, 1))
    colors = np.array([[.85,.15,.1],[.1,.65,.2],[.1,.25,.9],[.6,.4,.28],[.2,.5,.6],[.5,.5,.5],[.02,.02,.02],[.95,.95,.95]],np.float32)
    out['colors'] = np.repeat(np.repeat(colors.reshape(2,4,3),256,axis=0),128,axis=1)
    return out


def luminance(image):
    return image @ np.array([.2126,.7152,.0722],np.float32)


def metrics(source, output, name):
    y, yo = luminance(source), luminance(output)
    result = {'finite': bool(np.isfinite(output).all()), 'minimum': float(output.min()), 'maximum': float(output.max()), 'mean_change_codes': float(np.abs(output-source).mean()*255), 'new_clipped_fraction': float((((output <= 0) | (output >= 1)) & ((source > 0) & (source < 1))).any(-1).mean()), 'luma_mean_change': float((yo-y).mean())}
    a = source / np.maximum(source.sum(-1,keepdims=True),1e-6)
    b = output / np.maximum(output.sum(-1,keepdims=True),1e-6)
    mask = (source.sum(-1)>.03) & (output.sum(-1)>.03)
    result['rgb_chromaticity_max_error'] = float(np.abs(a[mask]-b[mask]).max()) if mask.any() else 0.
    if name.startswith('flat_'):
        result['flat_max_change_codes'] = float(np.abs(output-source).max()*255)
    if name.startswith('sine_'):
        period = int(name.split('_')[1]);xx=np.arange(y.shape[1]);wave=np.sin(2*np.pi*xx/period)[None]
        before=2*float(((y-y.mean())*wave).mean());after=2*float(((yo-yo.mean())*wave).mean())
        result['sine_amplitude_gain'] = after/before
    if name.startswith('step_'):
        lo,hi=map(float,name.split('_')[1:]);result['step_overshoot_codes']=float(max(0,lo-float(yo.min()),float(yo.max())-hi)*255)
        region=np.ones(y.shape,bool);region[:,224:288]=False
        result['far_edge_halo_max_codes']=float(np.abs(yo-y)[region].max()*255)
    if name.startswith('noise_'):
        result['noise_std_gain']=float(yo.std()/y.std())
    if name=='ramp':result['ramp_reversed_fraction']=float((np.diff(yo,axis=1)<-1e-6).mean())
    return result


def baseline_function():
    import jpath_fast as fx
    F=fx.Fast(fast_dir=Path('/path/to/jpath_20261019/fast/models_cand_wr4_ts_looks'))
    def apply(image,strength):
        if strength==0:return image.copy()
        return np.clip(fx.render(image,rr.recipe_from_settings({'Clarity2012':float(strength)}),F,only={'clarity'})[0],0,1)
    return apply


def trials(tag,ids):
    output=ROOT/tag;output.mkdir(exist_ok=False)
    shutil.copyfile(ROOT/'clarity.py',output/'clarity_used.py')
    algorithms={'baseline':baseline_function(),**{name:(lambda image,strength,name=name:clarity.apply_variant(image,strength,name)) for name in clarity.VARIANTS}}
    sources=source_rows();photos=[row for row in sources if row['pid'] in ids]
    assert {row['pid'] for row in photos}==set(ids)
    write(output/'identity.json',{'clarity_sha256':sha(ROOT/'clarity.py'),'runner_sha256':sha(__file__),'scope_audit_sha256':sha(ROOT/'scope_audit.json'),'variants':{k:vars(v) for k,v in clarity.VARIANTS.items()},'photos':photos,'baseline_code':{n:sha(OI/n) for n in ('jpath_fast.py','jpath_fast_fit.py','recipe_renderer.py')},'baseline_models':{p.name:sha(p) for p in sorted(Path('/path/to/jpath_20261019/fast/models_cand_wr4_ts_looks').iterdir()) if p.is_file()}})
    rows=[];images=fixtures()
    for name,image in images.items():
        for algorithm,fn in algorithms.items():
            for strength in (-100,-50,0,50,100):
                t=time.perf_counter();rendered=fn(image,strength);seconds=time.perf_counter()-t
                rows.append({'fixture':name,'algorithm':algorithm,'strength':strength,'seconds':seconds,**metrics(image,rendered,name)})
                assert np.array_equal(rendered,image) if strength==0 else np.isfinite(rendered).all()
        print('FIXTURE',name,flush=True)
    write(output/'fixtures.json',rows)
    functional=[]
    for name in ('sine_32','step_0.1_0.9','sky','noise_0.00784313725490196'):
        image=images[name]
        for algorithm,fn in algorithms.items():
            a=fn(image,50);small=fn(image,50.001);near0=fn(image,.001)
            large=cv2.resize(image,(1024,1024),interpolation=cv2.INTER_CUBIC);large=np.clip(large,0,1)
            scaled=cv2.resize(fn(large,50),(512,512),interpolation=cv2.INTER_AREA)
            functional.append({'fixture':name,'algorithm':algorithm,'strength_step_0.001_max_codes':float(np.abs(small-a).max()*255),'zero_limit_0.001_max_codes':float(np.abs(near0-image).max()*255),'scale_consistency_mean_codes':float(np.abs(scaled-a).mean()*255),'scale_consistency_max_codes':float(np.abs(scaled-a).max()*255)})
    write(output/'continuity_scale.json',functional)
    photo_rows=[]
    columns=['original','baseline','llf_008','llf_008_strong','llf_010_strong','llf_008_dense']
    sheet=Image.new('RGB',(len(columns)*240,len(photos)*210),'white')
    crops=Image.new('RGB',(len(columns)*240,len(photos)*220),'white')
    for i,row in enumerate(photos):
        image=read_photo(row);h,w=image.shape[:2];source=output/'photos'/row['pid'];source.mkdir(parents=True)
        Image.fromarray(rr.to_u8(image)).save(source/'original.png')
        yy,xx=np.indices((h,w));cx,cy=w//2,h//2;side=min(180,min(h,w));x0=max(0,cx-side//2);y0=max(0,cy-side//2)
        for j,algorithm in enumerate(columns):
            rendered=image if algorithm=='original' else algorithms[algorithm](image,75)
            if algorithm!='original':Image.fromarray(rr.to_u8(rendered)).save(source/f'{algorithm}_75.png')
            sheet.paste(tile(rendered,f'{row["pid"]} {algorithm} +75'),(j*240,i*210))
            crop=rendered[y0:y0+side,x0:x0+side];crops.paste(tile(crop,f'{row["pid"]} {algorithm} center',240,220),(j*240,i*220))
            if algorithm!='original':photo_rows.append({'pid':row['pid'],'algorithm':algorithm,'strength':75,**metrics(image,rendered,'photo')})
        print('PHOTO',row['pid'],flush=True)
    sheet.save(output/'photo_sheet.jpg',quality=92);crops.save(output/'crop_sheet.jpg',quality=93)
    write(output/'photos.json',photo_rows)
    timing=[];benchmark=read_photo(photos[0])
    for algorithm,fn in algorithms.items():
        fn(benchmark,75);times=[]
        for _ in range(7):
            t=time.perf_counter();fn(benchmark,75);times.append(time.perf_counter()-t)
        timing.append({'algorithm':algorithm,'shape':list(benchmark.shape),'seconds':times,'median':float(np.median(times))})
    write(output/'timing.json',timing)
    print('COMPLETE',tag,json.dumps(timing),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    if sys.argv[1]=='catalog':catalog()
    else:trials(sys.argv[1],sys.argv[2].split(','))
