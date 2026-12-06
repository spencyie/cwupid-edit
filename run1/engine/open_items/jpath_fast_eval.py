"""DEV check and timing for the fast renderer (jpath_fast.py; exploratory, WR4 candidate, 20 Oct 2026).

DEV = the 40 JPEG-origin pairs of whole_recipe_DEV_20261019 (DEV_final3: cases, Lightroom renders, frozen renders).
Every renderer here works at the 512-px scoring size: the before is read as recipe_renderer.read_before, rounded to
8 bits and reduced with Lanczos (whole_recipe_check.at_scale), and the result is scored with whole_recipe_check.metrics
against Lightroom's render and the human final, both at_scale. The frozen renderer's official numbers are its
full-size renders (scores.json); its 512-px renders are cached here as the like-for-like reference.

Usage (Mac, open_items/):
  jpath_fast_eval.py frozen512                  frozen renderer at 512 px on every DEV pair -> DEV_FAST/frozen512/*.png
  jpath_fast_eval.py dev --models DIR [--n 40]  fast renderer on DEV -> scores + timing (DEV_FAST/<name>.json)
  jpath_fast_eval.py time --models DIR          end-to-end timing, 512 px and full size (run on an idle machine)
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import recipe_renderer as rr

JHOME = Path(os.environ.get('JPATH_HOME', os.path.join(os.environ.get('EDITOR_RENDERER_ASSETS', 'assets/renderer'), 'jpath')))
DEV = Path(os.environ.get('JPATH_DEV', JHOME / 'DEV_final3'))              # JPATH_DEV: another dev set laid out the same way (DEV2)
DEV_FAST = Path(os.environ.get('JPATH_DEV_FAST', JHOME / 'fast' / 'dev'))


def pairs():
    import whole_recipe_check as wr
    from dng_wb import CameraProfile
    from translate import translate
    sc = DEV / 'scores.json'; full = {r['variant']: r for r in json.loads(sc.read_text())['rows']} if sc.exists() else {}; out = []
    for r in json.loads((DEV / 'selection.json').read_text())['pairs']:
        d = DEV / 'cases' / r['variant']; pid = r['family'][:8] + '_jpeg'
        t = translate((d / 'preview_after_settings.xmp').read_bytes(), (d / 'preview_before_settings.xmp').read_bytes(), CameraProfile(json.loads((d / 'dng_tags.json').read_text())))
        out.append({'pid': pid, 'variant': r['variant'], 'dir': d, 'recipe': rr.recipe_from_translation(t), 'frozen_full': full.get(r['variant']),
                    'lr': next((DEV / 'lightroom').glob(f'*{pid}.jpg'))})
    return out


def before512(d):
    from PIL import Image
    b = Image.fromarray(rr.to_u8(rr.read_before((d / 'preview_before.jpg').read_bytes()))); b.thumbnail((512, 512), Image.LANCZOS)
    return np.asarray(b, np.float32) / 255


def refs(p):
    import whole_recipe_check as wr
    from xtools_data import open_rgb
    return wr.at_scale(open_rgb(str(p['lr']))), wr.at_scale(open_rgb(str(p['dir'] / 'preview_after.jpg')))


def score_img(y, lr, final):
    import whole_recipe_check as wr
    from PIL import Image
    im = Image.fromarray(rr.to_u8(y)); return wr.metrics(im, lr)['dE00_mean'], wr.metrics(im, final)['dE00_mean']


def frozen512():
    from PIL import Image
    m = rr.Models(Path(os.environ.get('JPATH_CFG', JHOME / 'cfg_final.json')))                # the frozen configuration
    od = DEV_FAST / 'frozen512'; od.mkdir(parents=True, exist_ok=True)
    for p in pairs():
        f = od / f"{p['pid']}.png"
        if f.exists(): continue
        t0 = time.perf_counter(); y, _ = rr.render(before512(p['dir']), p['recipe'], m); Image.fromarray(rr.to_u8(y)).save(f)
        print(p['pid'], f'{time.perf_counter() - t0:.1f}s', flush=True)


def dev(models, n=40, name=None):
    import jpath_fast as fx
    from PIL import Image
    F = fx.Fast(fast_dir=models); rows = []
    for p in pairs()[:n]:
        x = before512(p['dir']); lr, final = refs(p)
        t0 = time.perf_counter(); y, rc = fx.render(x, p['recipe'], F); dt = time.perf_counter() - t0
        row = {'pid': p['pid'], 'stages': rc['stages'], 'seconds': round(dt, 4)}
        row['fast_vs_lr'], row['fast_to_final'] = score_img(y, lr, final)
        fz = DEV_FAST / 'frozen512' / f"{p['pid']}.png"
        if fz.exists():
            import whole_recipe_check as wr
            im = Image.open(fz).convert('RGB'); row['frozen512_vs_lr'] = wr.metrics(im, lr)['dE00_mean']; row['frozen512_to_final'] = wr.metrics(im, final)['dE00_mean']
        if p['frozen_full']:
            row['frozen_full_vs_lr'] = p['frozen_full']['ours_vs_lightroom']['dE00_mean']; row['frozen_full_to_final'] = p['frozen_full']['ours']['dE00_mean']
            row['lr_to_final'] = p['frozen_full']['lightroom_jpeg_path']['dE00_mean']
        row['log'] = rc['log']; rows.append(row); print(json.dumps({k: v for k, v in row.items() if k != 'log'}), flush=True)
    cols = ('fast_vs_lr', 'frozen512_vs_lr', 'frozen_full_vs_lr', 'fast_to_final', 'frozen512_to_final', 'frozen_full_to_final', 'lr_to_final', 'seconds')
    summ = {c: {'median': round(float(np.median([r[c] for r in rows if c in r])), 3), 'mean': round(float(np.mean([r[c] for r in rows if c in r])), 3),
                'n': sum(c in r for r in rows)} for c in cols}
    both = [r for r in rows if 'frozen512_vs_lr' in r]
    summ['fast_closer_to_lr_than_frozen512'] = sum(r['fast_vs_lr'] < r['frozen512_vs_lr'] for r in both); summ['n_both'] = len(both)
    print(json.dumps(summ, indent=1))
    if name:
        DEV_FAST.mkdir(parents=True, exist_ok=True); (DEV_FAST / f'{name}.json').write_text(json.dumps({'models': str(models), 'summary': summ, 'rows': rows}, indent=1))
    return summ, rows


def timing(models, n=40, reps=3, name=None, cpu=False):
    """End-to-end per photo: from the decoded 512-px array to the result (the scored path), and the same from the
    before JPEG's bytes (decode + reduce included); full size from the decoded full-size array. Minimum of reps.
    cpu=True: every library limited to one thread and the process's CPU time measured instead of wall time, so
    other load on the machine cannot inflate it (single-core cost; threaded wall time on an idle machine is lower)."""
    import jpath_fast as fx
    from PIL import Image
    if cpu:
        import cv2, torch
        from threadpoolctl import threadpool_limits
        cv2.setNumThreads(1); torch.set_num_threads(1); threadpool_limits(1); time.perf_counter = time.process_time
    F = fx.Fast(fast_dir=models); P = pairs()[:n]; t512, tdec, tfull = [], [], []
    for p in P:
        x = before512(p['dir']); fx.render(x, p['recipe'], F)                      # warm-up (first use loads tables)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); fx.render(x, p['recipe'], F); ts.append(time.perf_counter() - t0)
        t512.append(min(ts))
        b = (p['dir'] / 'preview_before.jpg').read_bytes(); t0 = time.perf_counter()
        im = Image.open(__import__('io').BytesIO(b)); im.draft('RGB', (1024, 1024)); im = im.convert('RGB'); im.thumbnail((512, 512), Image.LANCZOS)
        fx.render(np.asarray(im, np.float32) / 255, p['recipe'], F); tdec.append(time.perf_counter() - t0)
    stage = {}
    for p in P:                                    # per-stage split of the 512-px path (one more render per photo)
        _, rc = fx.render(before512(p['dir']), p['recipe'], F)
        for l in rc['log']:
            if 'lut' in l: stage.setdefault('lut build', []).append(l['build_s']); stage.setdefault('lut apply', []).append(l['apply_s'])
            elif 'local' in l:                     # a compiled group of local stages (jpath_fast._local_group): per stage, plus the Lab conversion
                for k, v in l['stage_s'].items(): stage.setdefault('local conversion' if k == '_convert' else k, []).append(v)
            else: stage.setdefault(l['stage'], []).append(l['seconds'])
    for p in P[:8]:
        xf = np.clip(rr.read_before((p['dir'] / 'preview_before.jpg').read_bytes()), 0, 1).astype(np.float32); fx.render(xf, p['recipe'], F)
        ts = []
        for _ in range(2):
            t0 = time.perf_counter(); fx.render(xf, p['recipe'], F); ts.append(time.perf_counter() - t0)
        tfull.append((min(ts), xf.shape[0] * xf.shape[1] / 1e6))
    res = {'n': len(P), '512px_from_array_s': {'median': round(float(np.median(t512)), 4), 'max': round(max(t512), 4)},
           '512px_from_jpeg_bytes_s': {'median': round(float(np.median(tdec)), 4), 'max': round(max(tdec), 4)},
           'full_size_s': [{'s': round(t, 3), 'MP': round(mp, 2)} for t, mp in tfull], 'full_size_median_s': round(float(np.median([t for t, _ in tfull])), 3),
           'stage_median_ms_512': {k: round(1000 * float(np.median(v)), 1) for k, v in sorted(stage.items(), key=lambda kv: -np.median(kv[1]))},
           'stage_n_512': {k: len(v) for k, v in stage.items()}, 'load_average': __import__('os').getloadavg()}
    print(json.dumps(res, indent=1))
    if name: (DEV_FAST / f'{name}.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ''), sys.argv[2:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if cmd == 'frozen512': frozen512()
    elif cmd == 'dev': dev(opt('--models'), int(opt('--n', 40)), opt('--name'))
    elif cmd == 'time': timing(opt('--models'), int(opt('--n', 40)), name=opt('--name'), cpu='--cpu' in a)
    else: sys.exit(__doc__)
