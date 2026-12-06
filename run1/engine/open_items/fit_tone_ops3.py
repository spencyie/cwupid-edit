"""JPEG-path operators, third pass: learned per-pixel regressors on multi-scale features (leave-one-photo-out).

Rounds one and two (fit_tone_ops.py, fit_tone_ops2.py) left Highlights, Shadows, Whites + and Clarity behind
Lightroom's own JPEG path: their effect is neither a pixel curve nor a function of one local mean. Here a
gradient-boosted regressor per slider level predicts dL*, da*, db* from the pixel's Lab, Gaussian bases and
band-passes at six radii, an edge-aware (guided) base, local contrast and whole-image L* percentiles. Trees over
fixed filters are cheap to ship in a renderer. Same scoring as before: mean |E_ours - E_raw| / mean |E_raw|.
Usage: fit_tone_ops3.py [OPS]   (default Highlights2012,Shadows2012,Whites2012,Clarity2012)
"""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, str(Path(__file__).resolve().parent))
import io
from collections import defaultdict
from PIL import Image
from fit_tone_ops2 import load_effects, guided, rel, prep, DETAIL_OPS
from common import SSD, case_files

OPS = sys.argv[1].split(',') if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else ['Highlights2012', 'Shadows2012', 'Whites2012', 'Clarity2012']
EXTRA = '--extra' in sys.argv     # also train on the extra batches (T2 + T3: raw-only renders of 66 more photos)
RADII = {'tone': (2, 4, 8, 16, 32, 64), 'detail': (1, 2, 4, 8, 16, 32)}


def features(Lab, mode):
    L, a, b = Lab[..., 0], Lab[..., 1], Lab[..., 2]
    f = [L, a, b, np.hypot(a, b)]
    for r in RADII[mode]:
        g = gaussian_filter(L, r); f += [g, L - g]
    f.append(guided(L, L, 16 if mode == 'tone' else 8, 40.0))
    m = gaussian_filter(L, 8); f.append(np.sqrt(np.maximum(gaussian_filter(L * L, 8) - m * m, 0)))
    for q in (1, 50, 99): f.append(np.full_like(L, np.percentile(L, q)))
    return np.stack([x.ravel() for x in f], 1).astype(np.float32)


def fit_predict(train, test_lab, mode, per_photo=30000):
    rng = np.random.default_rng(0); X, Y = [], []
    for Lb, Er in train:
        F = features(Lb, mode); sel = rng.choice(len(F), min(per_photo, len(F)), replace=False)
        X.append(F[sel]); Y.append(Er.reshape(-1, 3)[sel])
    X, Y = np.concatenate(X), np.concatenate(Y); Ft = features(test_lab, mode); E = np.zeros((len(Ft), 3))
    for c in range(3):
        m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=0.1, random_state=0)
        m.fit(X, Y[:, c]); E[:, c] = m.predict(Ft)
    return E.reshape(test_lab.shape)


def load_extra(mode, ops):
    """(before Lab, raw effect) training pairs from the extra batches (T2: 18 pilot photos, tone_check2.py;
    T3: 48 R2 corpus photos, tone_check3.py), keyed by (op, value)."""
    T2, r2 = {'jobs': []}, {}
    for name in ('T2', 'T3'):
        mp, rp = SSD / 'jobs' / f'{name}_manifest.json', SSD / 'out' / f'{name}_manifest_receipts.json'
        if mp.exists() and rp.exists():
            T2['jobs'] += json.loads(mp.read_text())['jobs']; r2.update(json.loads(rp.read_text()))
    noop = {j['asset']: r2[j['job']]['output'] for j in T2['jobs'] if j['op'] == 'noop' and j['job'] in r2}
    # Input = Lightroom's own no-op render of the photo, not the corpus before JPEG: for phones and some Canon
    # bodies the before JPEG uses a different profile from the raw render (profile_phone_check.py), which would
    # pair an input with an effect measured on a differently coloured image.
    base, out = {}, defaultdict(list)
    for a, pth in noop.items():
        base[a] = prep(Image.open(pth), Image.open(pth).size, mode)
    for j in T2['jobs']:
        if j['op'] in ops and j['job'] in r2 and j['asset'] in base:
            out[(j['op'], j['value'])].append((base[j['asset']], prep(Image.open(r2[j['job']]['output']), Image.open(noop[j['asset']]).size, mode) - base[j['asset']]))
    return out


def main():
    out = Path(__file__).with_name(('tone_ops_fit3_extra%s.json' % os.environ.get('FIT_TAG', '')) if EXTRA else 'tone_ops_fit3.json'); summary = json.loads(out.read_text()) if out.exists() else {}
    for mode in ('tone', 'detail'):
        ops = [o for o in OPS if (o in DETAIL_OPS) == (mode == 'detail')]
        if not ops: continue
        before, eff = load_effects(mode, ops); extra = load_extra(mode, ops) if EXTRA else {}
        for (op, v), d in sorted(eff.items()):
            assets = [a for a in d if 'raw' in d[a] and 'jpg' in d[a]]
            if len(assets) < 4: continue
            ours, lrj = [], []
            for test in assets:
                train = [(before[a], d[a]['raw']) for a in assets if a != test] + extra.get((op, v), [])
                ours.append(rel(fit_predict(train, before[test], mode, per_photo=30000 if not EXTRA else int(os.environ.get("PER_PHOTO", "5000"))), d[test]['raw'])); lrj.append(rel(d[test]['jpg'], d[test]['raw']))
            summary[f'{op} {v:+d}'] = {'n': len(assets), 'train_photos': len(assets) - 1 + len(extra.get((op, v), [])), 'mode': mode, 'ours_rel_err': round(float(np.median(ours)), 3),
                                       'lightroom_jpeg_path_rel_err': round(float(np.median(lrj)), 3)}
            print(f'{op} {v:+d}', summary[f'{op} {v:+d}'], flush=True)
            out.write_text(json.dumps(summary, indent=1))
    for k, s in summary.items():
        flag = 'better' if s['ours_rel_err'] < s['lightroom_jpeg_path_rel_err'] - 0.02 else ('same' if abs(s['ours_rel_err'] - s['lightroom_jpeg_path_rel_err']) <= 0.02 else 'worse')
        print(f"{k:22s} ours {s['ours_rel_err']:.2f}  Lightroom JPEG path {s['lightroom_jpeg_path_rel_err']:.2f} -> {flag}")


if __name__ == '__main__':
    main()
