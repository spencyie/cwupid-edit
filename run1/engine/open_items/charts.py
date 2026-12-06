"""Colour-chart measurement of Lightroom's rendered-file (JPEG) path for the pointwise colour tools (XC batch).

A synthetic sRGB JPEG holding every colour of a 25^3 grid (6x6-px patches, quality 100, 4:4:4) is rendered through
Lightroom's JPEG path with one slider (or one grading wheel / WB shift) at a time; reading the patch centres gives
the exact per-setting colour map of that path as a 25^3 LUT. These LUTs are the prior of fit_point_ops.py: our
operator = chart LUT (single-slider deltas summed for multi-slider settings, interpolated between measured levels)
+ a small learned correction toward Lightroom's raw-path truth from the training photos. Charts are measurement
instruments only; nothing here is a training label for the editor.
Usage: charts.py build   -> jobs + XC_manifest.json;  charts.luts() -> {(family, key): LUT}
"""
import io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageCms
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))

N, BLOCK = 25, 6
COLOURS = ('Red', 'Orange', 'Yellow', 'Green', 'Aqua', 'Blue', 'Purple', 'Magenta')
WHEELS = {'Shadow': ('SplitToningShadowHue', 'SplitToningShadowSaturation'), 'Midtone': ('ColorGradeMidtoneHue', 'ColorGradeMidtoneSat'),
          'Highlight': ('SplitToningHighlightHue', 'SplitToningHighlightSaturation'), 'Global': ('ColorGradeGlobalHue', 'ColorGradeGlobalSat')}
CALIB = ['ShadowTint', 'RedHue', 'RedSaturation', 'GreenHue', 'GreenSaturation', 'BlueHue', 'BlueSaturation']
LEVELS = (-100, -50, 50, 100)


def chart():
    g = np.round(np.arange(N) * 255 / (N - 1)).astype(np.uint8)
    cols = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)        # r slowest, b fastest
    side = int(np.ceil(np.sqrt(len(cols)))); img = np.full((side * BLOCK, side * BLOCK, 3), 128, np.uint8)
    for i, c in enumerate(cols):
        y, x = divmod(i, side); img[y * BLOCK:(y + 1) * BLOCK, x * BLOCK:(x + 1) * BLOCK] = c
    b = io.BytesIO()
    Image.fromarray(img).save(b, 'JPEG', quality=100, subsampling=0, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())
    return b.getvalue(), side


def read_lut(path_or_img, side=None):
    a = np.asarray(Image.open(path_or_img).convert('RGB') if not isinstance(path_or_img, np.ndarray) else path_or_img, np.float64) / 255
    side = side or a.shape[0] // BLOCK; out = np.zeros((N ** 3, 3))
    for i in range(N ** 3):
        y, x = divmod(i, side); out[i] = a[y * BLOCK + 2:y * BLOCK + 4, x * BLOCK + 2:x * BLOCK + 4].reshape(-1, 3).mean(0)
    return out.reshape(N, N, N, 3)


def settings():
    """(family, key, xmp attrs) for every chart render; key identifies the measured setting."""
    from translate import K_D50, TINT_D50
    out = [('noop', 'noop', {})]
    for fam, k in (('vibrance', 'Vibrance'), ('saturation', 'Saturation')):
        for v in (-100, -75, -50, -25, 25, 50, 75, 100): out.append((fam, f'{k}={v}', {k: f'{v:+d}'}))
    for p in ('Hue', 'Saturation', 'Luminance'):
        for c in COLOURS:
            for v in LEVELS: out.append(('hsl', f'{p}Adjustment{c}={v}', {f'{p}Adjustment{c}': f'{v:+d}'}))
    for w, (hk, sk) in WHEELS.items():
        for h in range(0, 360, 30):
            for s in (50, 100): out.append(('grade', f'{w}:{h}:{s}', {hk: str(h), sk: str(s), 'ColorGradeBlending': '50'}))
        lk = f'ColorGrade{w}Lum'
        for v in LEVELS: out.append(('grade', f'{lk}={v}', {lk: f'{v:+d}', 'ColorGradeBlending': '50'}))
    for k in CALIB:
        for v in LEVELS: out.append(('calib', f'{k}={v}', {k: f'{v:+d}'}))
    out.append(('bw', 'base', {'ConvertToGrayscale': 'True'}))
    for c in COLOURS:
        for v in LEVELS: out.append(('bw', f'GrayMixer{c}={v}', {'ConvertToGrayscale': 'True', f'GrayMixer{c}': f'{v:+d}'}))
    for dm in (-60, -30, 30, 60):
        for dt in (-20, 0, 20): out.append(('wb', f'{dm}:{dt}', {'WhiteBalance': 'Custom', 'Temperature': f'{1e6 / (1e6 / K_D50 + dm):.0f}', 'Tint': f'{TINT_D50 + dt:+.0f}'}))
    for dt in (-20, 20): out.append(('wb', f'0:{dt}', {'WhiteBalance': 'Custom', 'Temperature': f'{K_D50:.0f}', 'Tint': f'{TINT_D50 + dt:+.0f}'}))
    out.append(('wb', '0:0', {'WhiteBalance': 'Custom', 'Temperature': f'{K_D50:.0f}', 'Tint': f'{TINT_D50:+.0f}'}))
    return out


def build():
    from common import SSD, jpeg_packet
    from xmp_edit import minimal_packet
    from tools_check import JOBS, write
    data, side = chart(); jobs = []
    for i, (fam, key, attrs) in enumerate(settings()):
        vals = {'WhiteBalance': 'As Shot', **attrs}
        p = write(f'XC_{i:03d}_{fam}.jpg', jpeg_packet(data, minimal_packet(vals))[0])
        jobs.append({'job': p.name, 'path': str(p), 'family': fam, 'key': key, 'attrs': attrs, 'side': side})
    (SSD / 'jobs' / 'XC_manifest.json').write_text(json.dumps({'n': N, 'block': BLOCK, 'jobs': jobs}, indent=1))
    print(len(jobs), 'chart jobs; chart side', side, 'patches')


def luts(root=None):
    """{(family, key): 25^3 x 3 LUT in [0,1]} from the rendered charts (ROOT mirror or the local SSD receipts)."""
    from xtools_data import ROOT
    root = Path(root) if root else ROOT
    p = root / 'charts.npz'
    if p.exists():
        z = np.load(p, allow_pickle=True); return dict(zip([tuple(k) for k in z['keys']], z['luts']))
    from common import SSD
    man = json.loads((SSD / 'jobs' / 'XC_manifest.json').read_text()); rec = json.loads((SSD / 'out' / 'XC_manifest_receipts.json').read_text())
    out = {(j['family'], j['key']): read_lut(rec[j['job']]['output'], j['side']) for j in man['jobs'] if j['job'] in rec}
    np.savez_compressed(p, keys=np.array(list(out), dtype=object), luts=np.array(list(out.values())))
    return out


if __name__ == '__main__':
    {'build': build, 'luts': lambda: print(len(luts()))}[sys.argv[1]]()
