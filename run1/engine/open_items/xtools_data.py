"""Loading and scoring for the X batch (tools_check.py).

Scoring follows fit_tone_ops2/3: effects are Lab changes vs the same path's no-op render; the before JPEG is resized
to the raw no-op size first; colour/tone tools are scored at 384 px wide ('tone'), detail tools on the native-resolution
768-px centre crop ('detail'). rel = mean |E_ours - E_raw| / mean |E_raw| (Lab vector norm per pixel).
ROOT can be redirected (XTOOLS_ROOT) to a mirror on another machine that keeps the same relative layout:
  ROOT/jobs/processed/<job stem>.jpg, ROOT/manifest.json (X_manifest + merged receipts), ROOT/noop/<file>, ROOT/before/<asset>.jpg
"""
import io, json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.color import rgb2lab

TONE_W, CROP = 384, 768
ROOT = Path(os.environ.get('XTOOLS_ROOT', os.path.join(os.environ.get('EDITOR_RENDERER_ASSETS', 'assets/renderer'), 'xtools')))


def rel(e, er):
    return float(np.linalg.norm(e - er, axis=-1).mean() / max(np.linalg.norm(er, axis=-1).mean(), 1e-6))


def to_lab(u8):
    return rgb2lab(np.asarray(u8, np.float64) / 255)


_SRGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_P3_2XYZ = np.array([[0.4865709, 0.2656677, 0.1982173], [0.2289746, 0.6917385, 0.0792869], [0.0, 0.0451134, 1.0439444]])
P3_TO_SRGB = np.linalg.inv(_SRGB2XYZ) @ _P3_2XYZ          # both D65


def open_rgb(src):
    """8-bit sRGB. The corpus before JPEGs carry a Display P3 ICC profile (Lightroom's exports are sRGB); reading
    them as sRGB, as PIL's convert('RGB') does, misstates their colours by ~1-2.5 dE (before_jpeg_is_display_p3 note)."""
    im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    icc = im.info.get('icc_profile'); im = im.convert('RGB')
    if not icc: return im
    from PIL import ImageCms
    desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
    if 'sRGB' in desc: return im
    if 'Display P3' in desc:
        u = np.asarray(im, np.float64) / 255
        lin = np.where(u > 0.04045, ((u + 0.055) / 1.055) ** 2.4, u / 12.92) @ P3_TO_SRGB.T
        lin = np.clip(lin, 0, 1); e = np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin)
        return Image.fromarray(np.clip(np.round(e * 255), 0, 255).astype(np.uint8))
    return ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile('sRGB'), outputMode='RGB')


def open_linear_prophoto(src, size=None):
    """Float linear ProPhoto (D50, Bradford) without gamut clipping, as Lightroom's working space holds a P3 JPEG."""
    from looks import TO_PP, srgb_dec
    im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    icc = im.info.get('icc_profile'); im = im.convert('RGB')
    if size and im.size != size: im = im.resize(size, Image.LANCZOS)
    lin = srgb_dec(np.asarray(im, np.float64) / 255)
    desc = ''
    if icc:
        from PIL import ImageCms
        desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
    return lin @ (TO_PP[3] if 'Display P3' in desc else TO_PP[0]).T


def prep_u8(im, size, mode):
    """uint8 RGB as fit_tone_ops2.prep builds it (before the Lab conversion)."""
    if im.size != size: im = im.resize(size, Image.LANCZOS)
    if mode == 'tone':
        return np.asarray(im.resize((TONE_W, round(TONE_W * size[1] / size[0])), Image.LANCZOS))
    W, H = size; s = min(CROP, W, H)
    return np.asarray(im.crop(((W - s) // 2, (H - s) // 2, (W - s) // 2 + s, (H - s) // 2 + s)))


class XBatch:
    """Test/train photos of the X batch with paths to every render (local SSD layout or a ROOT mirror)."""

    def __init__(self, mirror=None):
        self.mirror = Path(mirror) if mirror else None
        if self.mirror:
            m = json.loads((self.mirror / 'manifest.json').read_text())
            self.man, self.rec = m['manifest'], m['receipts']
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from common import SSD
            self.man = json.loads((SSD / 'jobs' / 'X_manifest.json').read_text()); self.rec = {}
            # control bases, the range-mask probe (X3 wrote out-of-range values) and the extra colour-training renders
            for extra in ('X2', 'X3b', 'XM'):
                xp = SSD / 'jobs' / f'{extra}_manifest.json'
                if not xp.exists(): continue
                xm = json.loads(xp.read_text()); self.man['jobs'] = self.man['jobs'] + xm['jobs']
                if extra == 'XM': self.man['train_more'] = xm['train']; self.man['noop'] = {**self.man['noop'], **xm['noop']}
            for name in ('X_pilot_manifest', 'X_manifest', 'X2_manifest', 'X3b_manifest', 'XM_manifest'):
                p = SSD / 'out' / f'{name}_receipts.json'
                if p.exists(): self.rec.update(json.loads(p.read_text()))
        self.test = [tuple(x) for x in self.man['test']]; self.train = [tuple(x) for x in self.man['train']]
        # XM photos (tools_check.more_colour): colour-family training renders only; the other fitters keep self.train
        self.train_more = [tuple(x) for x in self.man.get('train_more', [])]
        self.jobs = [j for j in self.man['jobs'] if j['job'] in self.rec]

    def path(self, p):
        p = Path(p)
        if not self.mirror: return p
        if 'lr_x_20261018' in str(p): return self.mirror / 'jobs' / 'processed' / p.name
        return self.mirror / 'noop' / p.name

    def out(self, job):
        return self.path(self.rec[job['job']]['output'])

    def noop(self, batch, aid, dom):
        if dom == 'jpg' and batch == 'T4':
            j = next((j for j in self.jobs if j['asset'] == aid and j['tool'] == 'noop'), None)
            return self.out(j) if j else None
        p = self.man['noop'].get(f'{batch}|{aid}|{dom}')
        return self.path(p) if p else None

    def before(self, batch, aid):
        if self.mirror:
            p = self.mirror / 'before' / f'{aid}.jpg'
            return (p if p.exists() else self.mirror / 'tone_cases' / aid / 'preview_before.jpg').read_bytes()
        if batch == 'O':
            from common import case_files
            return case_files(aid)['before_jpg']
        from common import SSD
        return (SSD / 'tone_cases' / aid / 'preview_before.jpg').read_bytes()

    def renders(self, aid, split=None):
        return [j for j in self.jobs if j['asset'] == aid and j['tool'] != 'noop' and (split is None or j['split'] == split)]


def stage(dest):
    """Copy what a mirror needs besides the renders themselves (manifest + receipts, no-op renders, test before JPEGs)."""
    import shutil
    dest = Path(dest); (dest / 'noop').mkdir(parents=True, exist_ok=True); (dest / 'before').mkdir(exist_ok=True)
    X = XBatch()
    (dest / 'manifest.json').write_text(json.dumps({'manifest': X.man, 'receipts': X.rec}))
    for k, p in X.man['noop'].items():
        q = dest / 'noop' / Path(p).name
        if not q.exists(): shutil.copy2(p, q)
    for b, a in X.test:
        q = dest / 'before' / f'{a}.jpg'
        if not q.exists(): q.write_bytes(X.before(b, a))


def stage_lists(dest):
    """Mirror manifest only, plus file lists for rsync straight from the source disks (the internal disk cannot hold
    a second copy of the XM no-op renders): dest/noop_files.txt (absolute paths, synced flat into noop/) and
    dest/before_files.txt (tone_cases/<asset>/preview_before.jpg relative to SSD, for training-photo before JPEGs)."""
    from common import SSD
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True); X = XBatch()
    (dest / 'manifest.json').write_text(json.dumps({'manifest': X.man, 'receipts': X.rec}))
    (dest / 'noop_files.txt').write_text(''.join(f'{p}\n' for p in X.man['noop'].values()))
    (dest / 'before_files.txt').write_text(''.join(f'tone_cases/{a}/preview_before.jpg\n' for b, a in X.train + X.train_more
                                                   if (SSD / 'tone_cases' / a / 'preview_before.jpg').exists()))


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    if sys.argv[1] == 'stage': stage(sys.argv[2])
    if sys.argv[1] == 'stage_lists': stage_lists(sys.argv[2])
