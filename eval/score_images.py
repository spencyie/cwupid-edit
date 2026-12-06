"""Scores finished images against their targets (grid RULES.md). Reads no request and shows no image.
    python score_images.py JOBS.json OUT.jsonl [--no-lpips]
JOBS.json rows: {"id", "set", "model", "image", "target", "crop": null or JarvisArt's crop_mode}. It never prints a score."""
import io, json, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageCms, ImageOps
from skimage.metrics import structural_similarity
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')); cv2.setNumThreads(1)


def load(path):
    """8-bit sRGB pixels. sRGB and untagged files are used as stored; any other profile is converted."""
    im = ImageOps.exif_transpose(Image.open(path)); icc = Image.open(path).info.get('icc_profile'); note = 'untagged'
    if icc:
        p = ImageCms.ImageCmsProfile(io.BytesIO(icc)); note = ImageCms.getProfileDescription(p).strip()
        if 'sRGB' not in note: return ImageCms.profileToProfile(im.convert('RGB') if im.mode not in ('RGB', 'L', 'CMYK') else im, p, SRGB, outputMode='RGB', renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC), note
    return im.convert('RGB'), note


def crop(im, mode):
    """JarvisArt's square crops, exactly as test_global_metrics.py names them (commit 32a7e584)."""
    w, h = im.size; s = min(w, h)
    x, y = {'center': ((w - s) // 2, (h - s) // 2), 'right': (0, 0), 'left': (w - s, 0), 'rightd': (0, h - s), 'leftd': (w - s, h - s)}[mode]
    return im.crop((x, y, x + s, y + s))


def scores(image, target, mode, lp):
    a, na = load(image); t, nt = load(target); size = a.size
    if mode and a.width != a.height: a = crop(a, mode)
    g, e = np.asarray(t), np.asarray(a)
    if e.shape != g.shape: e = cv2.resize(e, (g.shape[1], g.shape[0]))                      # OpenCV's default, as in the released code
    x, y = g.astype(np.float64) / 255, e.astype(np.float64) / 255; mse = float(((x - y) ** 2).mean())
    r = {'l1': 100 * float(np.abs(x - y).mean()), 'l2': 1000 * mse, 'psnr': 10 * float(np.log10(1 / mse)) if mse > 0 else 99.0,
         'ssim': float(structural_similarity(g, e, channel_axis=2, data_range=255)), 'image_size': size, 'scored_size': [g.shape[1], g.shape[0]], 'profiles': [na, nt]}
    r['gray_match'] = float(np.corrcoef(np.asarray(Image.fromarray(g).convert('L').resize((128, 128), Image.BOX), float).ravel(), np.asarray(Image.fromarray(e).convert('L').resize((128, 128), Image.BOX), float).ravel())[0, 1])
    if lp: r['lpips'] = lp(g, e)
    return r


def lpips_alex():
    import lpips, torch
    torch.set_num_threads(2); net = lpips.LPIPS(net='alex', verbose=False).eval(); f = lambda v: torch.from_numpy(v.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1

    def run(g, e):
        with torch.no_grad(): return float(net(f(g), f(e)))
    return run


def main():
    jobs, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]); lp = None if '--no-lpips' in sys.argv else lpips_alex()
    done = {(r['model'], r['id']) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set(); bad = 0
    with open(out, 'a') as f:
        for n, j in enumerate(jobs, 1):
            if (j['model'], j['id']) in done: continue
            try: r = {**{k: j[k] for k in ('id', 'set', 'model')}, 'fallback': bool(j.get('fallback')), **scores(j['image'], j['target'], j.get('crop'), lp)}
            except Exception as x: bad += 1; print('FAILED', j['model'], j['id'], repr(x)[:200], flush=True); continue
            f.write(json.dumps(r) + '\n'); f.flush()
            if n % 50 == 0: print(n, 'of', len(jobs), flush=True)
    print('SCORING ENDED: %d jobs, %d failed' % (len(jobs), bad))


if __name__ == '__main__': main()
