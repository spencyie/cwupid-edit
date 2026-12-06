"""Batch renders for the fast renderer's fits, fetched from the R2 backup (jpath_batch.backup) while the burner is away.

Copies each chunk's manifest, receipts and SHA256SUMS, then the exports of the named tools (no job inputs), each
checked against SHA256SUMS. The folder layout is the burner's (CHUNKS/<chunk>/processed/...), so jpath_fit.load_chunk
reads it with jpath_fit.CHUNKS pointed here.

Usage (Mac, open_items/): jpath_fast_data.py fetch [--chunks P0,..,T3] [--tools noop,Highlights2012,..]
"""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

R2_PREFIX = 'research/jpath_renders_20261019'      # jpath_batch.R2_PREFIX (importing jpath_batch needs the Lightroom bridge code)
JHOME = Path(os.environ.get('JPATH_HOME', os.path.join(os.environ.get('EDITOR_RENDERER_ASSETS', 'assets/renderer'), 'jpath')))      # the Mac's layout; the burner mirrors it under its own home
ROOT = JHOME / 'fast' / 'chunks'
ALL = [f'P{i}' for i in range(15)] + ['T1', 'T2', 'T3']
TOOLS = ('noop', 'Highlights2012', 'Shadows2012', 'Dehaze', 'Clarity2012', 'Texture', 'LuminanceSmoothing', 'ColorNoiseReduction',
         'vignette', 'sharpen', 'tone_combo', 'Contrast2012', 'Whites2012', 'Blacks2012', 'Exposure2012')


def fetch(chunks, tools, workers=16):
    from concurrent.futures import ThreadPoolExecutor
    import whole_recipe_check as wr
    r2 = wr.R2(cap_usd=0.5); key = lambda c, rel: f'{R2_PREFIX}/{c}/{rel}'
    for c in chunks:
        d = ROOT / c; (d / 'processed').mkdir(parents=True, exist_ok=True)
        for n in ('SHA256SUMS', f'JP{c}_manifest.json', f'JP{c}_manifest_receipts.json'):
            if not (d / n).exists(): (d / n).write_bytes(r2.get(key(c, n)))
        sums = {rel: h for h, rel in (l.split('  ', 1) for l in (d / 'SHA256SUMS').read_text().splitlines() if l)}
        man = json.loads((d / f'JP{c}_manifest.json').read_text()); rc = json.loads((d / f'JP{c}_manifest_receipts.json').read_text())
        want = [f"processed/{Path(rc[j['job']]['output']).name}" for j in man['jobs'] if j['tool'] in tools and j['job'] in rc]
        def one(rel):
            p = d / rel
            if p.exists() and wr.sha(p.read_bytes()) == sums[rel]: return 0
            b = r2.get(key(c, rel))
            if wr.sha(b) != sums[rel]: raise ValueError(f'{c}/{rel}: sha256 differs from SHA256SUMS')
            tmp = p.with_suffix('.part'); tmp.write_bytes(b); tmp.replace(p); return len(b)
        with ThreadPoolExecutor(workers) as ex: got = sum(ex.map(one, want))
        print(f'{c}: {len(want)} exports ({got / 2**20:.0f} MiB fetched); R2 gets so far {r2.n_get}', flush=True)


if __name__ == '__main__':
    a = sys.argv[2:]; opt = lambda k, dflt: a[a.index(k) + 1] if k in a else dflt
    if len(sys.argv) > 1 and sys.argv[1] == 'fetch': fetch(opt('--chunks', ','.join(ALL)).split(','), set(opt('--tools', ','.join(TOOLS)).split(',')))
    else: sys.exit(__doc__)
