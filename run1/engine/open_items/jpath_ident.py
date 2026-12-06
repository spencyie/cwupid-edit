"""Identify Lightroom's JPEG-path tools from the probe renders (jpath_probes.py). Exploratory measurement code.

Every measurement compares a probe export with the same chart's no-op export (the plan's "response" error: the
change Lightroom makes, separated from what its JPEG path does at zero settings), using tile-interior medians so the
export's JPEG noise averages out. Pixel values are encoded sRGB codes 0..255 read through xtools_data.open_rgb.

  jpath_ident.py noop        no-op exports vs the chart pixels; determinism repeats
  jpath_ident.py context     per tool and level: does a tile respond the same in A and in its permutation B?
  jpath_ident.py curves      neutral-tile response curves per tool and level -> probe_curves.json
"""
import json, sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import jpath_probes as jp

TAG = jp.TAG
CHARTS = jp.WORK / 'charts'


def ssd():
    from common import SSD
    return SSD


@lru_cache(None)
def layout():
    return json.loads((CHARTS / 'layout.json').read_text())


def jobs():
    man = json.loads((ssd() / 'jobs' / f'{TAG}_manifest.json').read_text())
    rp = ssd() / 'out' / f'{TAG}_manifest_receipts.json'; rc = json.loads(rp.read_text()) if rp.exists() else {}
    for j in man['jobs']: j['export'] = rc[j['job']]['output'] if j['job'] in rc else None
    return man['jobs']


@lru_cache(None)
def img(path):
    from xtools_data import open_rgb
    return np.asarray(open_rgb(str(path)), np.float64)


def chart_px(cid):
    return np.load(CHARTS / f'{cid}.npy').astype(np.float64)


def find(cid, tool, **setting):
    """The export of chart cid with tool at setting (values compared numerically)."""
    num = lambda v: float(str(v).replace('+', '')) if not isinstance(v, (int, float)) else float(v)
    for j in jobs():
        if j['chart'] == cid and j['tool'] == tool and j['export'] and all(num(j['setting'].get(k)) == float(v) for k, v in setting.items()):
            return img(j['export'])
    return None


def noop(cid):
    return find(cid, 'noop')


def interior(bbox, frac=0.25):
    x0, y0, x1, y1 = bbox; m = int((x1 - x0) * frac); return x0 + m, y0 + m, x1 - m, y1 - m


def tile_medians(im, cid, frac=0.25):
    """{source tile id: median RGB over the tile interior} for atlas charts (A, B, A_h, B_h, C)."""
    out = {}
    for t in layout()[cid]['tiles']:
        x0, y0, x1, y1 = interior(t['bbox'], frac); out[t['tile']] = np.median(im[y0:y1, x0:x1].reshape(-1, 3), 0)
    return out


# ---------------------------------------------------------------- reports
def report_noop():
    rows = {}
    for cid in layout():
        n = noop(cid)
        if n is None: continue
        d = n - chart_px(cid); rows[cid] = {'mean_abs_code': round(float(np.abs(d).mean()), 3), 'max_abs_code': round(float(np.abs(d).max()), 1),
                                           'mean_signed_rgb': np.round(d.reshape(-1, 3).mean(0), 3).tolist()}
    r0, r1 = find('A', 'repeat_noop'), noop('A')
    if r0 is not None and r1 is not None: rows['repeat_A_noop_max_abs_code'] = float(np.abs(r0 - r1).max())
    e0, e1 = find('A', 'repeat_Exposure2012', Exposure2012=1), find('A', 'Exposure2012', Exposure2012=1)
    if e0 is not None and e1 is not None: rows['repeat_A_exposure1_max_abs_code'] = float(np.abs(e0 - e1).max())
    print(json.dumps(rows, indent=1)); return rows


def context(tool, value, a='A', b='B'):
    """Per source tile: response in A minus response in B (tile medians, codes). Zero for a purely pixelwise tool."""
    ea, eb, na, nb = find(a, tool, **{key(tool): value}), find(b, tool, **{key(tool): value}), noop(a), noop(b)
    if any(x is None for x in (ea, eb, na, nb)): return None
    ta, tb, za, zb = tile_medians(ea, a), tile_medians(eb, b), tile_medians(na, a), tile_medians(nb, b)
    return {k: (ta[k] - za[k]) - (tb[k] - zb[k]) for k in ta}, {k: ta[k] - za[k] for k in ta}


def key(tool):
    return tool


def report_context():
    rows = {}
    for tool in jp.TONE + ('Texture', 'Clarity2012', 'Dehaze'):
        for v in (jp.EXPO if tool == 'Exposure2012' else jp.L100):
            r = context(tool, v)
            if r is None: continue
            diff, resp = r; d = np.array(list(diff.values())); s = np.array(list(resp.values()))
            rows[f'{tool}={v:g}'] = {'max_abs_context_code': round(float(np.abs(d).max()), 2), 'mean_abs_context_code': round(float(np.abs(d).mean()), 2),
                                     'mean_abs_response_code': round(float(np.abs(s).mean()), 2)}
    for k, r in rows.items(): print(f'{k:22s} response {r["mean_abs_response_code"]:6.2f}  context mean {r["mean_abs_context_code"]:5.2f} max {r["max_abs_context_code"]:6.2f}')
    return rows


def curves(tool, cid='A'):
    """{level: [(input code, output code)] for the 48 neutral tiles}, from tile medians (mean of R, G, B)."""
    lay = layout()[cid]; rgb = np.array(lay['tile_rgb'], float); out = {}
    z = tile_medians(noop(cid), cid)
    for v in (jp.EXPO if tool == 'Exposure2012' else jp.L100):
        e = find(cid, tool, **{tool: v})
        if e is None: continue
        t = tile_medians(e, cid); out[v] = [(float(rgb[k].mean()), float(z[k].mean()), float(t[k].mean())) for k in range(48)]
    return out


def report_curves():
    res = {tool: {str(v): c for v, c in curves(tool).items()} for tool in jp.TONE}
    (HERE / 'jpath_pilot_20261019' / 'probe_curves.json').write_text(json.dumps(res, indent=1))
    for tool, cs in res.items():
        for v, c in cs.items():
            pts = [c[i] for i in (0, 8, 16, 24, 32, 40, 47)]
            print(f'{tool:16s} {v:>6s}  ' + '  '.join(f'{x:5.1f}->{y:5.1f}' for _, x, y in pts))


if __name__ == '__main__':
    {'noop': report_noop, 'context': report_context, 'curves': report_curves}.get(sys.argv[1] if len(sys.argv) > 1 else '', lambda: sys.exit(__doc__))()
