"""DEV error attribution with Lightroom as the reference (exploratory, 20 Oct 2026; JPATH_PROBE_FINDINGS_20261019.md).

The whole-recipe DEV score says how far our render is from Lightroom's, not which stages are responsible. Here
Lightroom renders each DEV pair's before with partial recipes, and our renderer runs the same stage subsets:
  L1  white balance + the six tone sliders
  L2  L1 + Texture, Clarity, Dehaze
  L3  L2 + Vibrance, Saturation
  L4  the full recipe (the DEV run's own Lightroom render)
The error at each level, and its growth from one level to the next, attributes the whole-recipe error to stage
groups. DEV only (WR3 is never opened here). Partial recipes are minimal packets of the translated JPEG recipe's own
values (as the batch's jobs are), so crop, looks and local adjustments are absent at L1-L3 on both sides.

Usage (open_items/):
  jpath_dev_ladder.py jobs  --work DEV_DIR --jd JOB_DIR --path-root DIR_ON_LIGHTROOM_MAC   -> JOB_DIR/JPDL_manifest.json
  jpath_dev_ladder.py ours  --work DEV_DIR --models CFG          -> DEV_DIR/ladder_ours/<pair>_<level>.png
  jpath_dev_ladder.py score --work DEV_DIR --lr LR_EXPORT_DIR    -> DEV_DIR/ladder_scores.json
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import whole_recipe_check as wr
import recipe_renderer as rr
from xmp_edit import minimal_packet, remove_element
from xmp_fields import top_level

TONE = ('Exposure2012', 'Contrast2012', 'Highlights2012', 'Shadows2012', 'Whites2012', 'Blacks2012')
WB = ('WhiteBalance', 'IncrementalTemperature', 'IncrementalTint')
LEVELS = {'L1': (WB + TONE, ('wb', 'exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'tone_joint')),
          'L2': (WB + TONE + ('Texture', 'Clarity2012', 'Dehaze'), ('wb', 'exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'tone_joint', 'texture', 'clarity', 'dehaze')),
          'L3': (WB + TONE + ('Texture', 'Clarity2012', 'Dehaze', 'Vibrance', 'Saturation'),
                 ('wb', 'exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'tone_joint', 'texture', 'clarity', 'dehaze', 'vibsat'))}


def partial(lr_jpeg_xmp, keys):
    A = top_level(remove_element(lr_jpeg_xmp, 'Look'))
    a = {k: A[k] for k in keys if k in A}
    if a.get('WhiteBalance') != 'Custom': a = {k: v for k, v in a.items() if k not in WB}
    return a


def pairs(work):
    sel = wr.load_sel(work)
    for r in sel['pairs']:
        f = wr.case(work, r); t = wr.translated(f)
        if wr.sha(t['lr_jpeg_xmp']) != r['lr_jpeg_xmp_sha256']: sys.exit(f"STOP: translation changed since selection for {r['variant']}")
        yield r, f, t


def jobs(work, jd, path_root):
    from common import jpeg_packet
    jd.mkdir(parents=True, exist_ok=True); man = []
    for r, f, t in pairs(work):
        for lv, (keys, _) in LEVELS.items():
            a = partial(t['lr_jpeg_xmp'], keys)
            data, _, mode = jpeg_packet(f['before_jpg'], minimal_packet(a if a.get('WhiteBalance') else {'WhiteBalance': 'As Shot', **a}))
            name = f'JPDL_{wr.pair_id(r)}_{lv}.jpg'; (jd / name).write_bytes(data)
            man.append({'job': name, 'path': str(Path(path_root) / name), 'variant': r['variant'], 'level': lv, 'setting': a, 'xmp_storage': mode})
    (jd / 'JPDL_manifest.json').write_text(json.dumps({'jobs': man}, indent=1)); print(len(man), 'jobs in', jd)


def ours(work, cfg):
    from PIL import Image
    m = rr.Models(cfg); od = work / 'ladder_ours'; od.mkdir(exist_ok=True)
    for r, f, t in pairs(work):
        rec = rr.recipe_from_translation(t); b = rr.read_before(f['before_jpg'])
        for lv, (_, stages) in LEVELS.items():
            p = od / f'{wr.pair_id(r)}_{lv}.png'
            if p.exists(): continue
            try: y, rc = rr.render(b, rec, m, only=set(stages), skip_unsupported=True)
            except (rr.RenderError, ValueError) as e:      # skip_unsupported lets an out-of-range stage run; it may refuse itself
                (od / f'{wr.pair_id(r)}_{lv}.json').write_text(json.dumps({'refused': str(e)})); continue
            wr.save_view(Image.fromarray(rr.to_u8(y)), p); (od / f'{wr.pair_id(r)}_{lv}.json').write_text(json.dumps(rc, indent=1))
        print(wr.pair_id(r), flush=True)


def score(work, lr_dir):
    from PIL import Image
    rows = []; full = {}
    for x in (work / 'scores.json',):
        if x.exists(): full = {r['variant']: r for r in json.loads(x.read_text())['rows']}
    for r, f, t in pairs(work):
        pid = wr.pair_id(r); row = {'pair': pid, 'variant': r['variant']}
        lr4 = next((work / 'lightroom').glob(f'*{pid}.jpg'), None)
        L4 = wr.at_scale(Image.open(lr4).convert('RGB')) if lr4 else None
        for lv in LEVELS:
            o, l = work / 'ladder_ours' / f'{pid}_{lv}.png', Path(lr_dir) / f'JPDL_{pid}_{lv}.jpg'
            if not (o.exists() and l.exists()): continue
            O, Lr = wr.at_scale(Image.open(o).convert('RGB')), wr.at_scale(Image.open(l).convert('RGB'))
            row[lv] = wr.metrics(O, Lr)['dE00_mean']
            if L4 is not None: row[f'{lv}_lr_vs_full'] = wr.metrics(Lr, L4)['dE00_mean']
        fr = full.get(r['variant']) or {}; row['L4'] = (fr.get('ours_vs_lightroom') or {}).get('dE00_mean'); row['L4_refused'] = fr.get('ours_refused')
        rows.append(row); print(json.dumps(row), flush=True)
    (work / 'ladder_scores.json').write_text(json.dumps({'levels': {k: v[1] for k, v in LEVELS.items()}, 'rows': rows}, indent=1))


def main(argv):
    if len(argv) < 2: sys.exit(__doc__)
    cmd, args = argv[1], argv[2:]
    opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    wr.configure(opt('--protocol', 'whole_recipe_protocol_DEV.json'))
    work = Path(opt('--work'))
    if cmd == 'jobs': jobs(work, Path(opt('--jd')), opt('--path-root'))
    elif cmd == 'ours': ours(work, opt('--models'))
    elif cmd == 'score': score(work, opt('--lr'))
    else: sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv)
