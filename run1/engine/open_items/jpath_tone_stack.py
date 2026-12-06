"""Extreme tone stacks on the JPEG path: a Lightroom job set and a bounded joint tone-stack model (exploratory,
20 Oct 2026; JPATH_PROBE_FINDINGS_20261019.md, "Tone stacks: extreme job set and a bounded joint model").

Why. Our renderer chains six single-tool operators (Exposure, Whites, Blacks: measured chart LUTs; Highlights and
Shadows: GB + raw-path ensembles; Contrast: pivot curve, run last on the JPEG path). On DEV's tone-only Lightroom
renders the chain scores median 1.42 / mean 2.09 dE00 (Contrast last: 1.40 / 1.89), and the error sits in extreme
stacks such as Contrast +100, Highlights -100, Shadows +100, Whites -100. A per-pixel GB residual over the chain
(jpath_tone_joint.py) helped typical stacks and blew up on two extreme ones (3.5 -> 10.1); the batch's tone_combo
draws seldom reach the extremes (its uniform draws are halved).

Job set (`jobs`). Tone-only stacks on the batch's 300 training photos, each a minimal packet (jpath_batch.packet,
common.jpeg_packet) on the photo's before JPEG, so every render is fitted as the change from that photo's existing
no-op render in its batch chunk. Designs (DESIGN_SIZES):
  pool     corpus-style extremes: train-split tone_combo recipes (jpath_batch.pools) with >= 2 sliders at |u| >= 0.7
           (u = v / 100, Exposure EV / 2) and |EV| <= 3 (the renderer's measured range), deduplicated, minus stacks the
           batch already rendered, most extreme first (sum of |u|)
  corner5  Contrast, Highlights, Shadows, Whites, Blacks at +-100: all 32 sign combinations, Exposure 0
  corner6  the same 32 corners with Exposure +-2 EV, half fraction: sign(Exposure) = product of the five signs
  pair     each of the 15 slider pairs at full scale (+-100, Exposure +-2 EV), all 4 sign combinations
  triple   each of the 20 triples at full scale, half of the 8 sign combinations (alternating halves by triple)
  lhs      all six set, a Latin hypercube over [-100, 100] (Exposure [-2, 2] EV)
  noop     a no-op render of a few photos: drift check against the batch's own no-op export (`drift`)
Stacks are dealt to the 60 photos jpath_fit holds out (every fifth training photo in chunk order; the frozen GB
models never saw them) and to the other 240 separately, one in five of each design to the held-out photos.

Model (`rows`, `dev`, `fit`). A residual over our chain, restricted to a family that cannot extrapolate. Per render
the correction is a 1-D lookup table applied pixelwise: a monotone tone curve on the chain output's L* (K tents,
knot values non-decreasing and within [0, 100]) and a chroma gain per L* (1 + g >= 0). Its 2K entries are predicted
from the six sliders (u, clamped) and four statistics of the tone stack's input image (z: L* mean, p5, p50, p95):
  kernel  a kernel-weighted average of the fit renders' oracle tables plus the zero table (the chain alone) at prior
          weight w0. Each prediction is a convex combination of monotone tables seen in training and the identity, so
          it is monotone and inside the training range by construction, and fades to the chain far from every
          training stack. This is the per-photo lookup table conditioned on all six sliders.
  ridge   ridge regression on u, u^2, pairwise products u_i u_j, z and z x u (inputs clamped), each entry clipped to
          the fit oracles' range and the curve projected back to monotone (bounded, but it can still bend inside the box).
Bandwidths, w0 and the ridge penalty are chosen by leave-one-photo-out mean dE00 on the fit photos only.
References: the chain alone (`cur`, the frozen renderer's stages); the chain with Contrast's pivot taken from the
stack's input instead of Contrast's own input (`pivN`, structural, no learning; every model is also fitted on it);
per-render oracles: the table family itself, a 13^3 colour LUT and the 2% low-pass fix (jpath_local_ident).
Scores: dE00 mean per render at 512 px (jpath_fit's scale) on the held-out photos' tone_stack and tone_combo renders,
the test photos' tone_combo renders (T1-T3), and DEV's tone-only Lightroom renders (jpath_dev_ladder L1: WB + tone).

Usage (burner, open_items/; JPATH_ON_BURNER=1 LR_STUDY_ROOT=~/lrxm/jpath/study; ~/r6/venv/bin/python3):
  jpath_tone_stack.py design                                    counts only, writes nothing
  jpath_tone_stack.py jobs TS1                                  -> JOBS/TS1/*.jpg + STUDY/jobs/JPTS1_manifest.json
  RENDER_TIMEOUT=600 python3 ../run_jobs.py JPTS1_manifest.json Lightroom renders (one client; never started here)
  jpath_tone_stack.py jobs-rep TS2 --from STUDY/jobs/JPTS1_manifest.json   replicated corpus extremes (40 stacks x 8 photos)
  jpath_batch.py check TS1 && jpath_tone_stack.py keep-meta TS1 sha256 + manifest/receipts into the chunk folder
  jpath_tone_stack.py drift TS1                                 no-op re-renders vs the batch's no-op exports
  jpath_tone_stack.py rows --cfg CFG --cache DIR [--chunks P0,..,T3,TS1] [--chunks-root DIR] [--workers 2] [--threads 2] [--scale full]
  jpath_tone_stack.py dev-ladder-jobs --work DEV2 --jd DIR --path-root DIR_ON_BURNER --protocol P   DEV2 tone-only (L1) jobs
  jpath_tone_stack.py dev  --cfg CFG --cache DIR --dev-work DIR --dev-jobs DIR [--dev-lr DIR] [--tag DEV|DEV2] [--workers 2] [--scale full]
  jpath_tone_stack.py score --models FIT_OUT --cache DIR[,DIR] --out F.json   saved maps as deployed, on any cache
  jpath_tone_stack.py swap --cfg CFG --work DEV2 --protocol P --models FIT_OUT --out F.json   whole recipe, tone group swapped
  jpath_tone_stack.py fit  --cache DIR --out DIR [--extra DIR,..] [--workers 2] [--no-ceilings]   extra: evaluation-only caches
"""
import itertools, json, os, random, shutil, sys, time
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

TAG = 'JPTS-20261020'
TONE = ('Exposure2012', 'Contrast2012', 'Highlights2012', 'Shadows2012', 'Whites2012', 'Blacks2012')
FULL = {'Exposure2012': 2.0, **{k: 100.0 for k in TONE[1:]}}       # the brief: sliders to +-100, Exposure to +-2 EV
EXPOSURE_MAX = 3.0                 # jpath_ops.RANGES['Exposure2012']: the measured Exposure LUTs stop at +-3 EV
DESIGN_SIZES = OrderedDict([('pool', 160), ('corner5', 32), ('corner6', 32), ('pair', 60), ('triple', 80), ('lhs', 96), ('noop', 10)])
POOL_EXTREME_U = 0.7               # a pool slider counts as extreme at |u| >= 0.7 (|v| >= 70, |EV| >= 1.4)
GATE_RAMP = (0.6, 0.7)             # deployed gate: the map fades in over this range of the second-largest |u| (None: hard gate)
SECONDS_PER_RENDER = 3.5           # the burner's Lightroom on batch jobs (batch.log, P1-P14: 3.0-3.6 s)
BATCH_CHUNKS = [f'P{i}' for i in range(15)] + ['T1', 'T2', 'T3']

# Correction family: K tents on L* in [0, 100]
K = 13
XK = np.linspace(0.0, 100.0, K)
LAM_SMOOTH, LAM_RIDGE = 0.01, 1e-3  # oracle fit: second-difference and ridge penalties per knot (exploratory choice)
U_CLAMP = {'Exposure2012': 1.5, **{k: 1.0 for k in TONE[1:]}}       # u clamp: +-3 EV and +-100
Z_NAMES = ('L_mean', 'L_p5', 'L_p50', 'L_p95')
SUB = 4000                          # pixels per render for the cross-validation objective
GUARD_DE = 0.5                      # PLACEHOLDER (owner unset): a render counts as "made worse" when dE00 rises by more
L1_STAGES = ('wb', 'exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'tone_joint')
TONE_STAGES = ('exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks')


def num(v, d=0.0):
    try: return float(str(v).replace('+', ''))
    except (TypeError, ValueError): return d


def stack_key(s):
    """A stack as Lightroom receives it: the six values after jpath_batch.fmt rounding."""
    import jpath_batch as jb
    return tuple(num(jb.fmt(k, num(s.get(k)))) for k in TONE)


def u_of(s):
    return np.array([np.clip(num(s.get(k)) / FULL[k], -U_CLAMP[k], U_CLAMP[k]) for k in TONE])


# ---------------------------------------------------------------- the job design
def structured(n_lhs=DESIGN_SIZES['lhs']):
    """[(design, {slider: value})] for the structured designs (module docstring), in a fixed order."""
    out, five = [], TONE[1:]
    for sg in itertools.product((-1, 1), repeat=5):
        out.append(('corner5', {k: FULL[k] * x for k, x in zip(five, sg)}))
    for sg in itertools.product((-1, 1), repeat=5):
        out.append(('corner6', {'Exposure2012': FULL['Exposure2012'] * int(np.prod(sg)), **{k: FULL[k] * x for k, x in zip(five, sg)}}))
    for a, b in itertools.combinations(TONE, 2):
        for sa, sb in itertools.product((-1, 1), repeat=2): out.append(('pair', {a: FULL[a] * sa, b: FULL[b] * sb}))
    for t, tr in enumerate(itertools.combinations(TONE, 3)):
        for sg in itertools.product((-1, 1), repeat=3):
            if int(np.prod(sg)) == (1 if t % 2 == 0 else -1): out.append(('triple', {k: FULL[k] * x for k, x in zip(tr, sg)}))
    rng = random.Random(f'{TAG}|lhs'); cols = []
    for k in TONE:
        st = list(range(n_lhs)); rng.shuffle(st); cols.append([((q + rng.random()) / n_lhs * 2 - 1) * FULL[k] for q in st])
    for i in range(n_lhs):
        out.append(('lhs', {k: round(cols[j][i], 2) if k == 'Exposure2012' else float(round(cols[j][i])) for j, k in enumerate(TONE)}))
    return out


def extremeness(s):
    return float(np.abs(u_of(s)).sum())


def pool_extremes(entries, n, seen):
    """Corpus-style extremes from train-split tone_combo pool entries (module docstring). Returns (stacks, n qualified)."""
    ok, keys = [], set()
    for e in entries:
        s = {k: num(e.get(k)) for k in TONE}; key = stack_key(s)
        if key in keys or key in seen or abs(s['Exposure2012']) > EXPOSURE_MAX or sum(1 for v in key if v) < 2: continue
        keys.add(key); ok.append(dict(zip(TONE, key)))
    ext = lambda s: int(np.sum(np.abs(u_of(s)) >= POOL_EXTREME_U - 1e-9)) >= 2
    order = sorted(ok, key=lambda s: (not ext(s), -extremeness(s), stack_key(s)))
    return order[:n], sum(ext(s) for s in ok)


def held_out_families(train_families):
    """jpath_fit.held_out: every fifth photo in first-seen order (the frozen GB models' held-out photos)."""
    return {f for i, f in enumerate(dict.fromkeys(train_families)) if i % 5 == 4}


def deal(stacks, train, hold):
    """[(photo, design, stack)]: each design's stacks shuffled, round(n * 60/300) to held-out photos and the rest to the
    others, both photo lists cycled (seeded) across designs so photos get near-equal counts."""
    rng = random.Random(f'{TAG}|deal')
    fit_ph = [p for p in train if p['family'] not in hold]; held_ph = [p for p in train if p['family'] in hold]
    rng.shuffle(fit_ph); rng.shuffle(held_ph); cyc = {'fit': itertools.cycle(fit_ph), 'held': itertools.cycle(held_ph)}
    by = OrderedDict()
    for d, s in stacks: by.setdefault(d, []).append(s)
    out = []
    for d, ss in by.items():
        ss = list(ss); rng.shuffle(ss); nh = round(len(ss) * len(held_ph) / len(train))
        out += [(next(cyc['held' if i < nh else 'fit']), d, s) for i, s in enumerate(ss)]
    return out


def batch_tone_combos(jobs_root):
    """stack_key of every tone_combo setting the batch rendered (chunk manifests on the burner)."""
    seen = set()
    for c in BATCH_CHUNKS:
        p = Path(jobs_root) / c / f'JP{c}_manifest.json'
        if not p.exists(): continue
        for j in json.loads(p.read_text())['jobs']:
            if j['tool'] == 'tone_combo': seen.add(stack_key({k: num(v) for k, v in j['setting'].items()}))
    return seen


def chunk_train_order(jobs_root):
    """Training families in first-seen order over the batch chunks P0..P14, or None when the manifests are not here."""
    order = []
    for c in BATCH_CHUNKS:
        p = Path(jobs_root) / c / f'JP{c}_manifest.json'
        if not p.exists(): return None
        order += [j['family'] for j in json.loads(p.read_text())['jobs'] if j['split'] == 'train']
    return list(dict.fromkeys(order))


def plan_jobs():
    """(per-photo job lists in photo order, summary). Deterministic: same photos.json, recipes.jsonl and chunks, same plan."""
    import jpath_batch as jb
    sel = jb.load_photos(); recipes = [json.loads(l) for l in open(jb.WORK / 'recipes.jsonl')]
    train = [p for p in sel['photos'] if p['split'] == 'train']
    order = chunk_train_order(jb.JOBS)
    if order is None: print('note: batch chunk manifests not found under', jb.JOBS, '- held-out photos from photos.json order', flush=True)
    elif order != [p['family'] for p in train]: sys.exit('STOP: chunk order of training photos differs from photos.json')
    hold = held_out_families([p['family'] for p in train])
    seen = batch_tone_combos(jb.JOBS)
    pool, n_ext = pool_extremes(jb.pools(recipes)['train'].get('tone_combo', []), DESIGN_SIZES['pool'], seen)
    dealt = deal([('pool', s) for s in pool] + structured(), train, hold)
    noop = random.Random(f'{TAG}|noop').sample(train, DESIGN_SIZES['noop'])
    per = OrderedDict((p['family'], []) for p in train)
    for p in noop: per[p['family']].append(('noop', {}))
    for p, d, s in dealt: per[p['family']].append((d, s))
    by_fam = {p['family']: p for p in train}
    plan = [(by_fam[f], js) for f, js in per.items() if js]
    n = sum(len(js) for _, js in plan); cnt = Counter(d for _, js in plan for d, _ in js)
    held = Counter(d for p, js in plan if p['family'] in hold for d, _ in js)
    summ = {'renders': n, 'photos': len(plan), 'held_out_photos_used': sum(p['family'] in hold for p, _ in plan),
            'designs': {d: cnt[d] for d in DESIGN_SIZES}, 'held_out_renders': {d: held[d] for d in DESIGN_SIZES},
            'pool_qualified_extremes': n_ext, 'pool_entries': len(jb.pools(recipes)['train'].get('tone_combo', [])),
            'batch_tone_combos_excluded': len(seen), 'expected_render_minutes': round(n * SECONDS_PER_RENDER / 60, 1)}
    return plan, hold, summ


def build(chunk):
    """Write the job JPEGs to JOBS/CHUNK/ and STUDY/jobs/JP<CHUNK>_manifest.json, as jpath_batch.jobs does. Never renders."""
    import jpath_batch as jb
    import whole_recipe_check as wr
    from common import jpeg_packet, SSD
    if not jb.ON_BURNER: sys.exit('STOP: build on the burner (JPATH_ON_BURNER=1, LR_STUDY_ROOT=~/lrxm/jpath/study)')
    mp = SSD / 'jobs' / f'JP{chunk}_manifest.json'
    if mp.exists(): sys.exit(f'STOP: {mp} exists; chunk {chunk} was built')
    if chunk in BATCH_CHUNKS: sys.exit(f'STOP: {chunk} is a batch chunk name')
    plan, hold, summ = plan_jobs(); jd = jb.JOBS / chunk; items = []
    for ph, js in plan:
        b = jb.before_jpg(ph)
        for k, (d, s) in enumerate(js):
            attrs = {kk: jb.fmt(kk, v) for kk, v in s.items() if v}
            data, _, mode = jpeg_packet(b, jb.packet(attrs, ''))
            label = 'noop' if d == 'noop' else f'ts_{d}'
            items.append((f"JP{chunk}_tr_{ph['family'][:8]}_{k:02d}_{label}.jpg", data, mode, ph, d, attrs))
    need = int(sum(len(x[1]) for x in items) * 2.2); jb.JOBS.mkdir(parents=True, exist_ok=True)
    for p in (jb.JOBS, Path.home()):
        free = shutil.disk_usage(p).free
        print(f'free near {p}: {free / 2**30:.2f} GiB; chunk {chunk} needs about {need / 2**20:.0f} MiB')
        if free - need < jb.MIN_FREE_GIB * 2**30: sys.exit(f'STOP: would leave under {jb.MIN_FREE_GIB} GiB near {p}; tell the owner')
    jd.mkdir(parents=True, exist_ok=True); man = []
    for name, data, mode, ph, d, attrs in items:
        p = jd / name
        if p.exists() and p.read_bytes() != data: sys.exit(f'STOP: {p} exists with different bytes')
        if not p.exists(): p.write_bytes(data)
        man.append({'job': name, 'path': str(p), 'family': ph['family'], 'variant': ph['variant'], 'split': 'train',
                    'tool': 'noop' if d == 'noop' else 'tone_stack', 'design': d, 'held_out': ph['family'] in hold,
                    'setting': attrs, 'xmp_storage': mode, 'input_sha256': wr.sha(data)})
    (SSD / 'jobs').mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps({'tag': TAG, 'batch_tag': jb.TAG, 'chunk': chunk, 'kind': 'tone-stack extremes (exploratory)',
                              'code': wr.rr.file_sha256(__file__), 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                              'summary': summ, 'photos': [ph['family'] for ph, _ in plan], 'jobs': man}, indent=1))
    print(f'{len(man)} jobs for {len(plan)} photos in {jd}; manifest {mp}'); print(json.dumps(summ, indent=1))


REP_STACKS, REP_FIT, REP_HELD = 40, 6, 2      # TS2: replicated corpus extremes (fit_v2: one photo per stack cannot separate photo from stack)


def farthest(U, n, seed_index=0):
    """Indices of n rows of U chosen by farthest-point sampling (deterministic), for coverage of the stack space."""
    pick = [seed_index]; d = np.sqrt(((U - U[seed_index]) ** 2).sum(1))
    while len(pick) < n:
        i = int(np.argmax(d)); pick.append(i); d = np.minimum(d, np.sqrt(((U - U[i]) ** 2).sum(1)))
    return pick


def plan_replicates(ts1_manifest):
    """TS2 plan: REP_STACKS of TS1's pool stacks (farthest-point in u, starting from the most extreme), each on REP_FIT
    fit photos and REP_HELD held-out photos that did not render it in TS1, photos cycled (seeded) for near-equal counts."""
    import jpath_batch as jb
    sel = jb.load_photos(); train = [p for p in sel['photos'] if p['split'] == 'train']; by = {p['family']: p for p in train}
    hold = held_out_families([p['family'] for p in train]); jobs = json.loads(Path(ts1_manifest).read_text())['jobs']
    pool = [(j['family'], {k: num(j['setting'].get(k)) for k in TONE}) for j in jobs if j.get('design') == 'pool']
    U = np.stack([u_of(s) for _, s in pool]); first = int(np.argmax(np.abs(U).sum(1)))
    rng = random.Random(f'{TAG}|rep'); fit_ph = [p for p in train if p['family'] not in hold]; held_ph = [p for p in train if p['family'] in hold]
    rng.shuffle(fit_ph); rng.shuffle(held_ph); cyc = {'fit': itertools.cycle(fit_ph), 'held': itertools.cycle(held_ph)}; out = []
    for k, i in enumerate(farthest(U, REP_STACKS, first)):
        own, s = pool[i]; used = {own}
        for kind, n in (('fit', REP_FIT), ('held', REP_HELD)):
            got = 0
            while got < n:
                p = next(cyc[kind])
                if p['family'] in used: continue
                used.add(p['family']); out.append((p, f'rep{k:02d}', s)); got += 1
    return out, hold


def build_replicates(chunk, ts1_manifest):
    """TS2 job JPEGs and manifest (as build): every job's design is 'rep', its stack id rep00..rep39 in 'stack'."""
    import jpath_batch as jb
    import whole_recipe_check as wr
    from common import jpeg_packet, SSD
    if not jb.ON_BURNER: sys.exit('STOP: build on the burner (JPATH_ON_BURNER=1, LR_STUDY_ROOT=~/lrxm/jpath/study)')
    mp = SSD / 'jobs' / f'JP{chunk}_manifest.json'
    if mp.exists(): sys.exit(f'STOP: {mp} exists; chunk {chunk} was built')
    plan, hold = plan_replicates(ts1_manifest); jd = jb.JOBS / chunk; jd.mkdir(parents=True, exist_ok=True); man = []; per = Counter()
    for ph, sid, s in plan:
        k = per[ph['family']]; per[ph['family']] += 1
        attrs = {kk: jb.fmt(kk, v) for kk, v in s.items() if v}; data, _, mode = jpeg_packet(jb.before_jpg(ph), jb.packet(attrs, ''))
        name = f"JP{chunk}_tr_{ph['family'][:8]}_{k:02d}_ts_{sid}.jpg"; p = jd / name
        if p.exists() and p.read_bytes() != data: sys.exit(f'STOP: {p} exists with different bytes')
        p.write_bytes(data)
        man.append({'job': name, 'path': str(p), 'family': ph['family'], 'variant': ph['variant'], 'split': 'train', 'tool': 'tone_stack',
                    'design': 'rep', 'stack': sid, 'held_out': ph['family'] in hold, 'setting': attrs, 'xmp_storage': mode, 'input_sha256': wr.sha(data)})
    summ = {'renders': len(man), 'stacks': REP_STACKS, 'per_stack': {'fit': REP_FIT, 'held': REP_HELD}, 'photos': len(per),
            'held_out_renders': sum(j['held_out'] for j in man), 'expected_render_minutes': round(len(man) * SECONDS_PER_RENDER / 60, 1)}
    mp.write_text(json.dumps({'tag': TAG, 'batch_tag': jb.TAG, 'chunk': chunk, 'kind': 'tone-stack replicated extremes (exploratory)',
                              'code': wr.rr.file_sha256(__file__), 'from': str(ts1_manifest), 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                              'summary': summ, 'photos': sorted(per), 'jobs': man}, indent=1))
    print(f'{len(man)} jobs in {jd}; manifest {mp}'); print(json.dumps(summ))


def drift(chunk):
    """Each no-op re-render in CHUNK against the photo's batch no-op export: identical pixels, dE00 at 512 px."""
    import jpath_fit as jf
    from skimage.color import deltaE_ciede2000
    from PIL import Image
    batch = carriers(jf)
    rows = []
    for j in jf.load_chunk(chunk)['jobs']:
        if j['tool'] != 'noop' or not j['export'] or j['family'] not in batch: continue
        a, b = np.asarray(Image.open(j['export']).convert('RGB')), np.asarray(Image.open(batch[j['family']]).convert('RGB'))
        rows.append({'family': j['family'][:8], 'pixels_identical': bool(a.shape == b.shape and (a == b).all()),
                     'dE00_512': round(float(deltaE_ciede2000(jf.render_lab(j['export']), jf.render_lab(batch[j['family']])).mean()), 4)})
    print(json.dumps({'n': len(rows), 'pixels_identical': sum(r['pixels_identical'] for r in rows),
                      'max_dE00_512': max((r['dE00_512'] for r in rows), default=None), 'rows': rows}, indent=1))


# ---------------------------------------------------------------- our chain, Lightroom's render, cached at 512 px
_M = {}


def _init(threads):
    try:
        import cv2; cv2.setNumThreads(threads)
    except ImportError: pass
    try:
        import torch; torch.set_num_threads(threads)
    except ImportError: pass


def _models(cfg):
    import recipe_renderer as rr
    if cfg not in _M: _M[cfg] = rr.Models(cfg)
    return _M[cfg]


def chain(x, recipe, models):
    """The renderer's WB + tone stages on float sRGB x, run as recipe_renderer.render runs them (rr.plan order: Contrast
    after H/S/W/B on the JPEG path). Returns (pre, cur, pivN): the image entering the tone stack; our chain's output;
    and the output with Contrast's pivot taken from `pre` instead of from Contrast's own input."""
    import recipe_renderer as rr
    s, run, problems, _ = rr.plan(recipe, models)
    bad = [p for p in problems if p.split(':')[0] in L1_STAGES]
    if bad: raise rr.RenderError('; '.join(bad))
    run = [st for st in run if st.name in L1_STAGES]; ctx = rr.Ctx(models); xs = [np.asarray(x, np.float32)]; pre = None
    step = lambda st, x: (np.asarray(st.run(x, s, ctx), np.float32) if st.float_native else
                          (x + (np.asarray(st.run(np.clip(x, 0, 1), s, ctx), np.float32) - np.clip(x, 0, 1))).astype(np.float32))
    for st in run:
        if st.name in TONE_STAGES and pre is None: pre = xs[0].copy()
        if st.name == 'contrast':
            jo = rr._jp_measured(models); p, orig = jo.pivot_of(np.clip(pre, 0, 1)), jo.pivot_of
            jo.pivot_of = lambda img, p=p: p
            try: alt = step(st, xs[0])
            finally: jo.pivot_of = orig
            xs = [step(st, xs[0]), alt]
        else: xs = [step(st, x) for x in xs]
    if pre is None: pre = xs[0]
    return pre, xs[0], xs[-1]


def _small(x):
    import jpath_fit as jf
    import recipe_renderer as rr
    from PIL import Image
    return np.asarray(jf.at_width(Image.fromarray(rr.to_u8(x))), np.uint8)


def _row(a):
    """Worker: one render -> cache npz (pre, S = cur, A = pivN, R = Lightroom; uint8 at 512 px) and its index row."""
    import jpath_batch as jb
    import jpath_fit as jf
    import recipe_renderer as rr
    from xtools_data import open_rgb
    meta, cfg, carrier, export, scale, out = a
    t0 = time.time(); row = dict(meta, scale=scale); src = carrier if isinstance(carrier, bytes) else str(carrier)
    try:
        recipe = rr.recipe_from_xmp_text(jb.packet(meta['setting'], ''))
        x = rr.read_before(src) if scale == 'full' else np.asarray(jf.at_width(open_rgb(src)), np.float32) / 255
        pre, S, A = chain(x, recipe, _models(cfg))
    except Exception as e:                   # a refusal (RenderError, out-of-range ValueError) or a failure: kept as a row
        row['refused'] = f'{type(e).__name__}: {str(e)[:300]}'; return row
    R = np.asarray(jf.at_width(open_rgb(str(export))), np.uint8); P, S8, A8 = _small(pre), _small(S), _small(A)
    if not (R.shape == S8.shape == A8.shape == P.shape): row['refused'] = f'shape mismatch {R.shape} {S8.shape}'; return row
    tmp = Path(str(out) + '.part.npz'); np.savez_compressed(tmp, pre=P, S=S8, A=A8, R=R); tmp.replace(out)
    row['shape'] = list(R.shape); row['seconds'] = round(time.time() - t0, 1); return row


def _index(cache):
    p = Path(cache) / 'rows.jsonl'
    return [json.loads(l) for l in open(p)] if p.exists() else []


def _npz(cache, key):
    return Path(cache) / (key.replace('/', '__') + '.npz')


def _run_rows(cache, args, workers, threads, scale):
    from multiprocessing import Pool
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True); have = _index(cache)
    if any(r.get('scale') != scale for r in have): sys.exit(f'STOP: {cache} holds rows at another scale')
    done = {r['key'] for r in have}; todo = [a for a in args if a[0]['key'] not in done]
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[v] = str(threads)       # spawned workers: sklearn's OpenMP GB predict otherwise takes every core (shared burner)
    print(f'{len(todo)} renders to cache ({len(done)} already), {workers} workers x {threads} threads, scale {scale}', flush=True)
    with open(cache / 'rows.jsonl', 'a') as fh, Pool(workers, initializer=_init, initargs=(threads,), maxtasksperchild=20) as pool:
        for i, row in enumerate(pool.imap_unordered(_row, todo), 1):
            fh.write(json.dumps(row) + '\n'); fh.flush()
            if i % 10 == 0 or i == len(todo): print(f"{i}/{len(todo)} {row['key']} {row.get('seconds', row.get('refused'))}", flush=True)


def carriers(jf):
    """{family: Lightroom no-op export} from the batch chunks (the carrier every batch render is fitted against)."""
    out = {}
    for c in BATCH_CHUNKS:
        if not (jf.CHUNKS / c / f'JP{c}_manifest_receipts.json').exists(): continue
        for j in jf.load_chunk(c)['jobs']:
            if j['tool'] == 'noop' and j['export'] and j['family'] not in out: out[j['family']] = j['export']
    return out


def rows(cfg, cache, chunks, workers, threads, scale, reverse=False):
    """Cache every tone_combo (batch) and tone_stack (TS chunks) render whose photo has a batch no-op export."""
    import jpath_fit as jf
    car = carriers(jf); args = []
    for c in chunks:
        if not (jf.CHUNKS / c / f'JP{c}_manifest_receipts.json').exists(): print('skip (no receipts):', c); continue
        for j in jf.load_chunk(c)['jobs']:
            if j['tool'] not in ('tone_combo', 'tone_stack') or not j['export'] or j['family'] not in car: continue
            meta = {'key': f"{c}/{j['job']}", 'source': 'batch', 'chunk': c, 'job': j['job'], 'family': j['family'], 'split': j['split'],
                    'tool': j['tool'], 'design': j.get('design', j['tool']), 'setting': j['setting']}
            args.append((meta, cfg, car[j['family']], j['export'], scale, _npz(cache, meta['key'])))
    _run_rows(cache, args[::-1] if reverse else args, workers, threads, scale)    # reverse: a second machine from the other end


def dev(cfg, cache, dev_work, dev_jobs, workers, threads, scale, dev_lr=None, tag='DEV'):
    """A development set's tone-only Lightroom renders (L1 jobs, WB + tone: jpath_dev_ladder for DEV, dev_ladder_jobs
    for DEV2) with our chain from each pair's before JPEG, the minimal packet Lightroom received rebuilt from the job's
    own setting. The manifest is <LADDER_PREFIX[tag]>_manifest.json in dev_jobs."""
    import whole_recipe_check as wr
    dev_work, dev_jobs = Path(dev_work), Path(dev_jobs); sel = {r['variant']: r for r in json.loads((dev_work / 'selection.json').read_text())['pairs']}
    args = []
    for j in json.loads((dev_jobs / f'{LADDER_PREFIX[tag]}_manifest.json').read_text())['jobs']:
        lr = Path(dev_lr or dev_jobs / 'processed') / j['job']
        if j['level'] != 'L1' or not lr.exists(): continue
        r = sel[j['variant']]; b = (dev_work / 'cases' / j['variant'] / 'preview_before.jpg').read_bytes()
        if 'before_sha256' in r and wr.sha(b) != r['before_sha256']: sys.exit(f"STOP: {tag} before JPEG changed for {j['variant']}")
        meta = {'key': f"{tag}/{j['job']}", 'source': 'dev', 'chunk': tag, 'job': j['job'], 'family': r.get('family', j['variant']),
                'split': tag.lower(), 'tool': 'dev_L1', 'design': f'{tag.lower()}_L1', 'setting': j['setting']}
        args.append((meta, cfg, b, lr, scale, _npz(cache, meta['key'])))
    _run_rows(cache, args, workers, threads, scale)


LADDER_PREFIX = {'DEV': 'JPDL', 'DEV2': 'JPDL2'}      # DEV: jpath_dev_ladder.py jobs; DEV2: dev_ladder_jobs below


def dev_ladder_jobs(work, jd, path_root, tag, protocol):
    """Tone-only Lightroom jobs for a whole-recipe set (DEV2): L1 of jpath_dev_ladder (WB + the six tone sliders, a
    minimal packet of the translated JPEG recipe's own values on the pair's before JPEG), named <prefix>_<pair>_L1.jpg
    with its own manifest <prefix>_manifest.json in jd, so nothing collides with DEV's JPDL jobs. Never renders."""
    import jpath_dev_ladder as dl
    import whole_recipe_check as wr
    from common import jpeg_packet
    from xmp_edit import minimal_packet
    wr.configure(protocol); work, jd = Path(work), Path(jd); px = LADDER_PREFIX[tag]; mp = jd / f'{px}_manifest.json'
    if mp.exists(): sys.exit(f'STOP: {mp} exists')
    jd.mkdir(parents=True, exist_ok=True); man = []
    for r, f, t in dl.pairs(work):
        a = dl.partial(t['lr_jpeg_xmp'], dl.LEVELS['L1'][0])
        data, _, mode = jpeg_packet(f['before_jpg'], minimal_packet(a if a.get('WhiteBalance') else {'WhiteBalance': 'As Shot', **a}))
        name = f'{px}_{wr.pair_id(r)}_L1.jpg'; p = jd / name
        if p.exists() and p.read_bytes() != data: sys.exit(f'STOP: {p} exists with different bytes')
        p.write_bytes(data)
        man.append({'job': name, 'path': str(Path(path_root) / name), 'variant': r['variant'], 'level': 'L1', 'setting': a, 'xmp_storage': mode,
                    'input_sha256': wr.sha(data)})
    mp.write_text(json.dumps({'tag': f'{tag}-L1 ({TAG})', 'protocol': str(protocol), 'code': wr.rr.file_sha256(__file__), 'jobs': man}, indent=1))
    n_tone = sum(1 for j in man if sum(1 for k in TONE if num(j['setting'].get(k))) >= 2)
    print(f'{len(man)} L1 jobs in {jd} ({n_tone} with two or more tone sliders); manifest {mp}')


# ---------------------------------------------------------------- the correction family: a monotone per-photo 1-D table
def tents(L):
    t = np.clip(L, 0, 100) / 100 * (K - 1); i = np.minimum(t.astype(np.int64), K - 2); return i, t - i


def _normal(i, f, w, y):
    """G = Phi' W Phi (K x K, tridiagonal) and b = Phi' W y for tent features."""
    a = 1 - f; G = np.zeros((K, K))
    G[np.diag_indices(K)] = np.bincount(i, w * a * a, K) + np.bincount(i + 1, w * f * f, K)
    off = np.bincount(i, w * a * f, K)[:K - 1]; G[np.arange(K - 1), np.arange(1, K)] += off; G[np.arange(1, K), np.arange(K - 1)] += off
    return G, np.bincount(i, w * a * y, K) + np.bincount(i + 1, w * f * y, K)


D2 = np.diff(np.eye(K), 2, axis=0)


def pav(y, w):
    """Weighted isotonic (non-decreasing) regression of y, pool-adjacent-violators."""
    bl = []
    for v, ww in zip(np.asarray(y, float), np.maximum(np.asarray(w, float), 1e-12)):
        bl.append([v, ww, 1])
        while len(bl) > 1 and bl[-2][0] > bl[-1][0]:
            v2, w2, c2 = bl.pop(); v1, w1, c1 = bl.pop(); bl.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return np.concatenate([[v] * c for v, _, c in bl])


def project(th, w=None, G=None):
    """Into the family: knot values G + dL non-decreasing (weighted PAV) and within [0, 100]; chroma gain 1 + g >= 0.
    G is the photo's chain curve on the index (chain_curve); for the output index it is the identity XK."""
    G = XK if G is None else G
    y = np.clip(pav(G + th[:K], np.ones(K) if w is None else w), 0, 100)
    return np.r_[y - G, np.maximum(th[K:], -1.0)]


def _reg(n):
    return n / K * (LAM_SMOOTH * D2.T @ D2 + LAM_RIDGE * np.eye(K))


def chain_curve(I_L, S_L):
    """The chain's effective tone curve on the index: knot values of a penalised tent fit of output L* on index L*
    (ridge toward the identity), and the knots' pixel mass. Index = output: exactly the identity."""
    i, f = tents(I_L); n = len(I_L); G, b = _normal(i, f, np.ones(n), S_L); R = _reg(n)
    return np.linalg.solve(G + R, b + R @ XK), np.diag(G) + 1e-3 * n / K


def table_oracle(S, R, I=None):
    """The best table in the family for one render (Lab pixels S -> R, (P, 3)), indexed on I's L* (the chain output S
    itself when I is None, as in v1; the tone stack's input for v2): penalised least squares, projected. Returns
    (table, chain curve G, knot mass)."""
    I = S if I is None else I; i, f = tents(I[:, 0]); n = len(S); reg = _reg(n)
    Gm, b = _normal(i, f, np.ones(n), R[:, 0] - S[:, 0]); dl = np.linalg.solve(Gm + reg, b)
    c2 = S[:, 1] ** 2 + S[:, 2] ** 2; m = max(float(c2.mean()), 1e-6)
    Gc, bc = _normal(i, f, c2, (S[:, 1] * (R[:, 1] - S[:, 1]) + S[:, 2] * (R[:, 2] - S[:, 2])) / np.maximum(c2, 1e-6))
    G, mass = (XK, np.diag(Gm) + 1e-3 * n / K) if I is S else chain_curve(I[:, 0], S[:, 0])
    return project(np.r_[dl, np.linalg.solve(Gc + reg * m, bc)], mass, G), G, mass


def apply_table(S, th, I=None):
    """Lab image S (..., 3) corrected by table th (2K,) indexed on I's L* (S's own when None): L* + dL(index),
    a*/b* scaled by 1 + gain(index)."""
    IL = (S if I is None else I)[..., 0]; L = S[..., 0] + np.interp(IL, XK, th[:K]); g = 1 + np.interp(IL, XK, th[K:])
    return np.stack([L, S[..., 1] * g, S[..., 2] * g], -1)


def apply_tables_sub(S, i, f, TH):
    """apply_table for many renders at once: S (n, P, 3), tent indices i/f of the index (n, P), tables TH (n, 2K)."""
    tk = lambda T: np.take_along_axis(T, i, 1) * (1 - f) + np.take_along_axis(T, i + 1, 1) * f
    L = S[..., 0] + tk(TH[:, :K]); g = 1 + tk(TH[:, K:])
    return np.stack([L, S[..., 1] * g, S[..., 2] * g], -1)


def z_of(lab):
    L = lab[..., 0].ravel(); return np.array([L.mean(), *np.percentile(L, [5, 50, 95])]) / 100


# ---------------------------------------------------------------- predictors (bounded)
def kernel_weights(Uq, Zq, Ut, Zt, hu, hz):
    d = (((Uq[:, None, :] - Ut[None]) / hu) ** 2).sum(-1)
    if hz: d = d + (((Zq[:, None, :] - Zt[None]) / hz) ** 2).sum(-1)
    return np.exp(-0.5 * d)


def kernel_predict(W, TH, w0):
    """Convex combination of the training tables and the zero table (weight w0)."""
    return (W @ TH) / (w0 + W.sum(1, keepdims=True))


def project_rows(P, Gs, masses):
    """Each predicted table projected into the family against its own photo's chain curve (input index)."""
    return np.stack([project(t, w, g) for t, g, w in zip(P, Gs, masses)])


def ridge_X(U, Z):
    iu, ju = np.triu_indices(U.shape[1], 1)
    return np.concatenate([U, U ** 2, U[:, iu] * U[:, ju], Z, (Z[:, :, None] * U[:, None, :]).reshape(len(U), -1)], 1)


class Ridge:
    def fit(self, X, Y, lam):
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-9; self.my = Y.mean(0); Xs = (X - self.mx) / self.sx
        self.W = np.linalg.solve(Xs.T @ Xs + lam * len(X) * np.eye(X.shape[1]), Xs.T @ (Y - self.my)); return self

    def predict(self, X):
        return ((X - self.mx) / self.sx) @ self.W + self.my


class ToneStackMap:
    """The fitted correction as data (JSON, no pickle). correct(S_lab, pre_lab, settings) -> corrected Lab: the
    photo's table from its sliders and statistics (z of pre_lab or of S_lab, per the map's z_from), indexed on S's or
    pre's L* (the map's index; v1 maps have none and use S), projected against the photo's own chain curve. Works at
    any size; statistics and the chain curve may come from a probe (stats_pre/stats_S)."""
    def __init__(self, d):
        self.d = d; self.index = d.get('index', 'out')
        if d['kind'] == 'kernel': self.U, self.Z, self.TH = np.array(d['U']), np.array(d['Z']), np.array(d['TH'])

    @classmethod
    def from_json(cls, path): return cls(json.loads(Path(path).read_text()))

    def weight(self, s):
        """The map's strength on these settings, in [0, 1]. Two or more tone sliders (recipe_renderer._tone_joint_active),
        and for a gated map ('gate': 'extreme') the stack's extremeness: with GATE_RAMP (lo, hi) a smoothstep in the
        second-largest |u| from 0 at lo to 1 at hi (1 for every stack the hard gate admitted, so those render as
        before); with GATE_RAMP None the hard gate (two or more sliders at |u| >= 0.7). The hard gate was a cliff that
        a recipe search used (JPATH_PROBE_FINDINGS_20261019.md, "What RL would do to the fast renderer")."""
        if sum(1 for k in TONE if num(s.get(k))) < 2: return 0.0
        if self.d.get('gate') != 'extreme': return 1.0
        u = u_of(s)
        if extreme(u): return 1.0
        if GATE_RAMP is None: return 0.0
        lo, hi = GATE_RAMP; u2 = float(np.sort(np.abs(u))[-2])
        if u2 <= lo: return 0.0
        t = min((u2 - lo) / (hi - lo), 1.0); return float(t * t * (3 - 2 * t))

    def active(self, s):
        """The map runs (weight > 0). Elsewhere the chain runs alone, pivot included."""
        return self.weight(s) > 0

    def input_pivot(self, s):
        """True when Contrast must take its pivot from the tone stack's input (a pivN map, active on these settings)."""
        return self.d['base'] == 'pivN' and self.active(s)

    def table(self, s, S_lab, pre_lab):
        """S_lab / pre_lab: the chain output and the stack's input (a probe of each is enough)."""
        d = self.d
        if not self.active(s): return np.zeros(2 * K)
        u, z = u_of(s)[None], z_of(pre_lab if d['z_from'] == 'pre' else S_lab)[None]
        if d['kind'] == 'kernel': th = kernel_predict(kernel_weights(u, z, self.U, self.Z, d['hu'], d['hz']), self.TH, d['w0'])[0]
        else: th = np.clip((((ridge_X(u, z) - np.array(d['mx'])) / np.array(d['sx'])) @ np.array(d['W']) + np.array(d['my']))[0], np.array(d['lo']), np.array(d['hi']))
        if self.index == 'pre':
            G, w = chain_curve(pre_lab[..., 0].ravel(), S_lab[..., 0].ravel()); th = project(th, w, G)
        elif d['kind'] == 'ridge': th = project(th)
        wt = self.weight(s)
        return th if wt >= 1 else th * wt        # a convex mix of the projected table and zero stays in the family

    def correct(self, S_lab, pre_lab, s, stats_S=None, stats_pre=None):
        th = self.table(s, S_lab if stats_S is None else stats_S, pre_lab if stats_pre is None else stats_pre)
        return S_lab if not th.any() else apply_table(S_lab, th, pre_lab if self.index == 'pre' else None)


def tone_joint_points(pre_pts, out_pts, s, m, probe_pre_lab=None, probe_out_lab=None):
    """The packaged stage for a LUT renderer (jpath_fast's 'tone_joint' slot, after the six tone stages): float sRGB
    points before (pre_pts) and after (out_pts) the tone stages -> corrected float sRGB points. The table's
    statistics and chain curve come from the probe rows (probe_*_lab, Lab) when given, else from the points.
    A pivN map also needs Contrast's pivot taken from the tone stack's input when m.input_pivot(s): the caller's
    Contrast stage does that (jpath_ops.pivot_of on the input probe), and out_pts must come from that chain."""
    import recipe_renderer as rr
    lab = lambda x: rr.rgb_to_lab(np.clip(x, 0, 1).astype(np.float64))
    So, Pr = lab(out_pts), lab(pre_pts)
    y = m.correct(So, Pr, s, probe_out_lab, probe_pre_lab)
    return out_pts if y is So else rr.lab_to_rgb(y).astype(np.float32)


def probe(x, step=4):
    return np.ascontiguousarray(np.clip(x, 0, 1)[::step, ::step])


def tone_joint_image(pre, out, s, m, step=4):
    """The packaged stage as one image pass, for a renderer whose tone stages do not all fold into one LUT (jpath_fast
    runs Highlights/Shadows as passes): float sRGB `pre` (the image entering the tone stack) and `out` (after the six
    tone stages, Contrast's pivot taken from `pre` when m.input_pivot(s)) -> corrected float sRGB. Statistics and the
    chain curve are read from probes (every step-th pixel at 512 px, as fitted); the correction is applied in cv2's
    float Lab with the round-trip-cancelling delta form y = out + rgb(lab + E) - rgb(lab)."""
    import cv2
    import recipe_renderer as rr
    if not m.active(s): return out
    rl = lambda x: rr.rgb_to_lab(x.astype(np.float64))
    k = max(1, round(step * max(out.shape[:2]) / 512)); th = m.table(s, rl(probe(out, k)), rl(probe(pre, k)))
    if not th.any(): return out
    c = np.clip(out, 0, 1).astype(np.float32); lab = cv2.cvtColor(c, cv2.COLOR_RGB2Lab)
    I = (cv2.cvtColor(np.clip(pre, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab) if m.index == 'pre' else lab)[..., 0]
    tk = lambda T: np.interp(I, XK, T).astype(np.float32); g = tk(th[K:])
    E = np.stack([tk(th[:K]), lab[..., 1] * g, lab[..., 2] * g], -1)
    back = lambda L: cv2.cvtColor(L, cv2.COLOR_Lab2RGB)
    return (out + (back(lab + E) - back(lab))).astype(np.float32)


# ---------------------------------------------------------------- fit and score
INDEXES = ('out', 'pre')            # table index: the chain output's L* (v1) or the tone stack's input L* (v2)


def _prep(a):
    """Worker: per cached render, Lab images at 512 px, statistics, pixel subsamples and the oracle tables for each
    base (cur, pivN) and index (out, pre)."""
    import recipe_renderer as rr
    import jpath_local_ident as jli
    from skimage.color import deltaE_ciede2000
    meta, path, ceilings = a; z = np.load(path); lab = {k: rr.rgb_to_lab(z[k].astype(np.float64) / 255) for k in ('pre', 'S', 'A', 'R')}
    R = lab['R'].reshape(-1, 3); P = lab['pre'].reshape(-1, 3); rng = np.random.default_rng(int(rr.file_sha256(path)[:8], 16))
    ix = rng.choice(len(R), min(SUB, len(R)), replace=False)
    out = {'meta': meta, 'u': u_of({k: num(v) for k, v in meta['setting'].items()}), 'R_sub': R[ix].astype(np.float32), 'pre_sub': P[ix].astype(np.float32),
           'z': {'pre': z_of(lab['pre']), 'cur': z_of(lab['S']), 'pivN': z_of(lab['A'])}}
    de = lambda X: float(deltaE_ciede2000(X, lab['R']).mean())
    for b, key in (('cur', 'S'), ('pivN', 'A')):
        S = lab[key].reshape(-1, 3); o = {'S_sub': S[ix].astype(np.float32), 'chain': de(lab[key]), 'th': {}, 'oracle': {}, 'oracle_L': {}}
        for ixn in INDEXES:
            th, G, w = table_oracle(S, R, None if ixn == 'out' else P); I = None if ixn == 'out' else lab['pre']
            o['th'][ixn] = th; o['oracle'][ixn] = de(apply_table(lab[key], th, I))
            o['oracle_L'][ixn] = de(apply_table(lab[key], comp_tables(th[None], 'L')[0], I))
            if ixn == 'pre': o['G'], o['mass'] = G, w
        if ceilings:
            M, Rr = z[key].astype(np.float32) / 255, z['R'].astype(np.float32) / 255
            o['oracle_lut3d'] = jli.de00(jli.lut3d_oracle(M, Rr), Rr); o['oracle_lowpass'] = jli.de00(jli.lowpass_oracle(M, Rr), Rr)
        out[b] = o
    return out


class Sub:
    """Pixel subsamples of many renders (one base and index), for scoring many candidate tables quickly."""
    def __init__(self, D, base, index):
        self.S = np.stack([d[base]['S_sub'] for d in D]).astype(np.float64); self.R = np.stack([d['R_sub'] for d in D]).astype(np.float64)
        I = self.S if index == 'out' else np.stack([d['pre_sub'] for d in D]).astype(np.float64)
        self.i, self.f = tents(I[..., 0]); self.index = index
        self.G = [d[base].get('G') for d in D]; self.w = [d[base].get('mass') for d in D]

    def fix(self, P):
        """Predicted tables into the family for each render's own photo (input index: its chain curve)."""
        return project_rows(P, self.G, self.w) if self.index == 'pre' else P

    def de(self, TH):
        from skimage.color import deltaE_ciede2000
        return deltaE_ciede2000(apply_tables_sub(self.S, self.i, self.f, TH), self.R).mean(1)


def zs(D, base, zf):
    """z of each render: statistics of the tone stack's input ('pre') or of the chain's output ('out')."""
    return np.stack([d['z']['pre' if zf == 'pre' else base] for d in D])


def comp_tables(TH, comp):
    """'L': the L* curve only (chroma gains zeroed); 'LC': curve and chroma gains."""
    TH = np.array(TH, float)
    if comp == 'L': TH[:, K:] = 0
    return TH


def robust(de, chain):
    """Model-choice objective: mean dE00 plus the mean increase over the chain, so damage to a render counts twice
    (the earlier residual's failure was its tail, not its mean)."""
    return float(de.mean() + np.maximum(de - chain, 0).mean())


def cv_kernel(D, base, index, grid, sub):
    """Leave-one-photo-out over the fit renders for each (components, z source, hu, hz, w0): mean dE00 on the pixel
    subsample and the robust objective."""
    U = np.stack([d['u'] for d in D]); TH0 = np.stack([d[base]['th'][index] for d in D]); ch = sub.de(np.zeros_like(TH0))
    fam = np.array([d['meta']['family'] for d in D]); same = fam[:, None] == fam[None]; res = []
    for zf in ('pre', 'out'):
        Z = zs(D, base, zf)
        for hu, hz in itertools.product(grid['hu'], grid['hz']):
            if hz is None and zf == 'out': continue                     # no z term: the same candidate as 'pre'
            W = kernel_weights(U, Z, U, Z, hu, hz); W[same] = 0
            for comp, w0 in itertools.product(('L', 'LC'), grid['w0']):
                de = sub.de(sub.fix(kernel_predict(W, comp_tables(TH0, comp), w0)))
                res.append({'comp': comp, 'z_from': zf, 'hu': hu, 'hz': hz, 'w0': w0, 'cv_mean': round(float(de.mean()), 4), 'cv_robust': round(robust(de, ch), 4),
                            'cv_worse_gt_guard': int((de - ch > GUARD_DE).sum())})
    return sorted(res, key=lambda r: r['cv_robust'])


def cv_ridge(D, base, index, lams, sub, folds=10):
    """Grouped (by photo, hashed into folds) CV for each (components, z source, ridge penalty)."""
    import whole_recipe_check as wr
    U = np.stack([d['u'] for d in D]); TH0 = np.stack([d[base]['th'][index] for d in D]); ch = sub.de(np.zeros_like(TH0))
    fold = np.array([int(wr.sha(f"{TAG}|fold|{d['meta']['family']}")[:8], 16) % folds for d in D]); res = []
    for comp, zf in itertools.product(('L', 'LC'), ('pre', 'out')):
        X = ridge_X(U, zs(D, base, zf)); TH = comp_tables(TH0, comp)
        for lam in lams:
            P = np.zeros_like(TH)
            for k in range(folds):
                tr, te = fold != k, fold == k
                if te.any(): P[te] = np.clip(Ridge().fit(X[tr], TH[tr], lam).predict(X[te]), TH[tr].min(0), TH[tr].max(0))
            P = sub.fix(P) if index == 'pre' else np.stack([project(t) for t in P])
            de = sub.de(P)
            res.append({'comp': comp, 'z_from': zf, 'lam': lam, 'cv_mean': round(float(de.mean()), 4), 'cv_robust': round(robust(de, ch), 4),
                        'cv_worse_gt_guard': int((de - ch > GUARD_DE).sum())})
    return sorted(res, key=lambda r: r['cv_robust'])


def summary(x, ref=None):
    x = np.asarray(x, float)
    if not len(x): return None
    out = {'n': len(x), 'median': round(float(np.median(x)), 3), 'mean': round(float(x.mean()), 3), 'p90': round(float(np.percentile(x, 90)), 3),
           'max': round(float(x.max()), 3)}
    if ref is not None:
        d = x - np.asarray(ref, float)
        out.update({'better': int((d < -0.1).sum()), 'worse': int((d > 0.1).sum()), f'worse_by_gt_{GUARD_DE}': int((d > GUARD_DE).sum()),
                    'max_increase': round(float(d.max()), 3)})
    return out


def role(meta, hold):
    if meta['source'] == 'dev': return meta['chunk'].lower()           # 'dev' or 'dev2'
    if meta['split'] == 'test': return 'test_tc'
    if meta['family'] in hold: return 'held_ts' if meta['tool'] == 'tone_stack' else 'held_tc'
    return 'fit'


def extreme(u):
    """A stack with two or more sliders at |u| >= 0.7 (the pool rule): the regime the chain gets wrong."""
    return int(np.sum(np.abs(u) >= POOL_EXTREME_U - 1e-9)) >= 2


def score_row(meta, path, maps):
    """dE00 at 512 px of the chain (cur, pivN) and of each map as deployed (ToneStackMap.correct) for one cached render."""
    import recipe_renderer as rr
    from skimage.color import deltaE_ciede2000
    z = np.load(path); lab = {k: rr.rgb_to_lab(z[k].astype(np.float64) / 255) for k in ('pre', 'S', 'A', 'R')}
    u = u_of({k: num(v) for k, v in meta['setting'].items()}); de = lambda X: round(float(deltaE_ciede2000(X, lab['R']).mean()), 3)
    row = {'key': meta['key'], 'design': meta['design'], 'setting': meta['setting'], 'n_tone': int(np.sum(u != 0)), 'extreme': extreme(u),
           'chain_cur': de(lab['S']), 'chain_pivN': de(lab['A'])}
    for name, m in maps.items():
        S = lab['S' if m.d['base'] == 'cur' else 'A']; th = m.table(meta['setting'], S, lab['pre'])
        if not m.active(meta['setting']): row[name] = row['chain_cur']                      # the chain alone, Contrast's own pivot
        else: row[name] = de(apply_table(S, th, lab['pre'] if m.index == 'pre' else None)) if th.any() else row[f"chain_{m.d['base']}"]
        row[f'{name}_max_dL'] = round(float(np.abs(th[:K]).max()), 2)
    return row


def table_of(rows_, names):
    ref = [r['chain_cur'] for r in rows_]
    return {v: summary([r[v] for r in rows_], None if v == 'chain_cur' else ref) for v in names if all(v in r for r in rows_)}


def fit(cache, out, workers, ceilings=True, extra=(), indexes=INDEXES):
    """Oracles, leave-one-photo-out model choice on the fit photos, the chosen kernel and ridge maps refitted on all fit
    renders (per base and index), and scores on every evaluation render as deployed. extra: caches whose rows are
    evaluation-only (DEV at full size: role 'dev_full'). Writes tone_stack_report.json, tone_stack_scores.jsonl and
    one JSON map per model (tone_stack_<kind>_<base>_<index>.json)."""
    import jpath_fit as jf
    import recipe_renderer as rr
    from multiprocessing import Pool
    cache, out = Path(cache), Path(out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    order = chunk_train_order(jf.CHUNKS)
    if order is None: sys.exit(f'STOP: batch chunk manifests not found under {jf.CHUNKS} (held-out photos come from them)')
    hold = held_out_families(order); idx, refused = [], []
    for c in [cache] + [Path(e) for e in extra]:
        for r in _index(c):
            if 'refused' in r: refused.append(r); continue
            r['role'] = role(r, hold) + ('' if c == cache else '_' + r['scale']); r['cache'] = str(c)
            if c != cache and r['role'].startswith('fit'): continue                     # extra caches never feed the fit
            if not _npz(c, r['key']).exists(): print('skip (no cache file yet):', r['key']); continue
            idx.append(r)
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '2')
    args = [(r, _npz(r['cache'], r['key']), ceilings and r['role'] != 'fit') for r in idx]
    with Pool(workers) as p: D = p.map(_prep, args, chunksize=4)
    roles = dict(Counter(d['meta']['role'] for d in D))
    print(f'{len(D)} renders prepared ({len(refused)} refused) in {time.time() - t0:.0f} s;', roles, flush=True)
    F = [d for d in D if d['meta']['role'] == 'fit']; E = [d for d in D if d['meta']['role'] != 'fit']
    if len(F) < 20: sys.exit(f'STOP: only {len(F)} fit renders')
    grid = {'hu': [0.4, 0.6, 1.0], 'hz': [None, 0.2], 'w0': [0.1, 0.3, 1.0]}
    lams = [10.0 ** e for e in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)]
    report = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'label': 'exploratory', 'code': rr.file_sha256(__file__),
              'cache': str(cache), 'extra': list(extra), 'scale': idx[0]['scale'] if idx else None, 'K': K, 'z': Z_NAMES, 'guard_dE00': GUARD_DE,
              'roles': roles, 'refused': [{k: r[k] for k in ('key', 'refused')} for r in refused], 'indexes': list(indexes),
              'held_out_rule': 'jpath_fit.held_out over batch chunk order (every fifth training photo)',
              'fit_designs': dict(Counter(d['meta']['design'] for d in F)), 'models': {}}
    U = np.stack([d['u'] for d in F]); maps = {}
    for base, ixn in itertools.product(('cur', 'pivN'), indexes):
        sub = Sub(F, base, ixn); ck = cv_kernel(F, base, ixn, grid, sub); cr = cv_ridge(F, base, ixn, lams, sub); kb, rb = ck[0], cr[0]
        TH0 = np.stack([d[base]['th'][ixn] for d in F]); THr = comp_tables(TH0, rb['comp'])
        Zr = zs(F, base, rb['z_from']); rm = Ridge().fit(ridge_X(U, Zr), THr, rb['lam'])
        common = {'base': base, 'index': ixn, 'knots': XK.tolist(), 'u_scale': FULL, 'u_clamp': U_CLAMP, 'z': Z_NAMES, 'label': 'exploratory',
                  'fit_renders': len(F), 'code': rr.file_sha256(__file__)}
        kern = {'kind': 'kernel', **common, 'comp': kb['comp'], 'z_from': kb['z_from'], 'hu': kb['hu'], 'hz': kb['hz'], 'w0': kb['w0'],
                'U': U.tolist(), 'Z': zs(F, base, kb['z_from']).tolist(), 'TH': comp_tables(TH0, kb['comp']).tolist(), 'families': [d['meta']['family'] for d in F]}
        ridge = {'kind': 'ridge', **common, 'comp': rb['comp'], 'z_from': rb['z_from'], 'lam': rb['lam'], 'mx': rm.mx.tolist(), 'sx': rm.sx.tolist(),
                 'my': rm.my.tolist(), 'W': rm.W.tolist(), 'lo': THr.min(0).tolist(), 'hi': THr.max(0).tolist()}
        for m in (kern, ridge):
            name = f"{m['kind']}_{base}_{ixn}"; p = out / f'tone_stack_{name}.json'; p.write_text(json.dumps(m)); maps[name] = ToneStackMap(m)
            report['models'][name] = {'sha256': rr.file_sha256(p), **{k: m[k] for k in ('comp', 'z_from', 'hu', 'hz', 'w0', 'lam') if k in m}}
        report['models'][f'kernel_{base}_{ixn}']['cv_top8'] = ck[:8]; report['models'][f'ridge_{base}_{ixn}']['cv_top8'] = cr[:8]
        report['models'][f'kernel_{base}_{ixn}']['cv_chain_mean'] = round(float(sub.de(np.zeros_like(TH0)).mean()), 3)
        report['models'][f'kernel_{base}_{ixn}']['fit_oracle'] = summary([d[base]['oracle'][ixn] for d in F])
        print(f'{base}/{ixn}: kernel {kb}  ridge {rb}  ({time.time() - t0:.0f} s)', flush=True)
    scores = []
    for d in E:
        m = d['meta']; row = {'role': m['role'], **score_row(m, _npz(m['cache'], m['key']), maps)}
        for base, ixn in itertools.product(('cur', 'pivN'), indexes):
            row[f'oracle_{base}_{ixn}'] = round(d[base]['oracle'][ixn], 3); row[f'oracle_L_{base}_{ixn}'] = round(d[base]['oracle_L'][ixn], 3)
        for base in ('cur', 'pivN'):
            for c in ('oracle_lut3d', 'oracle_lowpass'):
                if c in d[base]: row[f'{c}_{base}'] = round(d[base][c], 3)
        scores.append(row)
    names = ['chain_cur', 'chain_pivN', *maps] + sorted({k for r in scores for k in r if k.startswith('oracle')})
    groups = {}
    for r in scores:
        groups.setdefault(r['role'], []).append(r)
        if r['extreme'] and r['role'] != 'held_ts': groups.setdefault(r['role'] + '_extreme', []).append(r)
        if r['role'] == 'held_ts': groups.setdefault(f"held_ts:{r['design']}", []).append(r)
    report['scores'] = {g: table_of(rs, names) for g, rs in sorted(groups.items())}; report['seconds'] = round(time.time() - t0, 1)
    (out / 'tone_stack_scores.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in scores))
    (out / 'tone_stack_report.json').write_text(json.dumps(report, indent=1))
    for g, t in report['scores'].items():
        print(f'{g:20s}', '  '.join(f"{k} {v['mean']:.2f}" + (f"(+{v['max_increase']:.1f})" if 'max_increase' in v else '')
                                   for k, v in t.items() if v and not k.startswith('oracle_l') and not k.startswith('oracle_L')), flush=True)
    print('->', out / 'tone_stack_report.json')


def score(models_dir, caches, out, names=None):
    """Saved maps (models_dir/tone_stack_<kind>_<base>[_<index>].json) applied as deployed (ToneStackMap: the chain
    alone below two tone sliders) to every cached render of the given caches; dE00 at 512 px against Lightroom."""
    import recipe_renderer as rr
    maps = {p.stem.replace('tone_stack_', ''): ToneStackMap.from_json(p) for p in sorted(Path(models_dir).glob('tone_stack_*_*.json'))
            if p.stem.split('_')[2] in ('kernel', 'ridge') and (not names or p.stem.replace('tone_stack_', '') in names)}
    rows_ = [score_row(r, _npz(c, r['key']), maps) for c in caches for r in _index(c) if 'refused' not in r and _npz(c, r['key']).exists()]
    res = {'label': 'exploratory', 'models': str(models_dir), 'caches': [str(c) for c in caches], 'code': rr.file_sha256(__file__),
           'map_sha256': {n: rr.file_sha256(Path(models_dir) / f'tone_stack_{n}.json') for n in maps}, 'summary': {}, 'rows': rows_}
    for sub, rs in (('all', rows_), ('tone>=2', [r for r in rows_ if r['n_tone'] >= 2]), ('extreme', [r for r in rows_ if r['extreme']])):
        res['summary'][sub] = table_of(rs, ['chain_cur', 'chain_pivN', *maps])
    Path(out).write_text(json.dumps(res, indent=1))
    for sub, tb in res['summary'].items():
        print(f'{sub:8s}', '  '.join(f"{v} {x['median']:.3f}/{x['mean']:.3f}" + (f" (+{x['max_increase']:.2f}, worse>{GUARD_DE}: {x[f'worse_by_gt_{GUARD_DE}']})" if 'max_increase' in x else '')
                                    for v, x in tb.items() if x))
    print('->', out)


# ---------------------------------------------------------------- whole-recipe check with only the tone group changed
_HOOK = {}


def hook_renderer(rr, m):
    """Point the frozen renderer's tone_joint stage at map m (None: the chain alone). The tone stages record the image
    entering the stack (for z_from 'pre'); a pivN map also takes Contrast's pivot from it."""
    if _HOOK.get('installed') is not rr:
        orig = {n: rr.STAGE[n].run for n in TONE_STAGES}
        def wrap(n):
            def run(x, s, ctx):
                if '_tone_pre' not in ctx.receipt: ctx.receipt['_tone_pre'] = np.array(x, np.float32)
                if n == 'contrast' and _HOOK['m'] is not None and _HOOK['m'].input_pivot(s):
                    jo = rr._jp_measured(ctx.models); p, po = jo.pivot_of(np.clip(ctx.receipt['_tone_pre'], 0, 1)), jo.pivot_of
                    jo.pivot_of = lambda img, p=p: p
                    try: return orig[n](x, s, ctx)
                    finally: jo.pivot_of = po
                return orig[n](x, s, ctx)
            return run
        for n in TONE_STAGES: rr.STAGE[n].run = wrap(n)
        def tj(c, s, ctx):
            pre = ctx.receipt.pop('_tone_pre', None); mm = _HOOK['m']
            if mm is None: return c
            sl = lambda x: rr.rgb_to_lab(_small(x).astype(np.float64) / 255)          # statistics at 512 px, as fitted
            th = mm.table(s, sl(c), sl(pre)); _HOOK['max_dL'] = round(float(np.abs(th[:K]).max()), 2)
            if not th.any(): return c
            lab = lambda x: rr.rgb_to_lab(np.clip(x, 0, 1).astype(np.float64))
            y = apply_table(lab(c), th, lab(pre) if mm.index == 'pre' else None)
            return np.clip(rr.lab_to_rgb(y), 0, None).astype(np.float32)
        rr.STAGE['tone_joint'].run = tj; _HOOK['installed'] = rr
    _HOOK['m'] = m


def _swap_pair(a):
    """Worker: one pair, every variant: the frozen renderer's whole recipe at 512 px with the tone_joint stage hooked."""
    import jpath_fit as jf
    import recipe_renderer as rr
    import whole_recipe_check as wr
    from xtools_data import open_rgb
    from skimage.color import deltaE_ciede2000
    cfg, work, protocol, r, variants, only_extreme = a
    wr.configure(protocol); f = wr.case(Path(work), r); rec = rr.recipe_from_translation(wr.translated(f))
    b = np.asarray(jf.at_width(open_rgb(f['before_jpg'])), np.float32) / 255
    lr = next((Path(work) / 'lightroom').glob(f'*{wr.pair_id(r)}.jpg'), None)
    if lr is None: return {'pair': wr.pair_id(r), 'skipped': 'no Lightroom render'}
    L = rr.rgb_to_lab(np.asarray(jf.at_width(open_rgb(str(lr))), np.float64) / 255)
    s = rr.flat(rec); row = {'pair': wr.pair_id(r), 'n_tone': sum(1 for k in TONE if num(s.get(k))), 'extreme': extreme(u_of(s)),
                            'setting': {k: s.get(k) for k in TONE if num(s.get(k))}}
    if only_extreme and not row['extreme']: row['gated_out'] = True; return row          # a gated map leaves these at the chain
    for name, path in variants:
        hook_renderer(rr, ToneStackMap.from_json(path) if path else None); _HOOK.pop('max_dL', None)
        try: y, rc = rr.render(b, rec, _models(cfg), skip_unsupported=True)
        except (rr.RenderError, ValueError) as e: row[name] = None; row[f'{name}_refused'] = str(e)[:200]; continue
        Y = rr.rgb_to_lab(rr.to_u8(y).astype(np.float64) / 255)
        row[name] = round(float(deltaE_ciede2000(Y, L).mean()), 3) if Y.shape == L.shape else None
        if 'max_dL' in _HOOK: row[f'{name}_max_dL'] = _HOOK['max_dL']
    return row


def swap(cfg, work, protocol, models_dir, out, workers, threads, limit=None, only=None, chain_from=None, only_extreme=False):
    """Whole-recipe dE00 (512 px) to Lightroom's full-recipe renders of a development set (DEV2), the frozen renderer
    with its tone_joint stage off (chain) and set to each fitted map in models_dir. Only the tone group differs."""
    import whole_recipe_check as wr
    from multiprocessing import Pool
    wr.configure(protocol); sel = json.loads((Path(work) / 'selection.json').read_text())['pairs'][:limit]
    prior = {r['pair']: r for r in json.loads(Path(chain_from).read_text())['rows']} if chain_from else {}   # chain rows already rendered
    variants = ([] if prior else [('chain', None)]) + [(p.stem.replace('tone_stack_', ''), str(p)) for p in sorted(Path(models_dir).glob('tone_stack_*_*.json'))
                                    if p.stem.split('_')[2] in ('kernel', 'ridge') and (not only or p.stem.replace('tone_stack_', '') in only)]
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = str(threads)
    with Pool(workers, initializer=_init, initargs=(threads,)) as p:
        rows_ = p.map(_swap_pair, [(cfg, work, protocol, r, variants, only_extreme) for r in sel], chunksize=1)
    if prior: rows_ = [{**prior.get(r['pair'], {}), **r} for r in rows_]; variants = [('chain', None)] + variants
    for r in rows_:
        if r.get('gated_out'): r.update({v: r.get('chain') for v, _ in variants if v != 'chain'})
    ok = [r for r in rows_ if 'skipped' not in r and r.get('chain') is not None]; res = {'label': 'exploratory', 'work': str(work), 'variants': [v for v, _ in variants],
                                                                                 'code': __import__('recipe_renderer').file_sha256(__file__), 'rows': rows_, 'summary': {}}
    for sub, rs in (('all', ok), ('tone>=2', [r for r in ok if r['n_tone'] >= 2]), ('extreme', [r for r in ok if r['extreme']])):
        ref = [r['chain'] for r in rs]
        res['summary'][sub] = {v: summary([r[v] for r in rs if r.get(v) is not None], None if v == 'chain' else [r['chain'] for r in rs if r.get(v) is not None])
                               for v, _ in variants}
    Path(out).write_text(json.dumps(res, indent=1))
    for sub, t in res['summary'].items():
        print(f'{sub:9s}', '  '.join(f"{v} {x['median']:.3f}/{x['mean']:.3f}" + (f" (+{x['max_increase']:.2f})" if 'max_increase' in x else '') for v, x in t.items() if x))
    print('->', out)


def main(argv):
    if len(argv) < 2: sys.exit(__doc__)
    cmd, args = argv[1], argv[2:]
    opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    w, th, sc = int(opt('--workers', 2)), int(opt('--threads', 2)), opt('--scale', 'full')
    if sc not in ('full', '512'): sys.exit('--scale is full or 512')
    if opt('--chunks-root'): __import__('jpath_fit').CHUNKS = Path(opt('--chunks-root')).expanduser()     # batch chunks elsewhere (a copy)
    if cmd == 'design':
        plan, hold, summ = plan_jobs(); print(json.dumps(summ, indent=1))
        for d, s in [(d, s) for _, js in plan for d, s in js][:5]: print(' ', d, s)
    elif cmd == 'jobs': build(args[0])
    elif cmd == 'jobs-rep': build_replicates(args[0], opt('--from'))
    elif cmd == 'keep-meta':
        import jpath_batch as jb; jb.keep_meta(args[0]); print('kept manifest and receipts in', jb.JOBS / args[0])
    elif cmd == 'drift': drift(args[0])
    elif cmd == 'score': score(opt('--models'), opt('--cache').split(','), opt('--out'), (opt('--variants') or '').split(',') if opt('--variants') else None)
    elif cmd == 'swap': swap(opt('--cfg'), opt('--work'), opt('--protocol'), opt('--models'), opt('--out'), w, th, int(opt('--limit')) if opt('--limit') else None, (opt('--variants') or '').split(',') if opt('--variants') else None, opt('--chain-from'), '--only-extreme' in args)
    elif cmd == 'rows':
        rows(opt('--cfg'), opt('--cache'), opt('--chunks', ','.join(BATCH_CHUNKS + ['TS1'])).split(','), w, th, sc, '--reverse' in args)
    elif cmd == 'dev': dev(opt('--cfg'), opt('--cache'), opt('--dev-work'), opt('--dev-jobs'), w, th, sc, opt('--dev-lr'), opt('--tag', 'DEV'))
    elif cmd == 'dev-ladder-jobs': dev_ladder_jobs(opt('--work'), opt('--jd'), opt('--path-root'), opt('--tag', 'DEV2'), opt('--protocol'))
    elif cmd == 'fit': fit(opt('--cache'), opt('--out'), w, '--no-ceilings' not in args, [x for x in (opt('--extra') or '').split(',') if x],
                           tuple((opt('--index') or ','.join(INDEXES)).split(',')))
    else: sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv)
