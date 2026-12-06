"""JPEG-path render batch (HANDOFF_LOCAL_AGENT_JPEG_PATH_20261019 step 3; RENDERER_TARGET_AMENDMENT_20261019).

Lightroom renders of the before JPEGs of JPEG-origin corpus pairs: one no-op render per photo ({'WhiteBalance':
'As Shot'}) plus single-tool settings, so every tool is fitted on the burner as the change from that photo's no-op
render on the JPEG path. No raw jobs.

Photos. JPEG-origin families of the 43k corpus-pass sample (SSD corpus_pass/pairs.jsonl), excluding the WR2, WR3 and
DEV selections and every family an earlier fit names (whole_recipe_check.trained_ids with the WR3 protocol's
sources). Families split by hash (split_of: 1 in 10 test). One pair per family in sha256('JP-20261019|' + family)
order; eligible = R2 files present, translate() ok, before state neutral (whole_recipe_check rules). The first
--n-test eligible test-split families are per-tool test photos, the first --n-train train-split families training
photos.

Settings. A JPEG-origin recipe's translated values are Lightroom's own JPEG-path slider values (translate() passes
them through), so draws use them directly: incremental WB, sharpening and NR as set on the JPEG. Training photos:
TRAIN_PLAN, each tool half from a training-family recipe, half uniform over RANGES. Test photos: the fixed LADDER
plus TEST_DRAWS from test-family recipes only. Recipes = the photos' own families plus --n-recipes XMP-only
families after them in the same order (recipes with a translator blocking note are not drawn from).

Disk. WORK (cases, photos.json, recipes.jsonl) is fetched on the Lightroom Mac (only it has the R2 profile) and copied
to the burner; job files and their exports live under JOBS/<chunk>/ on the internal disk one chunk at a time.
Where Lightroom runs on the burner itself (JPATH_ON_BURNER=1), WORK and JOBS are the burner's own folders
(JPATH_WORK, JPATH_JOBS, LR_STUDY_ROOT), chunks are built and kept in place, and the copy-and-delete step is skipped.
Before the first burner chunk, `parity` re-renders pilot jobs there and compares them with the MacBook's exports.

Usage (Lightroom Mac, from open_items/):
  jpath_batch.py photos [--n-train 300] [--n-test 30] [--n-recipes 1500]   -> WORK/photos.json, cases/, recipes.jsonl
  jpath_batch.py jobs CHUNK --train A:B [--test C:D]                       -> JOBS/CHUNK/, SSD/jobs/JP<CHUNK>_manifest.json
  RENDER_TIMEOUT=600 python3 ../run_jobs.py JP<CHUNK>_manifest.json        Lightroom renders (one client)
  jpath_batch.py check CHUNK                                               receipts, outputs, sha256 -> JOBS/CHUNK/SHA256SUMS
  jpath_batch.py backup CHUNK                                              checked chunk -> R2 R2_PREFIX/CHUNK/, verified by download
  jpath_batch.py run CHUNK,train=A:B[,test=C:D] ...                       the whole loop per chunk, stopping at the first failure
  jpath_batch.py parity [--from P0] [--n 48]                               re-render pilot jobs here; compare with their exports
  jpath_batch.py backup-remote CHUNK                                       (Mac) R2 backup of a chunk kept on the burner
  jpath_batch.py backup-follow CHUNK ...                                   (Mac) back up each burner chunk as it finishes
"""
import json, os, random, re, shutil, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import whole_recipe_check as wr
import tools_check as tc
from mask_check import with_children
from xmp_edit import minimal_packet, remove_element
from xmp_fields import top_level, look_name, num

TAG = 'JP-20261019'
SSD = wr.SSD
ON_BURNER = os.environ.get('JPATH_ON_BURNER') == '1'
WORK = Path(os.environ.get('JPATH_WORK', '~/lrxm/jpath/JP' if ON_BURNER else '/path/to/jpath_20261019/JP')).expanduser()
JOBS = Path(os.environ.get('JPATH_JOBS', '~/lrxm/jpath/chunks' if ON_BURNER else '/path/to/jpath_20261019/lr_jobs')).expanduser()
FROZEN = ('whole_recipe_results_20261019/selection.json', 'whole_recipe_WR3_20261019/selection.json',
          'whole_recipe_DEV_20261019/selection.json')
FIT_SOURCES = tuple(json.loads((HERE / 'whole_recipe_protocol_WR3.json').read_text())['extra_fit_id_sources'])
R2_PREFIX = 'research/jpath_renders_20261019'      # owner decision 19 Oct: renders are backed up to R2 as well as the burner
BURNER, BURNER_WORK = 'user@burner', 'lrxm/jpath/JP'      # the photo cache lives on the burner
MIN_FREE_GIB = 15        # handoff step 3: under ~15 GiB free, stop and tell the owner (the bridge refuses under 8)

TONE = ('Exposure2012', 'Contrast2012', 'Highlights2012', 'Shadows2012', 'Whites2012', 'Blacks2012')
SCALAR = ('Texture', 'Clarity2012', 'Dehaze', 'LuminanceSmoothing', 'ColorNoiseReduction')
WB = ('IncrementalTemperature', 'IncrementalTint')
# Uniform ranges. Handoff step 3: Whites/Blacks/Highlights to +/-100, Exposure to about +/-3 EV; WB covers the JPEG-
# origin corpus's 1-99% range of incremental values (about -50..+60, 43k sample, both axes).
RANGES = {'Exposure2012': (-3, 3), **{k: (-100, 100) for k in TONE[1:] + ('Texture', 'Clarity2012', 'Dehaze')},
          'LuminanceSmoothing': (0, 100), 'ColorNoiseReduction': (0, 100), 'IncrementalTemperature': (-60, 60),
          'IncrementalTint': (-60, 60)}
UNSIGNED = {'LuminanceSmoothing', 'ColorNoiseReduction', 'Sharpness', 'SharpenDetail', 'SharpenEdgeMasking'}
# Pilot P0 (19 Oct): the analytic Exposure matches the JPEG path to the no-op noise floor out to +/-3 EV, so training
# photos no longer get a single-slider Exposure render (the test ladder and tone_combo keep exercising it).
TRAIN_PLAN = list(TONE[1:]) + ['tone_combo', 'Texture', 'Clarity2012', 'Dehaze', 'wb', 'wb', 'LuminanceSmoothing',
                           'ColorNoiseReduction', 'vibsat', 'hsl', 'grade', 'curve', 'calib_or_bw', 'look', 'sharpen',
                           'vignette', 'grain']
LADDER = ([('Exposure2012', v) for v in (-3, -2, -1, -0.5, 0.5, 1, 2, 3)] +
          [(k, v) for k in TONE[1:] for v in (-100, -50, 50, 100)] +
          [(k, v) for k in ('Texture', 'Clarity2012') for v in (-50, 50)] + [('Dehaze', v) for v in (-40, 40, 80)] +
          [('LuminanceSmoothing', v) for v in (15, 40)] + [('ColorNoiseReduction', v) for v in (25, 50)] +
          [('wb', dict(zip(WB, tn))) for tn in ((-25, 0), (25, 0), (0, -25), (0, 25))])
TEST_DRAWS = ['tone_combo', 'vibsat', 'hsl', 'grade', 'curve', 'calib_or_bw', 'look', 'sharpen', 'vignette', 'grain']


def split_of(family):
    return 'test' if int(wr.sha(f'{TAG}|split|{family}')[:8], 16) % 10 == 0 else 'train'


def fmt(k, v):
    if isinstance(v, str): return v
    if k == 'Exposure2012': return f'{v:+.2f}'
    if k == 'SharpenRadius': return f'{v:+.1f}'
    return f'{v:.0f}' if k in UNSIGNED else f'{v:+.0f}'


# ---------------------------------------------------------------- recipes
def recipe_entries(lr_jpeg_xmp):
    """Per-tool pool entries of one translated JPEG-origin recipe (tools at their defaults are omitted)."""
    top = remove_element(lr_jpeg_xmp, 'Look').decode('utf-8', 'replace'); A = top_level(top.encode('utf-8'))
    g = lambda k: num(A.get(k), 0) or 0
    out = {k: [{k: g(k)}] for k in TONE + SCALAR if g(k)}
    t = {k: g(k) for k in TONE}
    if sum(bool(v) for v in t.values()) >= 2: out['tone_combo'] = [t]
    if any(g(k) for k in WB): out['wb'] = [{k: g(k) for k in WB}]
    if g('Sharpness'):
        out['sharpen'] = [{'Sharpness': g('Sharpness'), 'SharpenRadius': num(A.get('SharpenRadius'), 1.0),
                           'SharpenDetail': num(A.get('SharpenDetail'), 25), 'SharpenEdgeMasking': num(A.get('SharpenEdgeMasking'), 0)}]
    P = {}; tc.pool_add(P, A, top); out.update(P)
    m = re.search(rb'<crs:Look>.*?</crs:Look>', lr_jpeg_xmp, re.S); name = look_name(lr_jpeg_xmp)
    if m and name and not name.startswith('Adobe'): out['look'] = [{'name': name, 'xml': m.group(0).decode('utf-8', 'replace')}]
    return out


def pools(recipes):
    """{'train'|'test': {tool: [entries]}} from recipes.jsonl rows that may be drawn from."""
    P = {'train': {}, 'test': {}}
    for r in recipes:
        if r.get('blocked'): continue
        for k, v in r['entries'].items(): P[r['split']].setdefault(k, []).extend(v)
    return P


# ---------------------------------------------------------------- draws
ENDPOINT_P = 0.1      # pilot P0: recipes sit exactly at +/-100 often, so some uniform draws land on the range ends


def uniform(k, rng):
    lo, hi = RANGES[k]
    return rng.choice((lo, hi)) if rng.random() < ENDPOINT_P else rng.uniform(lo, hi)


def draw(tool, P, rng, train=True, i=0):
    """(label, attrs, children xml) for one tool, or None when the pool cannot supply it (looks have no uniform)."""
    from_recipe = lambda k: P.get(k) and rng.random() < 0.5
    if tool in TONE + SCALAR:
        v = rng.choice(P[tool])[tool] if from_recipe(tool) else uniform(tool, rng)
        return tool, {tool: fmt(tool, v)}, ''
    if tool == 'tone_combo':
        if from_recipe('tone_combo'): s = dict(rng.choice(P['tone_combo']))
        else:
            s = {k: 0.0 for k in TONE}
            for k in rng.sample(TONE, rng.randint(2, 4)): s[k] = uniform(k, rng) / 2
        return 'tone_combo', {k: fmt(k, v) for k, v in s.items() if v}, ''
    if tool == 'wb':
        if from_recipe('wb'): s = dict(rng.choice(P['wb']))
        else:
            s = {k: uniform(k, rng) for k in WB}; r = rng.random()
            if r < 1 / 3: s['IncrementalTint'] = 0.0
            elif r < 2 / 3: s['IncrementalTemperature'] = 0.0
        return 'wb', {'WhiteBalance': 'Custom', **{k: fmt(k, v) for k, v in s.items()}}, ''
    if tool == 'sharpen':
        s = dict(rng.choice(P['sharpen'])) if from_recipe('sharpen') else {
            'Sharpness': rng.uniform(10, 150), 'SharpenRadius': rng.choice([0.5, 0.8, 1.0, 1.5, 2.0, 3.0]),
            'SharpenDetail': rng.choice([0, 10, 25, 50, 80, 100]), 'SharpenEdgeMasking': rng.choice([0, 0, 30, 60, 90])}
        return 'sharpen', {k: fmt(k, v) for k, v in s.items()}, ''
    if tool == 'look':
        if not P.get('look'): return None
        e = rng.choice(P['look']); return 'look', {'look': e['name']}, e['xml']
    if tool == 'calib_or_bw': tool = 'bw' if i % 2 and P.get('bw') else 'calib'
    need = {'hsl': ('hsl_Hue', 'hsl_Saturation', 'hsl_Luminance'), 'curve': ('curve_master', 'curve_rgb', 'param')}.get(tool, (tool,))
    if not all(P.get(k) for k in need): return None
    label, s, ch = tc.sample(tool, P, rng, train)
    return label, {k: fmt(k, v) for k, v in s.items()}, ch


def packet(attrs, children):
    a = {k: v for k, v in attrs.items() if k != 'look'}
    x = minimal_packet(a if a.get('WhiteBalance') else {'WhiteBalance': 'As Shot', **a})
    return with_children(x, children) if children else x


def photo_jobs(ph, P, i):
    """[(label, attrs, children)] for one photo: the no-op first, then its plan."""
    rng = random.Random(f"{TAG}|jobs|{ph['family']}"); out = [('noop', {}, '')]
    if ph['split'] == 'train':
        for tool in TRAIN_PLAN:
            d = draw(tool, P['train'], rng, True, i)
            if d: out.append(d)
    else:
        for k, v in LADDER:
            out.append(('wb', {'WhiteBalance': 'Custom', **{kk: fmt(kk, vv) for kk, vv in v.items()}}, '') if k == 'wb' else (k, {k: fmt(k, v)}, ''))
        for tool in TEST_DRAWS:
            d = draw(tool, P['test'], rng, False, i)
            if d: out.append(d)
    return out


# ---------------------------------------------------------------- photos
def fetch_xmps(r2, row, d):
    """Recipe-only fetch: both settings XMPs and the proxy's DNG colour tags (no previews)."""
    sys.path.insert(0, str(HERE.parent / 'corpus_pass'))
    from pass_core import dng_tags_from_bytes
    names = ('preview_before_settings.xmp', 'preview_after_settings.xmp', 'dng_tags.json')
    if all((d / n).exists() for n in names): return d
    jobs = r2.jobs(row['family_id'])
    for mj in (j for j in (jobs or {}).values() if j.get('type') == 'manifest'):
        v = ((mj.get('result') or {}).get('variant')) or {}
        if v.get('id') != row['variant_id']: continue
        roles = v.get('required_roles') or {}
        if not all(k in roles for k in ('preview_before_settings', 'preview_after_settings')): return None
        px = [j for j in jobs.values() if j.get('type') == 'component' and j.get('state') == 'done' and (j.get('payload') or {}).get('role') == 'proxy_dng']
        if not px: return None
        px.sort(key=lambda j: (j['payload'].get('variant_kind') != 'creator'))
        key = ((px[0].get('receipt') or (px[0].get('result') or {}).get('receipt') or {}).get('object') or {}).get('key')
        got = {'preview_before_settings.xmp': r2.body(jobs[roles['preview_before_settings'][0]]),
               'preview_after_settings.xmp': r2.body(jobs[roles['preview_after_settings'][0]]),
               'dng_tags.json': json.dumps(dng_tags_from_bytes(r2.get(key, (0, 262144)), lambda o, s: r2.get(key, (o, s)))).encode()}
        d.mkdir(parents=True, exist_ok=True)
        for n, data in got.items():
            tmp = d / (n + '.part'); tmp.write_bytes(data); tmp.replace(d / n)
        return d
    return None


def read_xmps(d):
    return {'before_xmp': (d / 'preview_before_settings.xmp').read_bytes(), 'after_xmp': (d / 'preview_after_settings.xmp').read_bytes(),
            'tags': json.loads((d / 'dng_tags.json').read_text())}


def recipe_row(f, fam, split, source, block):
    try: t = wr.translated(f)
    except Exception: return None
    bad = [n for n in t['notes'] if n.startswith(block)]
    return {'family': fam, 'split': split, 'source': source, 'blocked': bad[0] if bad else None,
            'lr_jpeg_xmp_sha256': wr.sha(t['lr_jpeg_xmp']), 'entries': recipe_entries(t['lr_jpeg_xmp'])}


def candidates():
    rows = [json.loads(l) for l in open(SSD / 'corpus_pass' / 'pairs.jsonl')]
    rows = [r for r in rows if r.get('source_domain') == 'rendered_proxy']
    frozen = wr.frozen_families([HERE / p for p in FROZEN]); trained = wr.trained_ids(SSD / 'jobs', FIT_SOURCES, SSD)
    banned = {r['family_id'] for r in rows if r['family_id'] in trained or r.get('asset_id') in trained}
    counts, by_fam = Counter(), {}
    for r in rows:
        why = 'family in a frozen selection' if r['family_id'] in frozen else 'family used in earlier fits' if r['family_id'] in banned else None
        if why: counts['row: ' + why] += 1
        else: by_fam.setdefault(r['family_id'], []).append(r)
    order = [min(by_fam[f], key=lambda x: wr.sha(f"{TAG}|{x['variant_id']}")) for f in sorted(by_fam, key=lambda f: wr.sha(f'{TAG}|{f}'))]
    return order, counts, len(trained)


def photos(n_train, n_test, n_recipes):
    out = WORK / 'photos.json'
    if out.exists(): sys.exit(f'STOP: {out} exists; the photo set is frozen')
    from concurrent.futures import ThreadPoolExecutor
    order, counts, n_trained = candidates(); block = wr.blocking_notes(); r2 = wr.R2(cap_usd=0.5)
    cases = WORK / 'cases'; cases.mkdir(parents=True, exist_ok=True); want = {'train': n_train, 'test': n_test}
    picked = {'train': [], 'test': []}; recipes = []; tried = set()
    def fetch(row):
        try: return wr.fetch_case(r2, row, cases), None
        except RuntimeError: raise
        except Exception as e: return None, f'fetch error {type(e).__name__}'
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(order), 16):
            if all(len(picked[s]) >= want[s] for s in want): break
            chunk = [r for r in order[i:i + 16] if len(picked[split_of(r['family_id'])]) < want[split_of(r['family_id'])]]
            tried |= {r['variant_id'] for r in chunk}
            for row, (d, err) in zip(chunk, ex.map(fetch, chunk)):
                sp = split_of(row['family_id'])
                if d is None: counts['photo: ' + (err or 'missing R2 files')] += 1; continue
                f = wr.case(WORK, {'variant': row['variant_id']})
                try: t = wr.translated(f)
                except Exception: counts['photo: translate error'] += 1; shutil.rmtree(d, ignore_errors=True); continue
                sb = wr.rr.flat(wr.rr.recipe_from_xmp_text(f['before_xmp']))
                if [st.name for st in wr.rr.STAGES if st.name not in wr.NEUTRAL_OK and st.active(sb)]:
                    counts['photo: before state not neutral'] += 1; shutil.rmtree(d, ignore_errors=True); continue
                if len(picked[sp]) >= want[sp]: counts['photo: split already full'] += 1; shutil.rmtree(d, ignore_errors=True); continue
                picked[sp].append({'family': row['family_id'], 'variant': row['variant_id'], 'asset': row.get('asset_id'), 'split': sp,
                                   'before_sha256': wr.sha(f['before_jpg']), 'final_sha256': wr.sha(f['after_jpg'])})
                rr_ = recipe_row(f, row['family_id'], sp, 'photo', block)
                if rr_: recipes.append(rr_)
                counts[f'photo selected {sp}'] += 1
            print(f"photos: {len(picked['train'])}/{n_train} train, {len(picked['test'])}/{n_test} test", flush=True)
    xd = WORK / 'recipe_xmps'
    def fetch_x(row):
        try: return fetch_xmps(r2, row, xd / row['variant_id']), None
        except RuntimeError: raise
        except Exception as e: return None, f'fetch error {type(e).__name__}'
    rest = [r for r in order if r['variant_id'] not in tried][:n_recipes]       # families never tried as photos
    with ThreadPoolExecutor(8) as ex:
        for row, (d, err) in zip(rest, ex.map(fetch_x, rest)):
            if d is None: counts['recipe: ' + (err or 'missing R2 files')] += 1; continue
            rr_ = recipe_row(read_xmps(d), row['family_id'], split_of(row['family_id']), 'xmp_only', block)
            counts['recipe: ' + ('ok' if rr_ else 'translate error')] += 1
            if rr_: recipes.append(rr_)
    (WORK / 'recipes.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recipes))
    P = pools(recipes)
    res = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'tag': TAG, 'code': wr.rr.file_sha256(__file__),
           'excluded_ids_from_fits': n_trained, 'r2_requests': {'list': r2.n_list, 'get': r2.n_get}, 'counts': dict(counts.most_common()),
           'pool_sizes': {s: {k: len(v) for k, v in sorted(P[s].items())} for s in P}, 'photos': picked['test'] + picked['train']}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('r2_requests', 'counts', 'pool_sizes')}, indent=1))


# ---------------------------------------------------------------- jobs
def load_photos():
    p = WORK / 'photos.json'
    if not p.exists(): sys.exit(f'STOP: run photos first ({p})')
    return json.loads(p.read_text())


def pull_befores(phs):
    """Copy the chunk's before JPEGs from the burner cache to WORK/cases (only the missing ones); returns the paths
    fetched, which jobs() deletes again once the job files (which embed them) are written."""
    import subprocess, tempfile
    need = [f"cases/{p['variant']}/preview_before.jpg" for p in phs if not (WORK / 'cases' / p['variant'] / 'preview_before.jpg').exists()]
    if not need: return []
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f: f.write('\n'.join(need) + '\n')
    subprocess.run(['rsync', '-a', '--files-from', f.name, f'{BURNER}:{BURNER_WORK}/', str(WORK) + '/'], check=True, stdin=subprocess.DEVNULL)
    return [WORK / n for n in need]


def before_jpg(ph):
    b = (WORK / 'cases' / ph['variant'] / 'preview_before.jpg').read_bytes()
    if wr.sha(b) != ph['before_sha256']: sys.exit(f"STOP: before JPEG changed for {ph['variant']}")
    return b


def sl(s):
    a, b = (s or '0:0').split(':'); return slice(int(a or 0), int(b or 0))


def jobs(chunk, train, test):
    from common import jpeg_packet
    sel = load_photos(); P = pools(json.loads(l) for l in open(WORK / 'recipes.jsonl'))
    phs = [p for p in sel['photos'] if p['split'] == 'test'][sl(test)] + [p for p in sel['photos'] if p['split'] == 'train'][sl(train)]
    jd = JOBS / chunk; mp = SSD / 'jobs' / f'JP{chunk}_manifest.json'
    if mp.exists(): sys.exit(f'STOP: {mp} exists; chunk {chunk} was built')
    index = {p['family']: i for i, p in enumerate(sel['photos'])}; items = []; fetched = pull_befores(phs)
    for ph in phs:
        b = before_jpg(ph)
        for k, (label, attrs, ch) in enumerate(photo_jobs(ph, P, index[ph['family']])):
            data, _, mode = jpeg_packet(b, packet(attrs, ch))
            items.append((f"JP{chunk}_{ph['split'][:2]}_{ph['family'][:8]}_{k:02d}_{label}.jpg", data, mode, ph, label, attrs))
    need = int(sum(len(d) for _, d, *_ in items) * 2.2); JOBS.mkdir(parents=True, exist_ok=True)
    for p in (JOBS, Path.home()):
        free = shutil.disk_usage(p).free
        print(f'free near {p}: {free / 2**30:.2f} GiB; chunk {chunk} needs about {need / 2**20:.0f} MiB')
        if free - need < MIN_FREE_GIB * 2**30: sys.exit(f'STOP: would leave under {MIN_FREE_GIB} GiB near {p}; tell the owner')
    jd.mkdir(parents=True, exist_ok=True); man = []
    for name, data, mode, ph, label, attrs in items:
        p = jd / name
        if p.exists() and p.read_bytes() != data: sys.exit(f'STOP: {p} exists with different bytes')
        if not p.exists(): p.write_bytes(data)
        man.append({'job': name, 'path': str(p), 'family': ph['family'], 'variant': ph['variant'], 'split': ph['split'], 'tool': label,
                    'setting': attrs, 'xmp_storage': mode, 'input_sha256': wr.sha(data)})
    mp.write_text(json.dumps({'tag': TAG, 'chunk': chunk, 'code': wr.rr.file_sha256(__file__), 'photos': [p['family'] for p in phs], 'jobs': man}, indent=1))
    for f in fetched: f.unlink(); f.parent.rmdir() if not any(f.parent.iterdir()) else None    # the burner keeps the cache
    print(f'{len(man)} jobs for {len(phs)} photos in {jd}; manifest {mp};', dict(Counter(j['tool'] for j in man)))


ORDER_TOOLS = {'Exposure2012': {'Exposure2012': 0.7}, 'Contrast2012': {'Contrast2012': 40}, 'Highlights2012': {'Highlights2012': -60},
               'Shadows2012': {'Shadows2012': 50}, 'Whites2012': {'Whites2012': 30}, 'Blacks2012': {'Blacks2012': -30}, 'Dehaze': {'Dehaze': 30},
               'Clarity2012': {'Clarity2012': 30}, 'vibsat': {'Vibrance': 30}, 'wb': {'WhiteBalance': 'Custom', 'IncrementalTemperature': 20, 'IncrementalTint': 0}}


def order_jobs(chunk, test_slice):
    """Stage-order probe (20 Oct): on held-out test photos, every tool alone and every pair of ORDER_TOOLS at typical
    strengths. Comparing chained operators in both orders against Lightroom's pair render identifies the order."""
    from itertools import combinations
    from common import jpeg_packet
    sel = load_photos(); phs = [p for p in sel['photos'] if p['split'] == 'test'][sl(test_slice)]
    jd = JOBS / chunk; mp = SSD / 'jobs' / f'JP{chunk}_manifest.json'
    if mp.exists(): sys.exit(f'STOP: {mp} exists')
    fetched = pull_befores(phs); jd.mkdir(parents=True, exist_ok=True); man = []
    plans = [('noop', {})] + [(t, a) for t, a in ORDER_TOOLS.items()] + [(f'{t1}+{t2}', {**ORDER_TOOLS[t1], **ORDER_TOOLS[t2]}) for t1, t2 in combinations(ORDER_TOOLS, 2)]
    for ph in phs:
        b = before_jpg(ph)
        for k, (label, attrs) in enumerate(plans):
            a = {kk: fmt(kk, float(vv)) if not isinstance(vv, str) else vv for kk, vv in attrs.items()}
            data, _, mode = jpeg_packet(b, packet(a, '')); name = f"JP{chunk}_te_{ph['family'][:8]}_{k:02d}.jpg"; p = jd / name
            if not p.exists(): p.write_bytes(data)
            man.append({'job': name, 'path': str(p), 'family': ph['family'], 'variant': ph['variant'], 'split': 'test', 'tool': label, 'setting': a,
                        'xmp_storage': mode, 'input_sha256': wr.sha(data)})
    mp.write_text(json.dumps({'tag': TAG, 'chunk': chunk, 'kind': 'order probe', 'photos': [p['family'] for p in phs], 'jobs': man}, indent=1))
    for f in fetched: f.unlink(); f.parent.rmdir() if not any(f.parent.iterdir()) else None
    print(f'{len(man)} order-probe jobs for {len(phs)} photos -> {mp}')


def check(chunk):
    """Every job has a receipt and a complete export whose sha256 matches; writes SHA256SUMS (inputs and outputs,
    names relative to JOBS/CHUNK) for the copy to the burner."""
    man = json.loads((SSD / 'jobs' / f'JP{chunk}_manifest.json').read_text())
    rp = SSD / 'out' / f'JP{chunk}_manifest_receipts.json'; rc = json.loads(rp.read_text()) if rp.exists() else {}
    jd = JOBS / chunk; lines, bad, size = [], [], 0
    for j in man['jobs']:
        inp = Path(j['path']); r = rc.get(j['job'])
        if not r: bad.append(f"{j['job']}: no receipt"); continue
        out = Path(r['output'])
        if not out.exists(): bad.append(f"{j['job']}: export missing"); continue
        ib, ob = inp.read_bytes(), out.read_bytes()
        if wr.sha(ib) != j['input_sha256']: bad.append(f"{j['job']}: input changed")
        if wr.sha(ob) != r['sha256']: bad.append(f"{j['job']}: export sha256 differs from receipt")
        lines += [f'{wr.sha(ib)}  {inp.relative_to(jd)}', f"{r['sha256']}  {out.relative_to(jd)}"]; size += len(ob)
    (jd / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    n = len(man['jobs']); print(f'{n - len(bad)}/{n} jobs complete; exports {size / 2**20:.0f} MiB ({size / 2**20 / max(1, n - len(bad)):.2f} MiB per render)')
    for b in bad[:20]: print('  ' + b)
    if bad: sys.exit(f'STOP: {len(bad)} jobs incomplete; rerun run_jobs.py (it resumes from receipts)')


def backup(chunk, jd=None, meta=None, workers=8):
    """Upload a checked chunk (job inputs, exports, SHA256SUMS, manifest, receipts) to R2 under R2_PREFIX/CHUNK/ and
    verify every object by downloading it and comparing sha256. Class A puts at $4.50 per million. jd/meta: the
    chunk folder and its manifest + receipts when they are not at JOBS/CHUNK and the study root (backup_remote)."""
    from concurrent.futures import ThreadPoolExecutor
    jd = jd or JOBS / chunk; sums = jd / 'SHA256SUMS'
    if not sums.exists(): sys.exit(f'STOP: run check {chunk} first')
    files = [(jd / rel, rel, h) for h, rel in (l.split('  ', 1) for l in sums.read_text().splitlines() if l)]
    meta = meta or [SSD / 'jobs' / f'JP{chunk}_manifest.json', SSD / 'out' / f'JP{chunk}_manifest_receipts.json']
    for p in (sums, *meta):
        files.append((p, p.name, wr.sha(p.read_bytes())))
    r2 = wr.R2(cap_usd=0.5); key = lambda rel: f'{R2_PREFIX}/{chunk}/{rel}'
    def put(f):
        p, rel, h = f; data = p.read_bytes()
        if wr.sha(data) != h: raise ValueError(f'{p} changed since check')
        r2.s3.put_object(Bucket=wr.BUCKET, Key=key(rel), Body=data, Metadata={'sha256': h}); return len(data)
    def verify(f):
        _, rel, h = f; return wr.sha(r2.get(key(rel))) == h
    with ThreadPoolExecutor(workers) as ex: size = sum(ex.map(put, files))
    with ThreadPoolExecutor(workers) as ex: ok = sum(ex.map(verify, files))
    print(f'{len(files)} objects, {size / 2**20:.0f} MiB to {wr.BUCKET}/{R2_PREFIX}/{chunk}/; {ok}/{len(files)} verified by download; '
          f'requests ~${len(files) * 4.5e-6 + r2.n_get * 0.36e-6:.4f}')
    if ok != len(files): sys.exit('STOP: backup verification failed; keep the local copy')


def backup_remote(chunk):
    """(Lightroom-less Mac with the R2 profile) Back up a chunk that lives on the burner: copy it to a temporary folder,
    check it against its SHA256SUMS, upload and verify (backup), then delete the temporary copy."""
    import subprocess, tempfile
    t = Path(tempfile.mkdtemp(prefix=f'jpath_{chunk}_', dir=str(WORK.parent)))
    try:
        subprocess.run(['rsync', '-a', f'{BURNER}:lrxm/jpath/chunks/{chunk}/', f'{t}/'], check=True, stdin=subprocess.DEVNULL)
        if subprocess.run(['shasum', '-a', '256', '-c', '--quiet', 'SHA256SUMS'], cwd=t).returncode:
            sys.exit(f'STOP: the copy of {chunk} differs from its SHA256SUMS')
        backup(chunk, t, [t / f'JP{chunk}_manifest.json', t / f'JP{chunk}_manifest_receipts.json'])
    finally:
        shutil.rmtree(t, ignore_errors=True)


def backup_follow(chunks, poll=60):
    """(Mac) Follow a burner batch: wait for each chunk in order to be checked and kept on the burner (its receipts
    copied beside its files, which `run` does last), then backup_remote it. Chunks whose SHA256SUMS is already in R2
    are skipped, so a rerun resumes. Stops if the burner batch has ended without finishing the chunk being waited on."""
    import subprocess
    r2 = wr.R2(cap_usd=0.5)
    def in_r2(c):
        try: r2.s3.head_object(Bucket=wr.BUCKET, Key=f'{R2_PREFIX}/{c}/SHA256SUMS'); return True
        except Exception: return False
    sh = lambda cmd: subprocess.run(['ssh', '-n', BURNER, cmd], capture_output=True, text=True).returncode == 0
    for c in chunks:
        if in_r2(c): print(f'{c}: already in R2', flush=True); continue
        while not sh(f'test -f ~/lrxm/jpath/chunks/{c}/JP{c}_manifest_receipts.json -a -f ~/lrxm/jpath/chunks/{c}/SHA256SUMS'):
            if not sh('pgrep -f "jpath_batch[.]py run" >/dev/null'):          # [.] so the check never matches its own shell
                sys.exit(f'STOP: the burner batch is not running and {c} is not finished; see ~/lrxm/jpath/batch.log on the burner')
            time.sleep(poll)
        print(f'{c}: finished on the burner; backing up', flush=True); backup_remote(c)


def render(chunk):
    """Lightroom renders of a chunk through the existing runner (one client, RENDER_TIMEOUT=600); resumes from receipts."""
    import subprocess
    r = subprocess.run([sys.executable, str(HERE.parent / 'run_jobs.py'), f'JP{chunk}_manifest.json'], cwd=str(HERE.parent),
                       env={**os.environ, 'RENDER_TIMEOUT': '600'}, stdin=subprocess.DEVNULL)
    if r.returncode: sys.exit(f'STOP: run_jobs.py failed on {chunk} (exit {r.returncode}); rerun resumes from receipts')


def keep_meta(chunk):
    """On the burner the chunk folder is the storage: keep its manifest and receipts beside the files (jpath_fit reads them there)."""
    for p in (SSD / 'jobs' / f'JP{chunk}_manifest.json', SSD / 'out' / f'JP{chunk}_manifest_receipts.json'): shutil.copy2(p, JOBS / chunk / p.name)


def to_burner(chunk):
    """Copy a checked chunk (inputs, exports, SHA256SUMS, manifest, receipts) to the burner and verify every sha256 there;
    only then delete the Lightroom Mac's job files and exports (manifest and receipts stay on the SSD)."""
    import subprocess
    jd = JOBS / chunk; dest = f'{BURNER}:lrxm/jpath/chunks/{chunk}/'
    run = lambda *a: subprocess.run(list(a), check=True, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    run('ssh', '-n', BURNER, f'mkdir -p ~/lrxm/jpath/chunks/{chunk}')
    run('rsync', '-a', f'{jd}/', dest)
    run('rsync', '-a', str(SSD / 'jobs' / f'JP{chunk}_manifest.json'), str(SSD / 'out' / f'JP{chunk}_manifest_receipts.json'), dest)
    out = run('ssh', '-n', BURNER, f'cd ~/lrxm/jpath/chunks/{chunk} && shasum -a 256 -c SHA256SUMS | grep -vc ": OK$" || true').stdout.strip()
    n = len((jd / 'SHA256SUMS').read_text().splitlines())
    if out != '0': sys.exit(f'STOP: {out} files failed sha256 on the burner; the Mac copy of {chunk} is kept')
    shutil.rmtree(jd); print(f'{chunk}: {n} files verified on the burner; Mac copy deleted')


def parse_spec(spec):
    """'P1,train=12:32' or 'T1,test=1:10' -> ('P1', {'train': '12:32'})."""
    chunk, *kv = spec.split(','); return chunk, dict(x.split('=', 1) for x in kv)


def run_chunks(specs):
    """specs: 'P1,train=12:32' or 'T1,test=1:10'. Per chunk: jobs, Lightroom renders (run_jobs.py, one client,
    RENDER_TIMEOUT=600), check, R2 backup, burner copy + verification, Mac deletion. Stops at the first failure; a rerun
    resumes (jobs refuses a built chunk, so pass only the chunks still to do; run_jobs.py resumes from receipts)."""
    if ON_BURNER and not (JOBS / PARITY_FILE).exists(): sys.exit(f'STOP: run parity on this machine first ({JOBS / PARITY_FILE})')
    if ON_BURNER and json.loads((JOBS / PARITY_FILE).read_text())['verdict'] != 'same':
        sys.exit('STOP: parity says this Lightroom renders differently from the MacBook; do not mix the two')
    for spec in specs:
        chunk, kv = parse_spec(spec)
        if not (SSD / 'jobs' / f'JP{chunk}_manifest.json').exists(): jobs(chunk, kv.get('train'), kv.get('test'))
        for p in (JOBS, Path.home()):
            if shutil.disk_usage(p).free < MIN_FREE_GIB * 2**30: sys.exit(f'STOP: under {MIN_FREE_GIB} GiB free near {p} before rendering {chunk}; tell the owner')
        render(chunk); check(chunk)
        if not ON_BURNER: backup(chunk); to_burner(chunk); continue
        keep_meta(chunk)
        if os.environ.get('JPATH_R2') == '1': backup(chunk)              # only where this machine has the R2 profile
        else: print(f'{chunk}: kept on this machine; R2 backup pending: run `jpath_batch.py backup-remote {chunk}` on the Mac')


PARITY_FILE = 'parity.json'
MAC_LIGHTROOM = '15.6'                     # Lightroom Classic on the MacBook that rendered P0, WR3 and DEV (19 Oct 2026)
PARITY_MAX_DE = 0.1                        # PLACEHOLDER (owner unset): largest per-render mean dE00 still called "same"


def lightroom_version():
    import plistlib
    p = Path('/Applications/Adobe Lightroom Classic/Adobe Lightroom Classic.app/Contents/Info.plist')
    return plistlib.loads(p.read_bytes()).get('CFBundleShortVersionString') if p.exists() else None


def parity(src='P0', n=48):
    """Before the first chunk rendered by another machine's Lightroom: re-render n of chunk src's jobs here (round-robin
    over tools, so every tool and the no-op are in) under new file names (the catalog must not know a source path),
    then compare each export with the MacBook's: identical bytes, identical full-resolution pixels (exports differ in
    metadata such as the export timestamp, so bytes never match), and mean dE00 at 512 px. Writes JOBS/parity.json;
    `run` on the burner refuses to start unless its verdict is "same"."""
    sd = JOBS / src; man = json.loads((sd / f'JP{src}_manifest.json').read_text()); rc = json.loads((sd / f'JP{src}_manifest_receipts.json').read_text())
    by_tool = {}
    for j in man['jobs']:
        if j['job'] in rc: by_tool.setdefault(j['tool'], []).append(j)
    pick = []
    while len(pick) < n and any(by_tool.values()):
        for t in sorted(by_tool):
            if by_tool[t] and len(pick) < n: pick.append(by_tool[t].pop(0))
    chunk = f'PARITY{src}'; jd = JOBS / chunk; jd.mkdir(parents=True, exist_ok=True); out = []
    for j in pick:
        name = f"JP{chunk}_{j['job']}"; p = jd / name
        if not p.exists(): shutil.copyfile(sd / j['job'], p)
        if wr.sha(p.read_bytes()) != j['input_sha256']: sys.exit(f'STOP: {p} differs from the pilot input')
        out.append({**j, 'job': name, 'path': str(p), 'source_job': j['job']})
    mp = SSD / 'jobs' / f'JP{chunk}_manifest.json'; mp.parent.mkdir(parents=True, exist_ok=True); (SSD / 'out').mkdir(exist_ok=True)
    mp.write_text(json.dumps({'tag': TAG, 'chunk': chunk, 'parity_of': src, 'jobs': out}, indent=1))
    render(chunk)
    import numpy as np
    from PIL import Image
    from xtools_data import open_rgb
    px = lambda p: np.asarray(Image.open(p).convert('RGB'))
    prc = json.loads((SSD / 'out' / f'JP{chunk}_manifest_receipts.json').read_text()); rows = []
    for j in out:
        mine = Path(prc[j['job']]['output']); theirs = sd / 'processed' / Path(rc[j['source_job']]['output']).name
        m = wr.metrics(wr.at_scale(open_rgb(str(mine))), wr.at_scale(open_rgb(str(theirs))))
        a, b = px(mine), px(theirs)
        rows.append({'job': j['source_job'], 'tool': j['tool'], 'identical': prc[j['job']]['sha256'] == rc[j['source_job']]['sha256'],
                     'pixels_identical': bool(a.shape == b.shape and (a == b).all()),
                     'dE00_mean': m['dE00_mean'], 'dE00_p95': m['dE00_p95']})
    worst = max(r['dE00_mean'] for r in rows)
    res = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'lightroom_here': lightroom_version(), 'lightroom_macbook': MAC_LIGHTROOM,
           'n': len(rows), 'identical': sum(r['identical'] for r in rows), 'pixels_identical': sum(r['pixels_identical'] for r in rows), 'median_dE00': round(float(sorted(r['dE00_mean'] for r in rows)[len(rows) // 2]), 3),
           'max_dE00': worst, 'threshold_max_dE00': PARITY_MAX_DE, 'threshold_status': 'PLACEHOLDER (owner unset)',
           'verdict': 'same' if worst <= PARITY_MAX_DE else 'differs', 'rows': rows}
    (JOBS / PARITY_FILE).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1))
    for r in sorted(rows, key=lambda r: -r['dE00_mean'])[:8]: print('  ', r)


def main(argv):
    if len(argv) < 2: sys.exit(__doc__)
    cmd, args = argv[1], argv[2:]
    opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    if cmd == 'photos': photos(int(opt('--n-train', 300)), int(opt('--n-test', 30)), int(opt('--n-recipes', 1500)))
    elif cmd == 'jobs': jobs(args[0], opt('--train'), opt('--test'))
    elif cmd == 'check': check(args[0])
    elif cmd == 'backup': backup(args[0])
    elif cmd == 'run': run_chunks(args)
    elif cmd == 'order-jobs': order_jobs(args[0], opt('--test'))
    elif cmd == 'parity': parity(opt('--from', 'P0'), int(opt('--n', 48)))
    elif cmd == 'backup-remote': backup_remote(args[0])
    elif cmd == 'backup-follow': backup_follow(args)
    else: sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv)
