"""Whole-recipe check: stacked renders on raw-origin pairs and the JPEG-only test on JPEG-origin pairs, one Lightroom
batch. The protocol (pairs, metrics, verdict rules, amendment 1) is whole_recipe_protocol.json, frozen before scoring.

Pairs come from the v4 corpus sample (SSD corpus_pass/pairs_v4.jsonl). Each selected pair's before and after previews,
both settings XMPs and its proxy DNG's colour tags are fetched read-only from R2 (sha256-checked) into WORK/cases. Each
pair then gets four images: the before preview, the human final preview, Lightroom's JPEG path (the before JPEG with
translate()'s lr_jpeg_xmp, rendered by run_jobs.py) and ours (recipe_renderer.py on the same before JPEG and recipe).

Disk: WORK (cases, selection, our renders, scores, page; a few hundred MB) is on the study SSD. Only Lightroom's job
files and exports go to JOBS on the internal disk, because the bridge refuses to render under 8 GiB free near the job
or home; `jobs` refuses if the batch would leave under --min-free-gib (8.5) there.

Usage (Lightroom Mac, from open_items/):
  whole_recipe_check.py select [--n 40]     prefilter, fetch candidates, freeze the pairs  -> WORK/selection.json
  whole_recipe_check.py jobs                Lightroom jobs + manifest                       -> JOBS/, SSD/jobs/WR2_manifest.json
  ../run_jobs.py WR2_manifest.json          Lightroom renders (existing runner, one client)
  whole_recipe_check.py ours                our renders                                     -> WORK/ours/
  whole_recipe_check.py score               metrics, outcomes, verdicts                     -> WORK/scores.json
  whole_recipe_check.py page                the four-image comparison page                  -> WORK/page/index.html
  whole_recipe_check.py ablate              optional: leave-one-stage-out                   -> WORK/ablation.json
Options: --work DIR (default SSD/whole_recipe), --jobs-dir DIR (default $XTOOLS_ROOT/whole_recipe_jobs),
  --protocol FILE (default whole_recipe_protocol.json, the frozen WR2 check; a later check's protocol sets its tag,
  manifest, strata sizes, excluded selections and refusal rule), --models CFG (recipe_renderer.Models JSON).
A machine without the SSD (the burner) reads Lightroom's receipts and exports from WORK/lightroom/ (sha256-checked).
"""
import ast, hashlib, html, io, json, os, re, shutil, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import recipe_renderer as rr

SSD = Path(os.environ.get('LR_STUDY_ROOT', '/path/to/cwupid_units_translation_20261016')).expanduser()   # = common.SSD
UUID = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')
EXTRA_BLOCK = ('detail_reduction_not_representable_on_jpeg',)
NEUTRAL_OK = {'wb', 'profile', 'sharpen'}       # the translator removes these from the before state itself
SCALE = 512
# R2 archive layout (corpus_pass/r2_pass.py, open_items/fetch_profile_cases.py)
BUCKET = os.environ.get('EDITOR_CASES_BUCKET', ''); ENDPOINT = os.environ.get('EDITOR_CASES_ENDPOINT', '')  # run 1's private storage is not public
BASE = 'photo-edit-corpus/lightroom/direct_r2_20261012/native/lightroom-direct-r2-20261012'
CASE_FILES = ('preview_before.jpg', 'preview_after.jpg', 'preview_before_settings.xmp', 'preview_after_settings.xmp', 'dng_tags.json')


def configure(protocol=None):
    """Point the module at a protocol file. The frozen WR2 protocol has none of the keys read here and keeps the WR2
    values; a later check's protocol sets its own tag, manifest, strata sizes, excluded selections and refusal rule."""
    global PROTOCOL, P, TAG, MANIFEST, PREFIX, N, EXCLUDE, FIT_ID_SOURCES, REFUSAL_IS_OUTCOME
    PROTOCOL = Path(protocol).resolve() if protocol else HERE / 'whole_recipe_protocol.json'
    P = json.loads(PROTOCOL.read_text())
    TAG = P.get('tag', 'WR2-20261019'); MANIFEST = P.get('manifest', 'WR2_manifest.json'); PREFIX = TAG.split('-')[0] + '_'
    n = P['n_per_stratum']; N = dict(n) if isinstance(n, dict) else {'raw': n, 'jpeg': n}
    EXCLUDE = [HERE / x for x in P.get('exclude_families_of_selections', [])]
    FIT_ID_SOURCES = tuple(P.get('extra_fit_id_sources', ()))
    REFUSAL_IS_OUTCOME = P.get('renderer_refusal') == 'outcome'


configure()


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def blocking_notes():
    """corpus_pass/pass_core.py BLOCKING, read from its source (no import needed)."""
    src = (HERE.parent / 'corpus_pass' / 'pass_core.py').read_text()
    m = re.search(r'^BLOCKING = (\(.*?\))\n#', src, re.S | re.M)
    return tuple(ast.literal_eval(m.group(1))) + EXTRA_BLOCK


def trained_ids(jobs_dir, extra=(), root=None):
    """Every asset/family id named in any earlier manifest (training, validation and test photos of operator fits),
    plus ids in the file names and small JSON/text files under each `extra` folder (relative to root; corpus-wide
    metadata_scan.json files are scans, not fits, and are skipped)."""
    ids = set()
    for p in Path(jobs_dir).glob('*.json'):
        if not p.name.startswith('WR'): ids |= set(UUID.findall(p.read_text(errors='replace')))
    for d in extra:
        base = Path(root) / d
        for p in [base, *base.rglob('*')] if base.exists() else []:
            ids |= set(UUID.findall(str(p.relative_to(root))))
            if p.is_file() and p.suffix in ('.json', '.jsonl', '.txt') and p.name != 'metadata_scan.json' and p.stat().st_size < 50e6:
                ids |= set(UUID.findall(p.read_text(errors='replace')))
    return ids


def frozen_families(paths):
    """Family ids of other frozen selections (WR2, WR3, ...) that this selection must not reuse."""
    out = {}
    for p in paths:
        for r in json.loads(Path(p).read_text())['pairs']: out[r['family']] = Path(p).parent.name + '/' + Path(p).name
    return out


def prefilter(r):
    """Reason to drop a pass row before any download, or None (protocol exclusion 1)."""
    if r.get('error'): return 'pass row error'
    if not r.get('clean'): return 'not clean (blocking note, lens blur or Point Color)'
    if any(r.get(k) for k in ('ai_masks', 'analytic_masks', 'brush_masks', 'range_masks')): return 'local masks'
    if r.get('heal_remove'): return 'heal or remove'
    notes = r.get('notes') or []
    if 'geometry_estimated_homography_required' in notes: return 'geometry needs a homography'
    if any(n in notes for n in EXTRA_BLOCK): return 'detail reduction'
    return None


def category(problem):
    head = re.split(r'[:(]', problem, maxsplit=1)[0].strip()
    return head + (' range' if 'outside fitted range' in problem else '')


def pair_id(r):
    return f"{r['variant'][:8]}_{r['origin']}"


def code_hashes(models):
    out = {'whole_recipe_check.py': rr.file_sha256(__file__), 'recipe_renderer.py': rr.file_sha256(rr.__file__),
           'protocol': rr.file_sha256(PROTOCOL), 'xm_choice': rr.file_sha256(models.p['choice'])}
    man = models.p['final_tone'] / 'manifest.json'
    if man.exists(): out['final_tone_manifest'] = rr.file_sha256(man)
    return out


# ---------------------------------------------------------------- R2 cases
class R2:
    """Read-only, sha256-checked fetches with a request-cost cap (R2 class A/B prices; egress is free)."""
    def __init__(self, cap_usd=0.5):
        import boto3
        from botocore.config import Config
        self.s3 = boto3.Session(profile_name=os.environ.get('EDITOR_CASES_PROFILE')).client('s3', endpoint_url=ENDPOINT, region_name='auto', config=Config(
            retries={'max_attempts': 6, 'mode': 'adaptive'}, response_checksum_validation='when_required', request_checksum_calculation='when_required'))
        self.n_list = self.n_get = 0; self.cap = cap_usd
        import threading; self.lock = threading.Lock()

    def _count(self, kind):
        with self.lock:
            setattr(self, kind, getattr(self, kind) + 1); c = self.n_list * 4.50e-6 + self.n_get * 0.36e-6
        if c > self.cap: raise RuntimeError(f'R2 request cost estimate ${c:.3f} passed the cap')

    def get(self, key, rng=None):
        kw = {'Bucket': BUCKET, 'Key': key}
        if rng: kw['Range'] = f'bytes={rng[0]}-{rng[0] + rng[1] - 1}'
        self._count('n_get'); return self.s3.get_object(**kw)['Body'].read()

    def jobs(self, fid):
        self._count('n_list')
        objs = self.s3.list_objects_v2(Bucket=BUCKET, Prefix=f'{BASE}/families/{fid}/manifest/')
        mans = sorted(objs.get('Contents', []), key=lambda o: o['LastModified'])
        if not mans: return None
        m = json.loads(self.get(mans[-1]['Key'])); jobs = {}
        for ref in m.get('pages') or []:
            for j in json.loads(self.get(ref['key'])).get('jobs', []): jobs[j['id']] = j
        return jobs

    def body(self, job):
        rc = job.get('receipt') or (job.get('result') or {}).get('receipt') or {}
        b = self.get((rc.get('object') or {}).get('key'))
        if sha(b) != rc.get('sha256'): raise ValueError('sha256 mismatch')
        return b


def fetch_case(r2, row, cases):
    """The pair's two previews, two settings XMPs and DNG colour tags -> cases/<variant_id>/; None if unavailable."""
    sys.path.insert(0, str(HERE.parent / 'corpus_pass'))
    from pass_core import dng_tags_from_bytes
    d = cases / row['variant_id']
    if all((d / f).exists() for f in CASE_FILES): return d
    jobs = r2.jobs(row['family_id'])
    if not jobs: return None
    for mj in (j for j in jobs.values() if j.get('type') == 'manifest'):
        v = ((mj.get('result') or {}).get('variant')) or {}
        if v.get('id') != row['variant_id']: continue
        roles = v.get('required_roles') or {}
        after = 'preview_after' if 'preview_after' in roles else next((k for k in roles if k.startswith('preview_after') and 'settings' not in k), None)
        if not after or not all(k in roles for k in ('preview_before', 'preview_before_settings', 'preview_after_settings')): return None
        got = {'preview_before.jpg': r2.body(jobs[roles['preview_before'][0]]), 'preview_after.jpg': r2.body(jobs[roles[after][0]]),
               'preview_before_settings.xmp': r2.body(jobs[roles['preview_before_settings'][0]]),
               'preview_after_settings.xmp': r2.body(jobs[roles['preview_after_settings'][0]])}
        px = [j for j in jobs.values() if j.get('type') == 'component' and j.get('state') == 'done' and (j.get('payload') or {}).get('role') == 'proxy_dng']
        if not px: return None
        px.sort(key=lambda j: (j['payload'].get('variant_kind') != 'creator'))
        key = ((px[0].get('receipt') or (px[0].get('result') or {}).get('receipt') or {}).get('object') or {}).get('key')
        tags = dng_tags_from_bytes(r2.get(key, (0, 262144)), lambda o, s: r2.get(key, (o, s)))
        got['dng_tags.json'] = json.dumps(tags).encode()
        d.mkdir(parents=True, exist_ok=True)
        for name, data in got.items():
            tmp = d / (name + '.part'); tmp.write_bytes(data); tmp.replace(d / name)
        return d
    return None


def case(work, r):
    """Files of a selected pair, checked against the hashes recorded at selection when present."""
    d = work / 'cases' / r['variant']
    f = {'before_jpg': (d / 'preview_before.jpg').read_bytes(), 'after_jpg': (d / 'preview_after.jpg').read_bytes(),
         'before_xmp': (d / 'preview_before_settings.xmp').read_bytes(), 'after_xmp': (d / 'preview_after_settings.xmp').read_bytes(),
         'tags': json.loads((d / 'dng_tags.json').read_text())}
    if 'before_sha256' in r and (sha(f['before_jpg']) != r['before_sha256'] or sha(f['after_jpg']) != r['final_sha256']):
        sys.exit(f"STOP: case files changed for {r['variant']}")
    return f


def translated(f):
    from dng_wb import CameraProfile
    from translate import translate
    return translate(f['after_xmp'], f['before_xmp'], CameraProfile(f['tags']))


# ---------------------------------------------------------------- select
def evaluate_pair(f, models, block, refusal_is_outcome=False):
    """Eligibility of a fetched pair. With refusal_is_outcome the renderer under test does not choose its own test
    pairs: only local adjustments (out of this check's scope) exclude; what today's renderer refuses is recorded."""
    from PIL import Image
    try:
        t = translated(f)
    except Exception:
        return None, 'translate error'
    bad = [n for n in t['notes'] if n.startswith(block)]
    if bad: return None, f'translator note: {bad[0]}'
    sb = rr.flat(rr.recipe_from_xmp_text(f['before_xmp']))
    if [st.name for st in rr.STAGES if st.name not in NEUTRAL_OK and st.active(sb)]: return None, 'before state not neutral'
    recipe = rr.recipe_from_translation(t); _, run, problems, warns = rr.plan(recipe, models); extra = {}
    if refusal_is_outcome:
        _, run, structural, _ = rr.plan(recipe, models, check_ready=False)
        local = [p for p in structural if p.split(' ', 1)[0] in rr.LOCAL_ELEMENTS]
        if local: return None, 'local adjustment: ' + category(local[0])
        if not run and not structural: return None, 'no edit'
        extra = {'renderer_problems_at_selection': problems}
    else:
        if problems: return None, 'renderer: ' + category(problems[0])
        if not run: return None, 'no active stage'
    if Image.open(io.BytesIO(f['before_jpg'])).size != Image.open(io.BytesIO(f['after_jpg'])).size: return None, 'framing differs'
    origin = 'jpeg' if t['canonical'].get('source_domain') == 'rendered_proxy' else 'raw'
    return {'origin': origin, 'stages': [st.name for st in run], 'warnings': warns, 'notes': t['notes'], 'lr_jpeg_xmp_sha256': sha(t['lr_jpeg_xmp']),
            'before_sha256': sha(f['before_jpg']), 'final_sha256': sha(f['after_jpg']), **extra}, None


def stratum(r):
    return 'jpeg' if r.get('source_domain') == 'rendered_proxy' else 'raw'


def select(work, n=None, models_cfg=None):
    """n: pairs per stratum (int for both, or {'raw': .., 'jpeg': ..}); default the protocol's n_per_stratum."""
    out = work / 'selection.json'
    if out.exists(): sys.exit(f'STOP: {out} exists; the selection is frozen')
    want = dict(N) if n is None else ({'raw': n, 'jpeg': n} if isinstance(n, int) else dict(n))
    models = rr.Models(models_cfg); block = blocking_notes(); trained = trained_ids(SSD / 'jobs', FIT_ID_SOURCES, SSD)
    frozen = frozen_families(EXCLUDE)
    rows = [json.loads(l) for l in open(SSD / 'corpus_pass' / 'pairs_v4.jsonl')]
    banned = {r['family_id'] for r in rows if r['family_id'] in trained or r.get('asset_id') in trained}
    counts, by_fam = Counter(), {}
    for r in rows:
        why = (f"family in frozen selection {frozen[r['family_id']]}" if r['family_id'] in frozen else
               'family used in earlier fits' if r['family_id'] in banned else prefilter(r) or
               (f"{stratum(r)} stratum size 0" if not want.get(stratum(r)) else None))
        if why: counts['row: ' + why] += 1
        else: by_fam.setdefault(r['family_id'], []).append(r)
    from concurrent.futures import ThreadPoolExecutor
    r2 = R2(); picked = {'raw': [], 'jpeg': []}; cases = work / 'cases'; cases.mkdir(parents=True, exist_ok=True)
    full = lambda k=None: all(len(picked[s]) >= want.get(s, 0) for s in picked) if k is None else len(picked[k]) >= want.get(k, 0)
    order = [min(by_fam[f], key=lambda x: sha(f"{TAG}|{x['variant_id']}")) for f in sorted(by_fam, key=lambda x: sha(f'{TAG}|{x}'))]
    def fetch(row):                                  # downloads run 16 ahead; evaluation stays in protocol order
        try: return fetch_case(r2, row, cases), None
        except RuntimeError: raise
        except Exception as e: return None, f'fetch error {type(e).__name__}'
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(order), 16):
            if full(): break
            chunk = [r for r in order[i:i + 16] if not full(stratum(r))]
            counts['pair: stratum already full'] += len(order[i:i + 16]) - len(chunk)
            for row, (d, err) in zip(chunk, ex.map(fetch, chunk)):
                if full() or full(stratum(row)):
                    counts['pair: stratum already full'] += 1; d and shutil.rmtree(d, ignore_errors=True); continue
                if d is None: counts['pair: ' + (err or 'missing R2 files')] += 1; continue
                r = {'variant': row['variant_id'], 'asset': row.get('asset_id'), 'family': row['family_id'], 'variant_kind': row.get('variant_kind')}
                res, why = evaluate_pair(case(work, r), models, block, REFUSAL_IS_OUTCOME)
                if not why and full(res['origin']): why = f"stratum {res['origin']} already full"
                if why: counts['pair: ' + why] += 1; shutil.rmtree(d, ignore_errors=True); continue
                r.update(res); picked[r['origin']].append(r); counts[f"selected {r['origin']}"] += 1
                print(f"selected {r['origin']}: {len(picked['raw'])}/{want.get('raw', 0)} raw, {len(picked['jpeg'])}/{want.get('jpeg', 0)} jpeg", flush=True)
    sel = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'tag': TAG, 'protocol': PROTOCOL.name,
           'n_per_stratum': want, 'excluded_ids_from_fits': len(trained), 'code': code_hashes(models),
           'r2_requests': {'list': r2.n_list, 'get': r2.n_get}, 'counts': dict(counts.most_common()), 'pairs': picked['raw'] + picked['jpeg']}
    out.write_text(json.dumps(sel, indent=1))
    print(json.dumps({'raw': len(picked['raw']), 'jpeg': len(picked['jpeg'])}), '\nreasons:')
    for k, v in counts.most_common(): print(f'  {v:5d}  {k}')
    print(f'R2 requests: {r2.n_list} list, {r2.n_get} get; case files: {sum(p.stat().st_size for p in cases.rglob("*") if p.is_file()) / 2**20:.0f} MiB')
    if not full(): print(f'NOTE: a stratum has fewer eligible pairs than {want}; the check runs on what exists')


def load_sel(work):
    p = work / 'selection.json'
    if not p.exists(): sys.exit(f'STOP: run select first ({p})')
    return json.loads(p.read_text())


def receipts(work=None):
    p = SSD / 'out' / (Path(MANIFEST).stem + '_receipts.json')
    if not p.exists() and work is not None: p = Path(work) / 'lightroom' / p.name
    return json.loads(p.read_text()) if p.exists() else {}


def lr_output(work, rc, job):
    """Path of Lightroom's export for a job: the receipt's own path on the Lightroom Mac, else the copy in
    WORK/lightroom/ (a machine that only received the files); sha256-checked against the receipt."""
    if job not in rc: return None
    p = Path(rc[job]['output'])
    if not p.exists(): p = Path(work) / 'lightroom' / p.name
    if not p.exists(): return None
    if rc[job].get('sha256') and sha(p.read_bytes()) != rc[job]['sha256']: sys.exit(f'STOP: Lightroom export changed for {job}')
    return str(p)


def refused(od, pid):
    p = od / f'{pid}.json'
    return p.exists() and 'refused' in json.loads(p.read_text())


# ---------------------------------------------------------------- jobs
def jobs(work, jd, min_free_gib):
    from common import jpeg_packet
    sel = load_sel(work); jd.mkdir(parents=True, exist_ok=True); items = []
    for r in sel['pairs']:
        f = case(work, r); t = translated(f)
        if sha(t['lr_jpeg_xmp']) != r['lr_jpeg_xmp_sha256']: sys.exit(f"STOP: translation changed since selection for {r['variant']}")
        data, _, mode = jpeg_packet(f['before_jpg'], t['lr_jpeg_xmp']); items.append((r, data, mode))
    need = int(sum(len(d) for _, d, _ in items) * 2.2)          # job file + export, with margin
    for p in (jd, Path.home()):
        free = shutil.disk_usage(p).free
        print(f'free near {p}: {free / 2**30:.2f} GiB; this batch needs about {need / 2**20:.0f} MiB')
        if free - need < min_free_gib * 2**30: sys.exit(f'STOP: would leave under {min_free_gib} GiB near {p} (the bridge refuses under 8)')
    man = []
    for r, data, mode in items:
        p = jd / f'{PREFIX}{pair_id(r)}.jpg'
        if p.exists() and p.read_bytes() != data: sys.exit(f'STOP: {p} exists with different bytes')
        if not p.exists(): p.write_bytes(data)
        man.append({'job': p.name, 'path': str(p), 'variant': r['variant'], 'origin': r['origin'], 'xmp_storage': mode})
    mp = SSD / 'jobs' / MANIFEST; text = json.dumps({'jobs': man}, indent=1)
    if mp.exists() and mp.read_text() != text: sys.exit(f'STOP: {mp} exists with different content')
    mp.write_text(text)
    print(f'{len(man)} jobs in {jd}; manifest {mp}')


# ---------------------------------------------------------------- ours
def save_view(im, path, side=1024, fmt='PNG'):
    from PIL import Image, ImageCms
    im = im.copy(); im.thumbnail((side, side), Image.LANCZOS)
    kw = {'quality': 90} if fmt == 'JPEG' else {}
    im.save(path, fmt, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes(), **kw)


def ours(work, models_cfg=None):
    from PIL import Image
    sel = load_sel(work); models = rr.Models(models_cfg); od = work / 'ours'; od.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(sel['pairs'], 1):
        png = od / f'{pair_id(r)}.png'
        if png.exists() or refused(od, pair_id(r)): continue
        f = case(work, r); t = translated(f)
        if sha(t['lr_jpeg_xmp']) != r['lr_jpeg_xmp_sha256']: sys.exit(f"STOP: translation changed since selection for {r['variant']}")
        t0 = time.time()
        try:
            y, rec = rr.render(rr.read_before(f['before_jpg']), rr.recipe_from_translation(t), models)
        except rr.RenderError as e:              # protocol: a refusal is an outcome (scored as no edit), not a crash
            if not REFUSAL_IS_OUTCOME: raise
            (od / f'{pair_id(r)}.json').write_text(json.dumps({'refused': str(e), 'renderer_sha256': rr.file_sha256(rr.__file__)}, indent=1))
            print(f"{i}/{len(sel['pairs'])} {pair_id(r)} REFUSED {str(e).splitlines()[1:2]}", flush=True); continue
        save_view(Image.fromarray(rr.to_u8(y)), png)
        rec.update({'seconds_total': round(time.time() - t0, 1), 'renderer_sha256': rr.file_sha256(rr.__file__)})
        (od / f'{pair_id(r)}.json').write_text(json.dumps(rec, indent=1))
        print(f"{i}/{len(sel['pairs'])} {pair_id(r)} {rec['seconds_total']}s {[s['stage'] for s in rec['stages']]}", flush=True)


# ---------------------------------------------------------------- score
_EXTRA = {}


def extra_metrics():
    """LPIPS and FLIP when installed (protocol: recorded as null otherwise)."""
    if not _EXTRA:
        def safe(fn):
            def call(a, b):
                try: return fn(a, b)
                except Exception: return None
            return call
        try:
            import lpips, torch
            net = lpips.LPIPS(net='alex', version='0.1', verbose=False)
            _EXTRA['lpips'] = safe(lambda a, b: float(net(*(torch.tensor(x.transpose(2, 0, 1)[None] * 2 - 1, dtype=torch.float32) for x in (a, b))).item()))
        except Exception:
            _EXTRA['lpips'] = None
        try:
            import flip_evaluator as fe
            _EXTRA['flip'] = safe(lambda a, b: float(fe.evaluate(b.astype(np.float32), a.astype(np.float32), 'LDR')[1]))
        except Exception:
            _EXTRA['flip'] = None
    return _EXTRA


def at_scale(im):
    from PIL import Image
    im = im.copy(); im.thumbnail((SCALE, SCALE), Image.LANCZOS); return im


def metrics(a, b):
    """a vs b (PIL, already at SCALE): CIEDE2000 mean/p95, mean delta b*, optional LPIPS/FLIP."""
    from PIL import Image
    from skimage.color import rgb2lab, deltaE_ciede2000
    if a.size != b.size: a = a.resize(b.size, Image.LANCZOS)
    A, B = np.asarray(a, np.float64) / 255, np.asarray(b, np.float64) / 255; la, lb = rgb2lab(A), rgb2lab(B); de = deltaE_ciede2000(la, lb)
    out = {'dE00_mean': round(float(de.mean()), 3), 'dE00_p95': round(float(np.percentile(de, 95)), 3), 'db_mean': round(float((la[..., 2] - lb[..., 2]).mean()), 3)}
    for k, fn in extra_metrics().items():
        v = fn(A, B) if fn else None; out[k] = round(v, 4) if v is not None else None
    return out


def captured(x, before, floor=0.5):
    return None if before < floor else round(1 - x / before, 3)


def boot_ci(d, n=2000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    meds = [np.median(rng.choice(d, len(d))) for _ in range(n)]
    return [round(float(np.percentile(meds, 2.5)), 3), round(float(np.percentile(meds, 97.5)), 3)]


def summarize(rows, band=0.5, jpeg_de=1.0, jpeg_cap=0.8):
    """Outcomes and verdicts of the frozen protocol from per-pair rows (thresholds: protocol PLACEHOLDERs)."""
    med = lambda v: round(float(np.median(v)), 3) if len(v) else None
    out = {}
    for stratum in ('raw', 'jpeg'):
        R = [r for r in rows if r['origin'] == stratum and r.get('lightroom_jpeg_path') and r.get('ours')]
        if not R: continue
        de = lambda k: [r[k]['dE00_mean'] for r in R]
        d = [r['ours']['dE00_mean'] - r['lightroom_jpeg_path']['dE00_mean'] for r in R]
        cap = lambda k: [c for c in (captured(r[k]['dE00_mean'], r['before']['dE00_mean']) for r in R) if c is not None]
        out[stratum] = {'n': len(R), 'median_dE00': {'before': med(de('before')), 'lightroom_jpeg_path': med(de('lightroom_jpeg_path')), 'ours': med(de('ours'))},
                        'mean_dE00': {k: round(float(np.mean(de(k))), 3) for k in ('before', 'lightroom_jpeg_path', 'ours')},
                        'median_edit_captured': {'lightroom_jpeg_path': med(cap('lightroom_jpeg_path')), 'ours': med(cap('ours'))},
                        'ours_minus_lightroom': {'median': med(d), 'ci95': boot_ci(d), 'ours_closer': int(sum(x < 0 for x in d))}}
        vl = [r['ours_vs_lightroom']['dE00_mean'] for r in R if r.get('ours_vs_lightroom')]
        if vl: out[stratum]['median_dE00_ours_vs_lightroom'] = med(vl)
        if any('ours_refused' in r for r in R):             # refusal-as-outcome protocols: refused pairs scored as the before
            C = [r for r in R if not r.get('ours_refused')]; dc = [r['ours']['dE00_mean'] - r['lightroom_jpeg_path']['dE00_mean'] for r in C]
            out[stratum]['coverage'] = {'rendered': len(C), 'refused': len(R) - len(C)}
            out[stratum]['rendered_only'] = {'median_dE00_ours': med([r['ours']['dE00_mean'] for r in C]), 'ours_minus_lightroom_median': med(dc),
                                             'ci95': boot_ci(dc) if dc else None}
    if 'raw' in out:
        m = out['raw']['ours_minus_lightroom']['median']
        out['stacked_verdict'] = 'better' if m < -band else 'same' if abs(m) <= band else 'worse'
    if 'jpeg' in out:
        j = out['jpeg']; ok = j['median_dE00']['lightroom_jpeg_path'] <= jpeg_de and (j['median_edit_captured']['lightroom_jpeg_path'] or 0) >= jpeg_cap
        out['jpeg_only_verdict'] = 'Lightroom JPEG path reproduces JPEG-origin finals' if ok else 'does not reproduce'
    out['thresholds'] = {'stacked_band_dE00': band, 'jpeg_dE00': jpeg_de, 'jpeg_captured': jpeg_cap, 'status': 'PLACEHOLDER (protocol)'}
    return out


def score(work, models_cfg=None):
    from xtools_data import open_rgb
    sel = load_sel(work); rc = receipts(work)
    models = rr.Models(models_cfg); now = code_hashes(models); changed = [k for k, v in now.items() if sel['code'].get(k) != v]
    rows = []
    for r in sel['pairs']:
        f = case(work, r); job = f'{PREFIX}{pair_id(r)}.jpg'; png = work / 'ours' / f'{pair_id(r)}.png'
        final = at_scale(open_rgb(f['after_jpg'])); row = {k: r[k] for k in ('variant', 'family', 'origin', 'stages', 'warnings')}
        row['before'] = metrics(at_scale(open_rgb(f['before_jpg'])), final)
        lp = lr_output(work, rc, job); lr = at_scale(open_rgb(lp)) if lp else None
        ou = at_scale(open_rgb(str(png))) if png.exists() else None
        if REFUSAL_IS_OUTCOME:
            row['ours_refused'] = ou is None and refused(work / 'ours', pair_id(r))
            if row['ours_refused']: ou = at_scale(open_rgb(f['before_jpg']))
        row['lightroom_jpeg_path'] = metrics(lr, final) if lr else None
        row['ours'] = metrics(ou, final) if ou else None
        row['ours_vs_lightroom'] = metrics(ou, lr) if lr and ou else None
        rows.append(row)
    res = {'scored_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'tag': TAG, 'code': now, 'code_changed_since_selection': changed,
           'missing': {'lightroom': sum(r['lightroom_jpeg_path'] is None for r in rows), 'ours': sum(r['ours'] is None for r in rows)},
           'summary': summarize(rows), 'rows': rows}
    (work / 'scores.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('code_changed_since_selection', 'missing', 'summary')}, indent=1))


# ---------------------------------------------------------------- ablation (diagnostic)
def ablate(work, origins=('raw',), models_cfg=None):
    from xtools_data import open_rgb
    from PIL import Image
    sel = load_sel(work); models = rr.Models(models_cfg); res = {}
    for r in [p for p in sel['pairs'] if p['origin'] in origins]:
        f = case(work, r); recipe = rr.recipe_from_translation(translated(f)); before = rr.read_before(f['before_jpg'])
        final = at_scale(open_rgb(f['after_jpg'])); full, _ = rr.render(before, recipe, models)
        base = metrics(at_scale(Image.fromarray(rr.to_u8(full))), final)['dE00_mean']; res[pair_id(r)] = {'all': base}
        for k in r['stages']:
            y, _ = rr.render(before, recipe, models, only=set(r['stages']) - {k})
            res[pair_id(r)][k] = round(metrics(at_scale(Image.fromarray(rr.to_u8(y))), final)['dE00_mean'] - base, 3)
        print(pair_id(r), res[pair_id(r)], flush=True)
    per = {}
    for v in res.values():
        for k, x in v.items():
            if k != 'all': per.setdefault(k, []).append(x)
    summ = {k: {'pairs': len(x), 'median_change_when_removed': round(float(np.median(x)), 3), 'removal_helps': int(sum(d < 0 for d in x))} for k, x in per.items()}
    (work / 'ablation.json').write_text(json.dumps({'per_stage': summ, 'pairs': res}, indent=1))
    print('stage: median change in dE00 to the final when the stage is removed (negative = the stage hurts)')
    for k, s in sorted(summ.items(), key=lambda kv: kv[1]['median_change_when_removed']):
        print(f"  {k:12s} {s['median_change_when_removed']:+.3f}  removal helps on {s['removal_helps']}/{s['pairs']}")


# ---------------------------------------------------------------- comparison page
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Whole-recipe comparison</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e3e1dc;--good:#1f7a4d;--bad:#b3261e;--accent:#2f5bd3}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--card:#1d1d20;--ink:#ececef;--mute:#9a9aa2;--line:#2c2c31;--good:#5fc792;--bad:#ff8a80;--accent:#8fb0ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{padding:20px 16px 8px;max-width:1500px;margin:auto}h1{font-size:20px;margin:0 0 4px}p.sub{color:var(--mute);margin:0 0 12px}
.sum{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:12px}.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;min-width:240px}
.stat b{font-size:13px}.stat table{border-collapse:collapse;margin-top:4px}.stat td{padding:1px 10px 1px 0;color:var(--mute)}.stat td.v{color:var(--ink);font-variant-numeric:tabular-nums}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:8px 0}.controls label{color:var(--mute)}select,button{font:inherit;padding:5px 9px;border-radius:7px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
main{max-width:1500px;margin:auto;padding:0 16px 40px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;margin:12px 0}
.head{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline;margin-bottom:8px}.id{font-weight:600}.tag{color:var(--mute)}.gap.good{color:var(--good)}.gap.bad{color:var(--bad)}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}@media (max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
figure{margin:0}figure img{width:100%;height:auto;display:block;border-radius:6px;background:var(--line);cursor:zoom-in}
figcaption{font-size:12px;color:var(--mute);margin-top:4px;display:flex;justify-content:space-between;gap:6px}figcaption span.v{color:var(--ink);font-variant-numeric:tabular-nums}
figure.flick img{outline:2px solid var(--accent);outline-offset:-2px}.stages{color:var(--mute);font-size:12px}
.lb{position:fixed;inset:0;background:rgba(0,0,0,.88);display:none;align-items:center;justify-content:center;z-index:9}.lb img{max-width:96vw;max-height:92vh}.lb.on{display:flex}
.lb .cap{position:fixed;bottom:12px;left:0;right:0;text-align:center;color:#ddd;font-size:13px}
</style></head><body>
<header><h1>Whole-recipe comparison</h1>
<p class="sub">Before preview, human final, Lightroom's JPEG path, and our renderer, on the frozen pairs of whole_recipe_protocol.json. ΔE00 is the mean CIEDE2000 to the human final at 512 px. Hold <b>space</b> over a card (or press <b>A/B</b>) to flick ours against the human final; click an image to enlarge, then use ← → to step through the four.</p>
<div class="sum" id="sum"></div>
<div class="controls"><label>Pairs <select id="f"><option value="all">all</option><option value="raw">raw-origin (stacked test)</option><option value="jpeg">JPEG-origin (JPEG-only test)</option></select></label>
<label>Sort <select id="s"><option value="gap">ours worst vs Lightroom first</option><option value="ours">ours ΔE00, worst first</option><option value="lr">Lightroom ΔE00, worst first</option><option value="edit">biggest edit first</option></select></label></div></header>
<main id="m"></main><div class="lb" id="lb"><img id="lbi" alt=""><div class="cap" id="lbc"></div></div>
<script>
const D=__DATA__;const S=__SUMMARY__;
const f2=x=>x==null?'–':x.toFixed(2);
function sum(){const el=document.getElementById('sum');const lab={raw:'Raw-origin · stacked test',jpeg:'JPEG-origin · JPEG-only test'};
 for(const k of ['raw','jpeg']){const s=S[k];if(!s)continue;const v=k==='raw'?S.stacked_verdict:S.jpeg_only_verdict;
 el.insertAdjacentHTML('beforeend',`<div class="stat"><b>${lab[k]}</b> (n=${s.n})<table>
 <tr><td>median ΔE00 before</td><td class="v">${f2(s.median_dE00.before)}</td></tr>
 <tr><td>median ΔE00 Lightroom</td><td class="v">${f2(s.median_dE00.lightroom_jpeg_path)}</td></tr>
 <tr><td>median ΔE00 ours</td><td class="v">${f2(s.median_dE00.ours)}</td></tr>
 <tr><td>ours − Lightroom (95% CI)</td><td class="v">${f2(s.ours_minus_lightroom.median)} (${f2(s.ours_minus_lightroom.ci95[0])}, ${f2(s.ours_minus_lightroom.ci95[1])})</td></tr>
 <tr><td>ours closer</td><td class="v">${s.ours_minus_lightroom.ours_closer}/${s.n}</td></tr>
 <tr><td>verdict</td><td class="v">${v||'–'}</td></tr></table></div>`)}}
function card(r){const g=r.gap;const cls=g==null?'':(g<0?'good':'bad');
 const fig=(k,t,de)=>`<figure data-k="${k}"><img loading="lazy" src="img/${r.id}_${k}.jpg" alt="${t}" data-t="${t}"><figcaption><span>${t}</span>${de==null?'':`<span>ΔE00 <span class="v">${f2(de)}</span></span>`}</figcaption></figure>`;
 return `<section class="card" data-o="${r.origin}" tabindex="0"><div class="head"><span class="id">${r.id}</span><span class="tag">${r.origin==='raw'?'raw-origin':'JPEG-origin'}</span>
 <span class="gap ${cls}">ours − Lightroom ${g==null?'–':(g>0?'+':'')+g.toFixed(2)} ΔE00</span><button class="ab">A/B</button></div>
 <div class="grid">${fig('before','Original (before)',r.before)}${fig('final','Human final',null)}${fig('lr','Lightroom JPEG path',r.lr)}${fig('ours','Ours',r.ours)}</div>
 <div class="stages">stages: ${r.stages.join(', ')}${r.warnings.length?' · '+r.warnings.join('; '):''}</div></section>`}
function draw(){const f=document.getElementById('f').value,s=document.getElementById('s').value;
 const key={gap:r=>-(r.gap??-1e9),ours:r=>-(r.ours??-1e9),lr:r=>-(r.lr??-1e9),edit:r=>-(r.before??0)}[s];
 const rows=D.filter(r=>f==='all'||r.origin===f).sort((a,b)=>key(a)-key(b));
 document.getElementById('m').innerHTML=rows.map(card).join('')||'<p>No pairs.</p>';}
function flick(sec,on){const o=sec.querySelector('figure[data-k="ours"]');const im=o.querySelector('img');const id=sec.querySelector('.id').textContent;
 im.src=`img/${id}_${on?'final':'ours'}.jpg`;o.classList.toggle('flick',on);const sp=o.querySelectorAll('figcaption > span');
 sp[0].textContent=on?'Human final (flicked)':'Ours';if(sp[1])sp[1].style.visibility=on?'hidden':'visible';}
let lbList=[],lbI=0;function lbShow(){const im=lbList[lbI];document.getElementById('lbi').src=im.src;document.getElementById('lbc').textContent=im.dataset.t;}
document.addEventListener('click',e=>{if(e.target.classList.contains('ab')){const sec=e.target.closest('.card');flick(sec,!sec.querySelector('.flick'));return}
 const img=e.target.closest('figure img');if(img){lbList=[...img.closest('.grid').querySelectorAll('img')];lbI=lbList.indexOf(img);lbShow();document.getElementById('lb').classList.add('on');return}
 if(e.target.closest('#lb'))document.getElementById('lb').classList.remove('on')});
document.addEventListener('keydown',e=>{const lb=document.getElementById('lb');if(lb.classList.contains('on')){if(e.key==='ArrowRight'){lbI=(lbI+1)%lbList.length;lbShow()}
 else if(e.key==='ArrowLeft'){lbI=(lbI+lbList.length-1)%lbList.length;lbShow()}else if(e.key==='Escape')lb.classList.remove('on');return}
 if(e.key===' '){const sec=document.querySelector('.card:hover')||document.activeElement.closest?.('.card');if(sec){e.preventDefault();flick(sec,true)}}});
document.addEventListener('keyup',e=>{if(e.key===' '){document.querySelectorAll('.card .flick').forEach(f=>flick(f.closest('.card'),false))}});
document.getElementById('f').onchange=draw;document.getElementById('s').onchange=draw;sum();draw();
</script></body></html>"""


def page(work, scores=None, images=None):
    """images: optional {pair id: {'before','final','lr','ours': PIL image}} (tests); otherwise read from the case files."""
    scores = scores or json.loads((work / 'scores.json').read_text())
    out = work / 'page'; (out / 'img').mkdir(parents=True, exist_ok=True); data = []
    for r in scores['rows']:
        pid = pair_id(r); ims = (images or {}).get(pid) or _page_images(work, r)
        for k, im in ims.items():
            if im is not None: save_view(im, out / 'img' / f'{pid}_{k}.jpg', fmt='JPEG')
        g = lambda k: r[k]['dE00_mean'] if r.get(k) else None
        data.append({'id': pid, 'origin': r['origin'], 'stages': r['stages'], 'warnings': [html.escape(w) for w in r.get('warnings', [])],
                     'before': g('before'), 'lr': g('lightroom_jpeg_path'), 'ours': g('ours'),
                     'gap': round(g('ours') - g('lightroom_jpeg_path'), 3) if g('ours') is not None and g('lightroom_jpeg_path') is not None else None})
    doc = PAGE.replace('__DATA__', json.dumps(data)).replace('__SUMMARY__', json.dumps(scores.get('summary', {})))
    (out / 'index.html').write_text(doc); print('page:', out / 'index.html')
    return out / 'index.html'


def _page_images(work, r):
    from xtools_data import open_rgb
    f = case(work, r); rc = receipts(work); job = f'{PREFIX}{pair_id(r)}.jpg'; png = work / 'ours' / f'{pair_id(r)}.png'
    lp = lr_output(work, rc, job)
    return {'before': open_rgb(f['before_jpg']), 'final': open_rgb(f['after_jpg']),
            'lr': open_rgb(lp) if lp else None, 'ours': open_rgb(str(png)) if png.exists() else None}


def main(argv):
    if len(argv) < 2: sys.exit(__doc__)
    cmd, args = argv[1], argv[2:]
    opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    configure(opt('--protocol')); mc = opt('--models')
    work = Path(opt('--work') or SSD / 'whole_recipe')
    jd = Path(opt('--jobs-dir') or Path(os.environ.get('XTOOLS_ROOT', os.path.join(os.environ.get('EDITOR_RENDERER_ASSETS', 'assets/renderer'), 'xtools'))) / 'whole_recipe_jobs')
    {'select': lambda: select(work, int(opt('--n')) if opt('--n') else None, mc), 'jobs': lambda: jobs(work, jd, float(opt('--min-free-gib', 8.5))),
     'ours': lambda: ours(work, mc), 'score': lambda: score(work, mc), 'page': lambda: page(work), 'ablate': lambda: ablate(work, models_cfg=mc)}.get(cmd, lambda: sys.exit(__doc__))()


if __name__ == '__main__':
    main(sys.argv)
