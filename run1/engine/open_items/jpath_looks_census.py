"""Creative looks (crs:Look) in JPEG-origin recipes: which occur, at which Amount, on what share of pairs (exploratory).

Source: the SFT manifest's finished chunks (sft_manifest.py on claude/bold-tesla-87e99e; burner
~/lrxm/sft_manifest_20261020/rows/chunk_*.jsonl.gz, with the translated-XMP sidecar xmp/chunk_*.jsonl.gz). A chunk
counts only when its receipt chunks/<chunk>.json exists (the builder writes it after the rows). Rows carry
label.look = {name, amount, inert}; the sidecar holds the full <crs:Look> element (UUID, table digests,
RGBTableAmount), joined by label.lr_jpeg_xmp_sha256.

  jpath_looks_census.py census --root ~/lrxm/sft_manifest_20261020 --out looks_census.json
Streams every finished chunk (gzip, one row at a time). Run niced, one thread, beside the SFT builder.
"""
import gzip, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path


def look_fields(xml):
    """The <crs:Look> element's attributes: Name, UUID, Amount, Cluster, LookTable, RGBTable, RGBTableAmount,
    ConvertToGrayscale, and whether a table is embedded in the recipe (crs:Table_<digest> outside the element)."""
    a = lambda k: (re.search(r'crs:%s="([^"]*)"' % k, xml) or [None, None])[1]
    g = re.search(r'<crs:Group>.*?<rdf:li[^>]*>([^<]*)</rdf:li>', xml, re.S)
    return {'name': a('Name'), 'uuid': a('UUID'), 'amount': float(a('Amount') or 1), 'cluster': a('Cluster'), 'group': g.group(1) if g else None,
            'look_table': a('LookTable'), 'rgb_table': a('RGBTable'), 'rgb_amount': float(a('RGBTableAmount') or 1) if a('RGBTable') else None,
            'grayscale': a('ConvertToGrayscale'), 'supports_mono': a('SupportsMonochrome')}


def _row(r, ch):
    lab, fl = r.get('label') or {}, r.get('flags') or {}; probs = fl.get('renderer_problems') or []
    return {'chunk': ch, 'pair_id': r.get('pair_id'), 'family_id': r.get('family_id'), 'variant_kind': r.get('variant_kind'),
            'look': lab.get('look'), 'xmp_sha256': lab.get('lr_jpeg_xmp_sha256'), 'global_only': (fl.get('global_only')),
            'renderer_ok': fl.get('renderer_ok'), 'problem_heads': sorted({re.split(r'[:(]', p, maxsplit=1)[0].strip() for p in probs}),
            'look_drop': any(d.startswith('look ') for d in fl.get('renderer_drops') or [])}


def signature(xml):
    """What Lightroom renders from a look element: its Parameters (attributes sorted, curve points) and SupportsAmount,
    without the Amount itself and names/copyright text."""
    import hashlib
    p = xml[xml.index('<crs:Parameters'):] if '<crs:Parameters' in xml else ''
    kv = sorted((k, v) for k, v in re.findall(r'crs:(\w+)="([^"]*)"', p) if k not in ('Version', 'ProcessVersion', 'CompatibleVersion')); pts = re.findall(r'<crs:(ToneCurve\w*)>(.*?)</crs:', p, re.S)
    sa = re.search(r'crs:SupportsAmount="(\w+)"', xml)
    s = json.dumps([kv, [(n, re.findall(r'(\d+), (\d+)', b)) for n, b in pts], sa.group(1) if sa else None])
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def census(root, out, manifest=None):
    """manifest: the finished compact manifest (sft_manifest.jsonl.gz, all chunks); without it, the finished chunks' rows."""
    root = Path(root).expanduser(); done = sorted(p.stem for p in (root / 'chunks').glob('chunk_*.json'))
    rows, want = [], {}
    if manifest:
        with gzip.open(Path(manifest).expanduser(), 'rt') as fh:
            for line in fh: rows.append(_row(json.loads(line), 'manifest'))
        print(len(rows), 'manifest rows', flush=True)
    else:
        for ch in done:
            with gzip.open(root / 'rows' / f'{ch}.jsonl.gz', 'rt') as fh:
                for line in fh: rows.append(_row(json.loads(line), ch))
            print(ch, len(rows), 'rows', flush=True)
    for r in rows:
        if r['look']: want[r['xmp_sha256']] = None
    for ch in done:
        with gzip.open(root / 'xmp' / f'{ch}.jsonl.gz', 'rt') as fh:
            for line in fh:
                m = re.match(r'\{"sha256": "([0-9a-f]{64})"', line)
                if m and m.group(1) not in want: continue          # skip parsing rows without a look
                r = json.loads(line)
                if r['sha256'] not in want: continue
                x = r['lr_jpeg_xmp']; m = re.search(r'<crs:Look>.*?</crs:Look>', x, re.S)
                f = look_fields(m.group(0)) if m else None
                if f: f['embedded_tables'] = sorted(set(re.findall(r'crs:Table_([0-9A-F]{32})=', x)))
                want[r['sha256']] = {'fields': f, 'xml': m.group(0) if m else None, 'sig': signature(m.group(0)) if m else None}
    for r in rows:
        if r['look']: r['look_full'] = (want.get(r['xmp_sha256']) or {}).get('fields'); r['look_sig'] = (want.get(r['xmp_sha256']) or {}).get('sig')
    # Lightroom applies what the XMP's <crs:Parameters> holds (a batch job whose look element had lost its table digests
    # rendered as no look), so one UUID can mean different looks: count each UUID's Parameters variants and keep the
    # XML of its most common variant.
    var = defaultdict(Counter); xml_of = {}
    for v in want.values():
        if v and v['fields']: var[v['fields']['uuid']][v['sig']] += 0; xml_of.setdefault(v['sig'], v['xml'])
    for r in rows:
        if r.get('look_full'): var[r['look_full']['uuid']][r['look_sig']] += 1
    xml_by_uuid = {u: xml_of[c.most_common(1)[0][0]] for u, c in var.items()}
    variants = {u: {'n_variants': len(c), 'counts': sorted(c.values(), reverse=True)} for u, c in var.items() if len(c) > 1}
    for r in rows:
        if r.get('look_full'): r['look_main_variant'] = r['look_sig'] == var[r['look_full']['uuid']].most_common(1)[0][0]
    Path(out).write_text(json.dumps(summarise(rows, done if not manifest else ['manifest']) | {'look_xml_by_uuid': xml_by_uuid, 'uuid_variants': variants,
                                    'manifest': str(manifest) if manifest else None}, indent=1))
    Path(out).with_suffix('.rows.json').write_text(json.dumps(rows))
    print('->', out)


def summarise(rows, done):
    n = len(rows); lr = [r for r in rows if r['look']]; act = [r for r in lr if not r['look'].get('inert')]
    by = defaultdict(list)
    for r in lr: by[r['look']['name']].append(r)
    names = sorted(by, key=lambda k: -len(by[k])); cum = 0; table = []
    for k in names:
        v = by[k]; f = next((r['look_full'] for r in v if r.get('look_full')), {}) or {}
        cum += len(v) if not v[0]['look'].get('inert') else 0
        am = Counter(round(float(r['look']['amount']), 2) for r in v)
        table.append({'name': k, 'pairs': len(v), 'share_of_all_pairs': round(len(v) / n, 5), 'share_of_look_pairs': round(len(v) / len(lr), 4),
                      'inert_in_manifest': bool(v[0]['look'].get('inert')), 'global_only_pairs': sum(1 for r in v if r['global_only']),
                      'amounts': {f'{a:g}': c for a, c in sorted(am.items())}, 'uuid': f.get('uuid'), 'group': f.get('group'), 'cluster': f.get('cluster'),
                      'rgb_table': f.get('rgb_table'), 'look_table': f.get('look_table'), 'rgb_amount': f.get('rgb_amount'),
                      'grayscale': f.get('grayscale'), 'embedded_tables': bool(f.get('embedded_tables')),
                      'uuids_seen': sorted({(r.get('look_full') or {}).get('uuid') for r in v} - {None}),
                      'pairs_not_main_variant': sum(1 for r in v if r.get('look_main_variant') is False)})
    amt = Counter(round(float(r['look']['amount']), 2) for r in act)
    return {'what': 'creative looks in JPEG-origin SFT manifest rows (exploratory census)', 'chunks': done, 'pairs': n,
            'pairs_with_look_element': len(lr), 'pairs_with_noninert_look': len(act),
            'global_only_pairs': sum(1 for r in rows if r['global_only']),
            'global_only_with_noninert_look': sum(1 for r in act if r['global_only']),
            'amounts_noninert': {f'{a:g}': c for a, c in sorted(amt.items())}, 'looks': table}


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['census']: census(a[a.index('--root') + 1], a[a.index('--out') + 1], a[a.index('--manifest') + 1] if '--manifest' in a else None)
    else: sys.exit(__doc__)
