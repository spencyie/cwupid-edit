"""Verify frozen native engineering sources before either image is decoded."""
import json,hashlib
from pathlib import Path
from action_units_v2 import digest
from training_scope import native_has_heal_remove,exclusion_reason,POLICY


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def registry(selection_path,expected_sha256):
    path=Path(selection_path)
    if sha_file(path)!=expected_sha256:raise ValueError('frozen selection bytes differ')
    selection=read(path)
    if selection.get('cohort')!='engineering' or selection.get('confirmation_pixels_locked') is not True:raise ValueError('only frozen engineering image staging is authorized here')
    rows=selection['rows']
    bound={'schema':'diagnostic-target-fit-source-registry/1','selection_sha256':expected_sha256,
        'frame_counts_sha256':selection['frame_counts_sha256'],'cohort':'engineering',
        'training_admission':'not established by diagnostic fitting',
        'sources':[{key:row.get(key) for key in ['pair_id','family_id','grp','asset_id','status','stratum','source_projection_sha256','metadata_receipt_sha256','native_settings_inventory_sha256','scope_policy','native_scope_revision','expected_images','native_translation_status','translation_pending','error','geometry_and_capability_flags']} for row in rows]}
    return selection,bound


def _safe(root,name):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('source artifact escapes its frozen folder')
    return path


def verify(assigned,root_override=None):
    if assigned.get('status')!='native_source_verified':raise ValueError('native source qualification pending: '+str(assigned.get('status')))
    root=Path(assigned['path'] if root_override is None else root_override);receipt=read(root/'staging_receipt.json')
    if sha_file(root/'metadata_receipt.json')!=assigned['metadata_receipt_sha256']:raise ValueError('frozen native metadata receipt differs')
    for filename,expected in assigned['metadata_files'].items():
        if receipt['files'].get(filename)!=expected:raise ValueError('staged metadata differs from selection: '+filename)
    for filename,expected in receipt['files'].items():
        path=_safe(root,filename)
        if path.stat().st_size!=expected['bytes'] or sha_file(path)!=expected['sha256']:raise ValueError('source artifact bytes differ: '+filename)
    row=read(root/'native_candidate_row.json')
    if row['pair_id']!=assigned['pair_id'] or row['family_id']!=assigned['family_id']:raise ValueError('frozen source identity differs')
    if row['source_domain']!='rendered_proxy' or row['split']!='train':raise ValueError('diagnostic requires JPEG-origin train source')
    if exclusion_reason(row):raise ValueError(exclusion_reason(row))
    source=read(root/'source_binding.json');inventory=source['native_settings_inventory']
    if row['source_build']['scope_policy']!=POLICY or digest(inventory)!=row['source_build']['native_settings_inventory_sha256'] or digest(inventory)!=assigned['native_settings_inventory_sha256']:raise ValueError('full-native inventory binding differs')
    verified=set()
    for resource in inventory['native_xml_resources']:
        obj=resource['object'];path=root/'native_xml'/f"{obj['sha256']}.xmp"
        if sha_file(path)!=obj['sha256'] or path.stat().st_size!=obj['bytes']:raise ValueError('native XML bytes differ')
        if native_has_heal_remove(path.read_bytes()):raise ValueError('entire source excluded by owner scope')
        verified.add(obj['sha256'])
    if not verified or verified!=set(row['source_build']['all_native_xml_sha256_verified']):raise ValueError('full retained native XML set differs')
    for role,filename in [('before_jpg','before.jpg'),('final_jpg','final.jpg')]:
        obj=assigned['expected_images'][role]
        if sha_file(root/filename)!=obj['sha256'] or (root/filename).stat().st_size!=obj['bytes'] or row['r2'][role]['sha256']!=obj['sha256']:raise ValueError('frozen image object differs')
    for role in ['before_xmp','after_xmp']:
        if row['r2'][role]['sha256'] not in verified:raise ValueError('native before/final XML missing')
    if row['flags'].get('renderer_fit_family') is True:raise ValueError('source overlaps known renderer fits')
    return row,source,receipt
