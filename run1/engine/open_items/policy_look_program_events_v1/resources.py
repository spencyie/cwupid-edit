"""Read-only authenticated table/XML metadata; never applies or invents LUTs."""
import copy
import hashlib
import html
import io
import json
import math
from pathlib import Path
import zipfile
import numpy as np
from action_units_v2 import digest
from .events import LookHeld


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory_looks(directory,census_paths,*,max_table_bytes):
    if (type(census_paths) is not tuple or not census_paths or type(max_table_bytes) is not int or max_table_bytes<=0):
        raise LookHeld('explicit census sources and positive table-read bound required')
    directory=Path(directory);manifest=directory/'looks_manifest.json';tables=directory/'looks.npz'
    paths=(manifest,tables,*tuple(Path(p) for p in census_paths),
        *tuple(Path(__file__).parent.parent/name for name in ('jpath_looks.py','jpath_looks_census.py','policy_renderer_v3.py')))
    missing=[str(p) for p in paths if not p.is_file()]
    body={'schema':'look-resource-metadata-inventory/1','directory':str(directory),
        'census_paths':[str(p) for p in census_paths],'max_table_bytes':max_table_bytes,
        'source_files':{},'catalog':{},'holds':[], 'no_lut_application_or_pixels':True,
        'renderer_or_profile_qualification':False}
    if missing:
        body['holds']=[{'reason':'missing_resource_files','paths':missing}]
    elif tables.stat().st_size>max_table_bytes:
        body['holds']=[{'reason':'table_read_bound_exceeded','bytes':tables.stat().st_size}]
    else:
        body['source_files']={str(p):_sha(p) for p in paths}
        meta=json.loads(manifest.read_bytes())
        if meta.get('sha256')!=body['source_files'][str(tables)]:
            body['holds']=[{'reason':'tables_hash_differs_from_manifest'}]
        else:
            from jpath_looks_census import signature
            xmls={}
            for path in census_paths:
                for uuid,xml in json.loads(Path(path).read_bytes()).get('look_xml_by_uuid',{}).items():xmls.setdefault(uuid,xml)
            # Load only key strings; read the LUT array header, not its values.
            with zipfile.ZipFile(tables) as archive:
                if set(archive.namelist())!={'keys.npy','deltas.npy'} or archive.getinfo('keys.npy').file_size>max_table_bytes:
                    raise LookHeld('exact bounded registered look table members required')
                keys=np.load(io.BytesIO(archive.read('keys.npy')),allow_pickle=False)
                with archive.open('deltas.npy') as stream:
                    version=np.lib.format.read_magic(stream)
                    if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
                    elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
                    else:raise LookHeld('declared numeric LUT header version unsupported')
                    header_bytes=stream.tell()
                delta_file_bytes=archive.getinfo('deltas.npy').file_size
            if (keys.ndim!=1 or keys.dtype.kind!='U' or len(set(map(str,keys)))!=len(keys)
                    or meta.get('grid')!=25 or tuple(shape)!=(len(keys),25,25,25,3)
                    or dtype!=np.dtype('float32') or fortran
                    or delta_file_bytes!=header_bytes+math.prod(shape)*dtype.itemsize):
                raise LookHeld('complete native LUT key/header metadata differs')
            levels={}
            for key in map(str,keys):
                uuid,amount=key.split(':');amount=float(amount)
                if uuid not in meta['looks'] or not math.isfinite(amount):raise LookHeld('table key has no registered finite look')
                levels.setdefault(uuid,set()).add(amount)
            for uuid,info in meta['looks'].items():
                xml=xmls.get(uuid);name=html.unescape(info['name']);amounts=sorted({0.0}|levels.get(uuid,set()))
                if name in body['catalog']:raise LookHeld('duplicate native decoded look name')
                if not xml or (info.get('signature') and signature(xml)!=info['signature']):
                    body['holds'].append({'name':name,'reason':'missing_or_signature_mismatched_XML'});continue
                if len(amounts)<2:
                    body['holds'].append({'name':name,'reason':'missing_nonzero_table_levels'});continue
                body['catalog'][name]={'name':name,'raw_name':info['name'],'uuid':uuid,'xml':xml,
                    'span':[amounts[0],amounts[-1]],'signature':info.get('signature'),
                    'grayscale':bool(info.get('grayscale',False))}
            body['table_metadata']={'keys':len(keys),'deltas_shape':list(shape),'deltas_dtype':str(dtype),
                'deltas_values_loaded':False,'deltas_member_bytes':delta_file_bytes,'table_bytes':tables.stat().st_size,
                'manifest_build_code_sha256':meta.get('code'),'manifest_census_sha256':meta.get('census_sha256')}
            for path,h in body['source_files'].items():
                if _sha(path)!=h:raise LookHeld('look resource bytes changed during metadata inventory')
    body['catalog_sha256']=digest(body['catalog'])
    body['status']='held' if body['holds'] else 'metadata_verified'
    return {**body,'inventory_sha256':digest(body)}


def verify_inventory(inventory):
    if type(inventory) is not dict:raise LookHeld('actual explicit look inventory required')
    body={k:v for k,v in inventory.items() if k!='inventory_sha256'}
    if (inventory.get('schema')!='look-resource-metadata-inventory/1'
            or digest(body)!=inventory.get('inventory_sha256')
            or digest(inventory['catalog'])!=inventory['catalog_sha256']):
        raise LookHeld('look resource metadata integrity differs')
    for path,h in inventory['source_files'].items():
        if not Path(path).is_file() or _sha(path)!=h:raise LookHeld('look resource owner bytes changed')
    return copy.deepcopy(inventory)


def profile_binding(registry,inventory,renderer_identity):
    registry.verify();checked=verify_inventory(inventory)
    absent=sorted(set(registry.names)-set(checked['catalog']))
    holds=copy.deepcopy(checked['holds'])
    if absent:holds.append({'reason':'schema_names_without_authenticated_catalog_entry','names':absent})
    if type(renderer_identity) is not dict or renderer_identity.get('look_catalog_sha256')!=checked['catalog_sha256']:
        holds.append({'reason':'actual_runtime_catalog_identity_missing_or_different'})
    # Catalog/XML equality cannot establish which numeric LUT bytes execute.
    # Bind the exact native bundle resource names/hashes and configured path.
    directory=checked.get('directory');names=('looks.npz','looks_manifest.json')
    expected_resources=({name:checked['source_files'].get(str(Path(directory)/name)) for name in names}
        if type(directory) is str and directory else {})
    if set(expected_resources)!=set(names) or any(type(value) is not str for value in expected_resources.values()):
        holds.append({'reason':'authenticated_inventory_table_or_manifest_hash_missing'})
    bundle=renderer_identity.get('bundle_manifest') if type(renderer_identity) is dict else None
    resources=bundle.get('resources') if type(bundle) is dict else None
    configured=bundle.get('configured_resources') if type(bundle) is dict else None
    actual_resources=resources.get('looks') if type(resources) is dict else None
    actual_directory=configured.get('looks') if type(configured) is dict else None
    if type(actual_resources) is not dict or set(actual_resources)!=set(names) or actual_resources!=expected_resources:
        holds.append({'reason':'actual_runtime_look_table_or_manifest_bytes_missing_or_different'})
    if type(actual_directory) is not str or actual_directory!=directory:
        holds.append({'reason':'actual_runtime_configured_look_directory_missing_or_different'})
    return {'schema':'look-resource-profile-binding/1','registry_sha256':registry._identity_sha,
        'inventory_sha256':checked['inventory_sha256'],'catalog_sha256':checked['catalog_sha256'],
        'supplied_renderer_identity_sha256':digest(renderer_identity) if type(renderer_identity) is dict else None,
        'schema_name_count':len(registry.names),'authenticated_catalog_names':len(checked['catalog']),
        'authenticated_resource_hashes':expected_resources,'actual_runtime_resource_hashes':copy.deepcopy(actual_resources),
        'authenticated_resource_directory':directory,'actual_runtime_resource_directory':actual_directory,
        'catalog_matches_supplied_runtime_identity':not holds,'holds':holds,
        'scope':'metadata identity only; caller must bind actual renderer object and full controller receipt',
        'pixel_or_full_controller_qualification':False,'training_admission':False}
