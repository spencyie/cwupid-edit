"""Guarded original-byte transport around root's existing credentialed reader.

``fetch_assigned(args, fetch_chunks=...)`` is the concrete fetch entry point.
The trusted transport receives only the released exact object descriptor and
yields <=1MiB byte chunks. It is never selected by a model or source metadata.
No decoder or renderer context exists in this module. Credentials stay with
the caller; neither arguments nor receipts contain credentials or signed URLs.
"""
import copy,hashlib,json,shutil,time,inspect,sys
from pathlib import Path
from action_units_v2 import digest
from . import confirmation_release_v2 as guard
from .confirmation_study import configuration
from .solver import atomic_json
from .sources import read,sha_file

VERSION='released-original-role-transport/20261023-v2'
CHUNK_BYTES=1<<20


def protocol():
    return {'version':VERSION,'chunk_bytes':CHUNK_BYTES,'object_read_attempts_per_role':1,'automatic_retries':0,
        'request_accounting':'object read attempts and local relay Range RPC attempts are distinct; shared original relay ledger is actual reserved R2 charge authority; concurrent aggregate deltas are not attributable to this study',
        'object_bytes':'exact release key/SHA256/length; refuse overrun before writing excess',
        'existing_bytes':'every original requires matching initial ticket and release/role receipt before resume',
        'dedup':'verified same key/SHA/length object can supply another exact role without another remote request',
        'partial':'retain failed/in-flight attempt and temp bytes; no silent retry; verified temp may recover atomically',
        'scope':'all200 role fates; only exact host assignments fetched; no image decode or training admission'}


def _source_receipt(row,config,index):
    root=guard.sources_v1._mapped(row['path'],config['source_path_maps'])
    keys=[row['pair_id']+'|'+role for role in ['before_jpg','final_jpg']]
    if not all(key in index['roles'] for key in keys):return
    files=copy.deepcopy(row['metadata_files'])
    for role,name in [('before_jpg','before.jpg'),('final_jpg','final.jpg')]:
        obj=row['expected_images'][role];path=guard.original_path(root,name)
        if not path.is_file() or path.stat().st_size!=obj['bytes'] or sha_file(path)!=obj['sha256']:return
        files[name]={'bytes':obj['bytes'],'sha256':obj['sha256']}
    if 'staging_receipt.json' in row['metadata_files']:raise ValueError('cannot overwrite a frozen metadata staging receipt')
    value={'schema':'released-original-stage/2','release_sha256':index['release_sha256'],'host_id':index['host_id'],
        'pair_id':row['pair_id'],'files':files,'role_receipts':{key:index['roles'][key] for key in keys},'training_admission':'excluded confirmation study source'}
    path=root/'staging_receipt.json'
    if path.exists() and read(path)!=value:raise ValueError('existing original stage receipt differs; no overwrite')
    atomic_json(path,value)


def fetch_assigned(args,*,fetch_chunks):
    """Fetch both exact roles after root authority; no per-case approval needed.

    The reviewed root launcher supplies its existing credentialed chunk reader.
    A network failure retains its source fate and never replaces the source.
    """
    config=configuration(args);settings=guard.settings_from_args(args,read(args.policies));refs=guard.actual_source_refs(args.source_root)
    reader=fetch_chunks if inspect.isfunction(fetch_chunks) or inspect.ismethod(fetch_chunks) else fetch_chunks.__call__
    readerpath=inspect.getsourcefile(reader)
    if readerpath is None or guard.reference(readerpath)!=guard.artifact_reference(settings['source_transport']['artifacts']['reader'],config):raise ValueError('executed chunk reader differs from release-pinned credentialed reader')
    launcher=Path(sys.argv[0])
    if not launcher.is_file() or guard.reference(launcher)!=guard.artifact_reference(settings['source_transport']['artifacts']['launcher'],config):raise ValueError('executed source launcher differs from release-pinned launcher')
    indexpath=Path(args.staging_index);state_root=indexpath.parent;state_root.mkdir(parents=True,exist_ok=True)
    initial=guard.verify_release(args.release,args.release_sha256,refs,host_id=args.release_host,actual_config=config,actual_settings=settings,
        boundary='before_fetch',staging_index=indexpath if indexpath.exists() else None)
    if indexpath.exists():
        index=read(indexpath)
        if index.get('release_sha256')!=args.release_sha256 or index.get('host_id')!=args.release_host:raise ValueError('existing staging index belongs to another release/host')
        guard.sources_v1._json(index['initial_before_fetch_ticket'])
    else:
        if not initial['initial_before_fetch']:raise ValueError('new transport requires the initial blank pre-fetch ticket')
        ticketpath=state_root/'initial_before_fetch_ticket.json';atomic_json(ticketpath,initial)
        index={'schema':'confirmation-original-role-staging/2','release_sha256':args.release_sha256,'host_id':args.release_host,
            'initial_before_fetch_ticket':guard.reference(ticketpath),'transport_protocol':protocol(),'roles':{},'fates':{}}
        atomic_json(indexpath,index)
    selected=guard.sources_v1._json(refs['selection'])['rows'];assigned=set(initial['assigned_pair_ids'])
    for row in selected:
        for role in ['before_jpg','final_jpg']:
            index['fates'].setdefault(row['pair_id']+'|'+role,{'status':'not_started' if row['pair_id'] in assigned else 'assigned_to_other_host'})
    atomic_json(indexpath,index)
    expected_bytes=sum(obj['bytes'] for row in selected if row['pair_id'] in assigned for obj in row['expected_images'].values())
    if shutil.disk_usage(state_root).free<expected_bytes+(512<<20):raise ValueError('insufficient disk for released originals and bounded temporary files')
    def save():atomic_json(indexpath,index)
    for row in selected:
        for role in ['before_jpg','final_jpg']:
            key=row['pair_id']+'|'+role
            if row['pair_id'] not in assigned:index['fates'][key]={'status':'assigned_to_other_host'};continue
            ticket=guard.verify_release(args.release,args.release_sha256,refs,host_id=args.release_host,actual_config=config,actual_settings=settings,
                boundary='before_fetch',staging_index=indexpath,pair_id=row['pair_id'],role=role)
            request=ticket['requested_object'];obj=request['object'];destination=Path(request['destination']);destination.parent.mkdir(parents=True,exist_ok=True)
            receiptpath=state_root/'roles'/(digest({'pair_id':row['pair_id'],'role':role})+'.json');receiptpath.parent.mkdir(exist_ok=True)
            temporary=destination.with_name(destination.name+'.released.part');attemptpath=receiptpath.with_suffix('.attempt.json')
            if request['existing_verified']:
                index['fates'][key]={'status':'original_bytes_verified','existing_reverified':True};save();continue
            if key in index['roles']:
                # A crash after receipt/index commit but before rename may be
                # recovered from the exact verified temporary object, no GET.
                if temporary.is_file() and temporary.stat().st_size==obj['bytes'] and sha_file(temporary)==obj['sha256']:
                    temporary.replace(destination);index['fates'][key]={'status':'original_bytes_verified','verified_temp_recovered':True};save();continue
                index['fates'][key]={'status':'pending_missing_verified_temporary','remote_retry':False};save();continue
            if attemptpath.exists():
                index['fates'][key]={'status':'pending_previous_remote_attempt','remote_retry':False,'attempt':guard.reference(attemptpath)};save();continue
            attempt={'version':VERSION,'release_sha256':args.release_sha256,'host_id':args.release_host,'pair_id':row['pair_id'],'role':role,'object':obj,'status':'in_flight','attempts':1}
            atomic_json(attemptpath,attempt);start=time.monotonic()
            def request_counter():
                value=getattr(getattr(fetch_chunks,'__self__',None),'requests_started',None)
                return value if type(value) is int and value>=0 else None
            requests_before=request_counter()
            def request_delta():
                now=request_counter()
                return None if requests_before is None or now is None else now-requests_before
            try:
                # Deduplicate only an independently verified exact same object.
                duplicate=None
                for ref in index['roles'].values():
                    previous=guard.sources_v1._json(ref)
                    if all(previous['object'].get(k)==obj.get(k) for k in ['key','sha256','bytes']):
                        path=Path(previous['destination'])
                        if path.is_file() and path.stat().st_size==obj['bytes'] and sha_file(path)==obj['sha256']:duplicate=path;break
                if duplicate is None:chunks=fetch_chunks(copy.deepcopy(obj))
                else:
                    def local_chunks():
                        with duplicate.open('rb') as stream:
                            for chunk in iter(lambda:stream.read(CHUNK_BYTES),b''):yield chunk
                    chunks=local_chunks()
                size=0;h=hashlib.sha256()
                with temporary.open('xb') as stream:
                    for chunk in chunks:
                        if not isinstance(chunk,bytes) or len(chunk)>CHUNK_BYTES:raise ValueError('transport must yield bounded byte chunks')
                        if size+len(chunk)>obj['bytes']:raise ValueError('released object length exceeded')
                        stream.write(chunk);h.update(chunk);size+=len(chunk)
                if size!=obj['bytes'] or h.hexdigest()!=obj['sha256']:raise ValueError('original object bytes differ from frozen key/length/SHA')
                receipt={'schema':'confirmation-original-role-receipt/2','status':'original_bytes_verified','release_sha256':args.release_sha256,'host_id':args.release_host,
                    'pair_id':row['pair_id'],'role':role,'object':obj,'destination':str(destination.resolve()),'initial_ticket_sha256':index['initial_before_fetch_ticket']['sha256'],
                    'fetch_ticket_sha256':digest(ticket),'transport':VERSION,'object_read_attempts':int(duplicate is None),
                    'transport_range_rpc_attempts':request_delta(),'request_cost_authority':'shared original relay ledger, never reset here','seconds':time.monotonic()-start}
                atomic_json(receiptpath,receipt);index['roles'][key]=guard.reference(receiptpath);save()
                temporary.replace(destination);index['fates'][key]={'status':'original_bytes_verified','object_read_attempts':int(duplicate is None),'transport_range_rpc_attempts':request_delta()}
                atomic_json(attemptpath,{**attempt,'status':'completed','receipt':index['roles'][key]});save()
            except Exception as error:
                fate={'status':'pending_transport_refused','reason':type(error).__name__+': '+str(error),'remote_retry':False,'transport_range_rpc_attempts':request_delta(),'seconds':time.monotonic()-start}
                atomic_json(attemptpath,{**attempt,**fate});index['fates'][key]=fate;save()
        if row['pair_id'] in assigned:_source_receipt(row,config,index)
    save();return index
