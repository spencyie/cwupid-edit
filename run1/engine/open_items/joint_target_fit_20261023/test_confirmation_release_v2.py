"""Source-free pixel-boundary tests: synthetic metadata and inert byte blobs."""
import copy,json,sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from action_units_v2 import digest
from . import confirmation_release_v2 as guard
from .confirmation_study import parser,configuration
from .solver import atomic_json


def ref(path):return guard.reference(path)


@pytest.fixture
def released(tmp_path,monkeypatch):
    data=b'generated inert object; no image decoder';sha=__import__('hashlib').sha256(data).hexdigest()
    obj={'key':'frozen/'+sha,'bytes':len(data),'sha256':sha}
    rows=[{'pair_id':'pair-'+str(i),'family_id':'family-'+str(i),'stratum':'global' if i%2 else 'local',
        'path':str(tmp_path/'sources'/str(i)),'expected_images':{'before_jpg':obj,'final_jpg':obj},'metadata_files':{}} for i in range(200)]
    selection=tmp_path/'selection.json';atomic_json(selection,{'rows':rows});refs={'selection':ref(selection)}
    proof=tmp_path/'proof.json';atomic_json(proof,{'generated':True})
    policies={name:{'status':'frozen','protocol':protocol,'artifacts':{'synthetic_proof':ref(proof)}} for name,protocol in [('native_outcome_policy',guard.native_protocol()),('model_context',__import__('policy_study_context_v1').protocol())]}
    from .confirmation_fetch_v2 import protocol as fetch_protocol
    policies['source_transport']={'status':'frozen','protocol':fetch_protocol(),'artifacts':{'reader':ref(Path(__file__).with_name('test_confirmation_entrypoints.py')),'launcher':ref(Path(sys.argv[0])),'connection':ref(proof)}}
    policypath=tmp_path/'policies.json';atomic_json(policypath,policies);maps=tmp_path/'maps.json';atomic_json(maps,{})
    args=parser().parse_args(sum((['--'+k,str(v)] for k,v in {'release':tmp_path/'release.json','release-sha256':'pending','release-host':'a','source-root':tmp_path,'source-path-map':maps,'policies':policypath,'cfg':tmp_path/'cfg.json','models':tmp_path/'models','local-models':tmp_path/'local','tokenizer':tmp_path/'tokenizer','staging-index':tmp_path/'transport/index.json','out':tmp_path/'out'}.items()),[]))
    config=configuration(args);settings=guard.settings_from_args(args,policies)
    def inspect(*unused,**kwargs):
        present=[str(Path(r['path'])/name) for r in rows for name in ['before.jpg','final.jpg'] if (Path(r['path'])/name).exists()]
        return {'snapshot':{'ordered_pair_ids':[r['pair_id'] for r in rows],'denominator':200,'scope':'synthetic source-free test'},
            'observation':{'physical_references':refs,'image_paths_present_stat_only':present},'source_records':[]}
    runtime={'executor_identity_sha256':'a'*64,'source_registry_sha256':'b'*64,'fixture':'no constructor or decoder'}
    monkeypatch.setattr(guard,'inspect_sources',inspect);monkeypatch.setattr(guard,'capture_runtime',lambda *a:copy.deepcopy(runtime))
    inspection=inspect();assignment={'a':[r['pair_id'] for r in rows[:100]],'b':[r['pair_id'] for r in rows[100:]]}
    release=guard.draft_release(inspection,settings,{'a':runtime,'b':runtime},assignment)
    release.update(status='root_issued',root_authorization={'issued_by':'synthetic fixture only','issued_utc':'fixture','purposes':guard.PURPOSES,'before_any_confirmation_fetch_decode':True,'training_authorized':False})
    def seal():
        atomic_json(Path(args.release),release);args.release_sha256=guard.sha_file(args.release);return args.release_sha256
    seal()
    def verify(**kwargs):return guard.verify_release(args.release,args.release_sha256,refs,host_id='a',actual_config=config,actual_settings=settings,expected_selection_sha256=refs['selection']['sha256'],**kwargs)
    return SimpleNamespace(args=args,config=config,settings=settings,rows=rows,data=data,obj=obj,refs=refs,release=release,runtime=runtime,seal=seal,verify=verify,tmp=tmp_path)


def test_actual_argument_projection_and_final_first_pass_defaults(released):
    r=released;s=r.settings
    assert s['search']['global_budget']==900 and s['search']['joint_budget']==1024
    assert s['search']['global_seconds']==s['search']['joint_seconds']==300 and s['search']['goal']==1.2
    assert s['execution']['native_guard']=='v1' and s['untrusted_native_masks']['option']=='v1' and s['seed_programs']=={}
    r.args.joint_budget=1025;changed=guard.settings_from_args(r.args,json.loads(Path(r.args.policies).read_text()))
    with pytest.raises(guard.GuardError,match='settings drifted'):
        guard.verify_release(r.args.release,r.args.release_sha256,r.refs,host_id='a',actual_config=r.config,actual_settings=changed)
    for flag in ['--only-family','--stratum','--shard-index','--runtime','--seed-run']:
        with pytest.raises(SystemExit):parser().parse_args([flag,'invalid'])


def test_both_original_role_paths_are_contained_and_old_metadata_helper_stays_strict(tmp_path):
    root=tmp_path/'source';root.mkdir()
    assert guard.original_path(root,'before.jpg')==root/'before.jpg'
    assert guard.original_path(root,'final.jpg')==root/'final.jpg'
    with pytest.raises(ValueError):guard.sources_v1._safe(root,'before.jpg')
    for name in ['../before.jpg','after.jpg','sub/final.jpg']:
        with pytest.raises(guard.GuardError):guard.original_path(root,name)
    outside=tmp_path/'outside';outside.write_bytes(b'inert');(root/'before.jpg').symlink_to(outside)
    with pytest.raises(guard.GuardError,match='escapes'):guard.original_path(root,'before.jpg')


def test_current_release_precedes_both_roles_and_exact_decode_assignment(released):
    r=released;initial=r.verify(boundary='before_fetch')
    assert initial['initial_before_fetch'] and len(initial['assigned_pair_ids'])==100 and initial['full_denominator']==200
    for role,name in [('before_jpg','before.jpg'),('final_jpg','final.jpg')]:
        ticket=r.verify(boundary='before_fetch',pair_id='pair-0',role=role)
        assert ticket['requested_object']['object']==r.obj and Path(ticket['requested_object']['destination']).name==name
    assert r.verify(boundary='before_decode',pair_id='pair-0')['pair_id']=='pair-0'
    with pytest.raises(guard.GuardError,match='assignment'):r.verify(boundary='before_decode',pair_id='pair-150')
    with pytest.raises(guard.GuardError,match='exact selected'):r.verify(boundary='before_decode')


def test_old_draft_hash_assignment_runtime_and_native_context_drift_refuse(released,monkeypatch):
    r=released
    for key,value in [('schema','old-v3-release'),('status','unissued_draft')]:
        old=r.release[key];r.release[key]=value;r.seal()
        with pytest.raises(guard.GuardError,match='root-issued'):r.verify()
        r.release[key]=old;r.seal()
    r.release['assignments']['a'][0]='pair-150';r.seal()
    with pytest.raises(guard.GuardError,match='collectively'):r.verify()
    r.release['assignments']['a'][0]='pair-0';r.seal()
    monkeypatch.setattr(guard,'capture_runtime',lambda *a:{**r.runtime,'drift':True})
    with pytest.raises(guard.GuardError,match='fresh host'):r.verify()
    pending=copy.deepcopy(r.settings);pending['model_context']['status']='pending'
    with pytest.raises(guard.GuardError,match='freeze pending'):guard.validate_settings(pending,True)
    bad=copy.deepcopy(r.settings);bad['search']['solver_version']='v3'
    with pytest.raises(guard.GuardError,match='solver-v4'):guard.validate_settings(bad)


def test_staged_partial_resume_requires_actual_bytes_release_and_initial_ticket(released):
    r=released;initial=r.verify(boundary='before_fetch');state=r.tmp/'transport';state.mkdir();ticket=state/'initial.json';atomic_json(ticket,initial)
    destination=Path(r.rows[0]['path'])/'before.jpg';destination.parent.mkdir(parents=True);destination.write_bytes(r.data)
    with pytest.raises(guard.GuardError,match='staging receipts'):r.verify(boundary='before_fetch')
    receipt=state/'role.json';atomic_json(receipt,{'schema':'confirmation-original-role-receipt/2','status':'original_bytes_verified','release_sha256':r.args.release_sha256,'host_id':'a',
        'pair_id':'pair-0','role':'before_jpg','object':r.obj,'destination':str(destination),'initial_ticket_sha256':ref(ticket)['sha256']})
    index=Path(r.args.staging_index);atomic_json(index,{'schema':'confirmation-original-role-staging/2','release_sha256':r.args.release_sha256,'host_id':'a','initial_before_fetch_ticket':ref(ticket),'roles':{'pair-0|before_jpg':ref(receipt)}})
    resumed=r.verify(boundary='before_fetch',staging_index=index,pair_id='pair-0',role='final_jpg')
    assert not resumed['initial_before_fetch'] and not resumed['requested_object']['existing_verified']
    assert r.verify(boundary='before_decode',staging_index=index,pair_id='pair-0')['existing_original_paths_verified']==[str(destination)]
    destination.write_bytes(b'corrupt')
    with pytest.raises(guard.GuardError,match='bytes differ'):r.verify(boundary='before_fetch',staging_index=index)


def test_metadata_only_host_must_not_copy_other_host_originals(released):
    r=released;path=Path(r.rows[150]['path'])/'final.jpg';path.parent.mkdir(parents=True);path.write_bytes(r.data)
    with pytest.raises(guard.GuardError,match='staging receipts'):r.verify(boundary='before_fetch')


def test_actual_numexpr_thread_mismatch_refuses_before_numeric_constructor(released,monkeypatch):
    monkeypatch.setenv('NUMEXPR_NUM_THREADS','2')
    # Restore the production function bypassed only by this metadata fixture.
    import importlib.util
    spec=importlib.util.spec_from_file_location(__package__+'._guard_thread_fixture',guard.__file__);actual=importlib.util.module_from_spec(spec);spec.loader.exec_module(actual)
    with pytest.raises(guard.GuardError,match='NUMEXPR'):actual.capture_runtime(released.config,{},released.settings)


def test_source_reservations_pin_actual_v4_tier_and_native_versions(released):
    value=guard.search_binding(released.settings)
    assert value['solver']['class'].endswith('PhysicalFineSearch')
    assert value['topology_reservation']['effective']=={'unit_cap':16,'wall_cap':45.}
    assert value['tier_reservation_if_topology_full']['effective']=={'unit_cap':4,'wall_cap':25.5}
    assert guard.native_protocol()['implementation_version'].endswith('v1.2')


def test_zero_image_partial_index_still_requires_original_current_blank_ticket(released):
    r=released;state=r.tmp/'transport';state.mkdir();initial=r.verify(boundary='before_fetch')
    ticket=state/'initial.json';atomic_json(ticket,{**initial,'actual_runtime_sha256':'f'*64})
    index=Path(r.args.staging_index);atomic_json(index,{'schema':'confirmation-original-role-staging/2','release_sha256':r.args.release_sha256,
        'host_id':'a','initial_before_fetch_ticket':ref(ticket),'roles':{}})
    # No before/final path exists, but an existing zero-image resume must not
    # accept changed initial-ticket fields merely because its bytes self-hash.
    with pytest.raises(guard.GuardError,match='initial blank'):r.verify(boundary='before_fetch',staging_index=index)
    atomic_json(ticket,initial);value=json.loads(index.read_text());value['initial_before_fetch_ticket']=ref(ticket);atomic_json(index,value)
    assert r.verify(boundary='before_fetch',staging_index=index)['initial_before_fetch']
