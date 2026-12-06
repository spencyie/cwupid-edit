"""Generated transport/decode-boundary tests; no image decoder or remote I/O."""
import json
from pathlib import Path
import pytest
from .test_confirmation_release_v2 import released
from . import confirmation_release_v2 as guard
from .confirmation_fetch_v2 import fetch_assigned
from .confirmation_study import run,close_case,publish_case


def test_no_release_authority_never_reaches_numeric_constructor_or_decoder(released,monkeypatch):
    import jpath_fast
    from . import study
    reached=[]
    monkeypatch.setattr(jpath_fast,'Fast',lambda *a:reached.append('constructor'))
    monkeypatch.setattr(study,'decode_srgb',lambda *a:reached.append('decoder'))
    def refuse(*a,**kw):raise guard.GuardError('synthetic missing release authority')
    monkeypatch.setattr(guard,'verify_release',refuse)
    with pytest.raises(guard.GuardError,match='authority'):run(released.args)
    assert reached==[]


def test_predecode_ticket_runs_before_full_byte_verifier_and_decoder(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from . import study
    reached=[]
    monkeypatch.setattr(study,'verify',lambda *a,**kw:reached.append('byte-verifier'))
    monkeypatch.setattr(study,'decode_srgb',lambda *a:reached.append('decoder'))
    def boundary(row,path):
        assert row['pair_id']=='synthetic-pair' and path==tmp_path/'source'
        raise guard.GuardError('synthetic decoder boundary refusal')
    with pytest.raises(guard.GuardError,match='boundary'):
        study.fit_one({'path':str(tmp_path/'source'),'pair_id':'synthetic-pair'},tmp_path/'out',None,{},SimpleNamespace(source_maps={}),pre_decode=boundary)
    assert reached==[]


def test_engineering_registry_still_rejects_confirmation_without_any_decoder(tmp_path):
    from .sources import registry
    from .solver import atomic_json
    p=tmp_path/'confirmation.json';atomic_json(p,{'cohort':'confirmation','confirmation_pixels_locked':True,'rows':[]})
    with pytest.raises(ValueError,match='engineering'):registry(p,guard.sha_file(p))


def test_both_roles_fetch_only_after_current_ticket_dedup_and_resume_without_network(released,monkeypatch):
    r=released;monkeypatch.setattr(guard,'actual_source_refs',lambda root:r.refs)
    original=guard.verify_release;boundaries=[]
    def verify(*a,**kw):
        ticket=original(*a,**kw);boundaries.append((kw['boundary'],kw.get('pair_id'),kw.get('role')));return ticket
    monkeypatch.setattr(guard,'verify_release',verify)
    calls=[]
    def chunks(obj):
        assert boundaries[-1][0]=='before_fetch' and boundaries[-1][1] is not None
        assert obj==r.obj;calls.append(obj);yield r.data
    index=fetch_assigned(r.args,fetch_chunks=chunks)
    assert len(calls)==1 and len(index['roles'])==200 and len(index['fates'])==400
    assert all(index['fates']['pair-0|'+role]['status']=='original_bytes_verified' for role in ['before_jpg','final_jpg'])
    assert all(index['fates']['pair-150|'+role]['status']=='assigned_to_other_host' for role in ['before_jpg','final_jpg'])
    assert (Path(r.rows[0]['path'])/'staging_receipt.json').is_file()
    second=fetch_assigned(r.args,fetch_chunks=lambda _:pytest.fail('completed original must never be fetched again'))
    assert len(second['roles'])==200 and len(calls)==1
    assert any(role=='before_jpg' for _,_,role in boundaries) and any(role=='final_jpg' for _,_,role in boundaries)


def test_interrupted_transport_remains_a_pending_role_without_automatic_retry(released,monkeypatch):
    r=released;monkeypatch.setattr(guard,'actual_source_refs',lambda root:r.refs)
    def interrupted(obj):raise KeyboardInterrupt('synthetic interrupted GET')
    with pytest.raises(KeyboardInterrupt):fetch_assigned(r.args,fetch_chunks=interrupted)
    initial=json.loads(Path(r.args.staging_index).read_text());assert len(initial['fates'])==400 and not initial['roles']
    calls=[]
    def chunks(obj):calls.append(obj);yield r.data
    result=fetch_assigned(r.args,fetch_chunks=chunks)
    assert result['fates']['pair-0|before_jpg']['status']=='pending_previous_remote_attempt'
    assert result['fates']['pair-0|final_jpg']['status']=='original_bytes_verified' and len(calls)==1
    assert len(result['fates'])==400


def test_result_before_closed_map_crash_recovers_without_any_renderer(tmp_path):
    from .solver import atomic_json
    case=tmp_path/'case';case.mkdir();binding={'release':'synthetic'};result={'status':'witness','best':{'de00_mean':.75},'program':'synthetic'}
    publish_case(case,result,binding);original=json.loads((case/'closed_file_map.json').read_text())
    (case/'closed_file_map.json').unlink()
    recovered=close_case(case,json.loads((case/'result.json').read_text()),binding)
    assert recovered==original
    # A metric-only edit cannot be accepted even in the exact missing-map crash
    # window: the result pin was persisted before result.json was published.
    (case/'closed_file_map.json').unlink();changed={**result,'best':{'de00_mean':.01}};atomic_json(case/'result.json',changed)
    with pytest.raises(ValueError,match='metric/program/release'):close_case(case,changed,binding)


def test_tampered_existing_closed_case_or_unpinned_result_refuses(tmp_path):
    from .solver import atomic_json
    case=tmp_path/'case';case.mkdir();binding={'release':'synthetic'};result={'status':'pending_or_refused'}
    (case/'raw.txt').write_text('unchanged');publish_case(case,result,binding)
    (case/'raw.txt').write_text('changed')
    with pytest.raises(ValueError,match='file map or raw bytes'):close_case(case,result,binding)
    other=tmp_path/'unpinned';other.mkdir();atomic_json(other/'result.json',result)
    with pytest.raises(FileNotFoundError):close_case(other,result,binding)


def test_transport_rpc_attempt_counts_are_separate_from_object_reads_and_relay_charges(released,monkeypatch):
    r=released;monkeypatch.setattr(guard,'actual_source_refs',lambda root:r.refs)
    class GeneratedReader:
        requests_started=0
        def fetch_chunks(self,obj):
            # Three synthetic local relay RPC attempts do not assert three
            # actual charged R2 GETs. The shared relay owns charge accounting.
            self.requests_started+=3
            yield r.data
    reader=GeneratedReader();index=fetch_assigned(r.args,fetch_chunks=reader.fetch_chunks)
    first=guard.sources_v1._json(index['roles']['pair-0|before_jpg'])
    copy=guard.sources_v1._json(index['roles']['pair-0|final_jpg'])
    assert first['object_read_attempts']==1 and first['transport_range_rpc_attempts']==3
    assert copy['object_read_attempts']==copy['transport_range_rpc_attempts']==0
    assert reader.requests_started==3 and 'remote_requests' not in first
    assert 'never reset' in first['request_cost_authority']


def test_missing_closed_native_proof_cannot_become_normalized_witness_or_render(tmp_path):
    from types import SimpleNamespace
    from .confirmation_outcomes import verify_case
    from .solver import atomic_json
    runroot=tmp_path/'run';case=runroot/'family';case.mkdir(parents=True)
    atomic_json(case/'closed_file_map.json',{'files':{}})
    args=SimpleNamespace(release_host='synthetic-host',release_sha256='a'*64)
    runtime={'executor_identity_sha256':'b'*64,'raw_outcome_verifier_identity':{'implementation_sha256':'c'*64,'protocol_sha256':'d'*64}}
    result=verify_case({'pair_id':'synthetic-pair'},case,runroot,args,{}, {},runtime)
    assert result['status']=='pending' and result['training_admitted'] is False
    assert 'FileNotFoundError' in result['fate']['reason']
    summaries=list((runroot/'raw_outcome_verification').rglob('summary.json'))
    assert len(summaries)==1 and json.loads(summaries[0].read_text())['fresh_renderer_native_or_model_invocations']==0


def test_decoded_extent_fate_persists_before_unchanged_geometry_admission(tmp_path):
    from .study import record_decoded_extents,admit_geometry
    row={'pair_id':'synthetic','expected_images':{'before_jpg':{'sha256':'a'*64},'final_jpg':{'sha256':'b'*64}}}
    receipt=record_decoded_extents(tmp_path,(100,200,3),(100,150,3),row)
    assert not receipt['same_native_grid'] and receipt['extra_decodes']==receipt['extra_public_or_native_invocations']==0
    assert receipt['fate']=='native_grid_mismatch_pending_actual_target_grid_export'
    with pytest.raises(ValueError,match='aspect differs'):admit_geometry((100,200,3),(100,150,3),{}, {})
    assert json.loads((tmp_path/'decoded_extent_receipt.json').read_text())==receipt
