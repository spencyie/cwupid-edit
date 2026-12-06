"""Guard control-flow/selection tests; fake pixels are not renderer qualification."""
import copy,json
import numpy as np
import pytest
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from .solver import Objective
from .native_guard_v1 import candidates,run,NativeGuardPending
from .native_guard_bundle_v1 import terminal_replay
from .aggregate import summarize


CALLS=[{'op':'mask','params':{'name':'m','spec':{'kind':'radial','center':[.5,.5],'radius':[.3,.3]}}},
 {'op':'exposure','params':{'Exposure2012':.4}},
 {'op':'blur','params':{'radius':.32,'shape':'gaussian','boost':.1}},
 {'op':'blur','params':{'radius':.6,'shape':'disk','boost':.2,'target':'m'}},
 {'op':'nr_colour','params':{'ColorNoiseReduction':20}},
 {'op':'sharpen','params':{'Sharpness':30,'SharpenRadius':1}},
 {'op':'grain','params':{'GrainAmount':10,'GrainSeed':4}},
 {'op':'clarity','params':{'amount':.3,'target':'m'}}]


class Renderer:
    identity={'fixture':'generated finite public programs'}
    def normalize(self,calls):return copy.deepcopy(calls)


class Context:
    def __init__(self,e):
        self.e=e;self.frame=type('Frame',(),{'canonical_rgb':e.target.copy()})();self.actual=[]
    def render(self,calls,export=False,output_shape=None):
        self.actual.append((digest(calls),export,output_shape))
        if output_shape is not None and self.e.invalid_screen:raise ValueError('public output aspect refused')
        by={(c['op'],c['params'].get('target')):c['params'] for c in calls}
        g=by.get(('blur',None),{}).get('radius',0)>0;t=by.get(('blur','m'),{}).get('radius',0)>0
        fixed=any(by.get((op,None),{}).get(key,0)>0 for op,key in [('nr_colour','ColorNoiseReduction'),('sharpen','Sharpness'),('grain','GrainAmount')])
        if g and t and fixed:name='canonical'
        elif not g and not t and fixed:name='allblur'
        elif not g and t and fixed:name='globalzero'
        elif g and not t and fixed:name='targetzero'
        elif not g and not t and not fixed:name='alldetail'
        elif g and t and not fixed:name='fixedzero'
        else:raise AssertionError('unexpected fixture program')
        if not export:shape=self.e.target.shape[:2];offset={'canonical':0,'allblur':.08,'globalzero':.05,'targetzero':.06,'alldetail':.10,'fixedzero':.04}[name]
        elif output_shape is not None:shape=output_shape;offset={'canonical':.12,'allblur':.06,'globalzero':.01,'targetzero':.08,'alldetail':.10,'fixedzero':.11}[name]
        else:shape=self.e.native_target.shape[:2];offset={'canonical':.15,'allblur':.02,'globalzero':.07,'targetzero':.08,'alldetail':.01,'fixedzero':.14}[name]
        rgb=np.full((*shape,3),.4+offset,np.float32)
        return rgb,{'program_sha256':digest(calls),'model_calls':calls,'output_sha256':pixel_sha256(rgb),'fixture_name':name}
    def state(self):
        context=self
        class State:
            def __init__(self):self.count=0
            def step(self,calls,export=False):
                self.count+=1;rgb,r=context.render(calls,export=export)
                if (export and context.e.bad_native_state) or (not export and self.count>1 and context.e.bad_repeat):rgb=rgb+.001
                return rgb,r
        return State()


class Evaluator:
    def __init__(self,invalid_screen=False,bad_native_state=False,bad_repeat=False):
        self.renderer=Renderer();self.identity=self.renderer.identity;self.target=np.full((8,12,3),.4,np.float32)
        self.original_canonical_rgb=self.target.copy()
        self.native_target=np.full((24,36,3),.4,np.float32);self.original_source_sha256='a'*64;self.context=Context(self)
        self.invalid_screen=invalid_screen;self.bad_native_state=bad_native_state;self.bad_repeat=bad_repeat
        self.public_render_invocations=0;self.public_state_step_invocations=0;self.native_export_invocations=0;self.native_state_export_invocations=0;self.external=[];self.objective=Objective(self.target)
    def __call__(self,calls):
        self.public_render_invocations+=1;rgb,receipt=self.context.render(calls);self.last=(self.context,rgb,receipt);return self.objective(rgb)
    def note_external_context_event(self,*args,**kwargs):self.external.append((args,kwargs))


def test_declared_six_candidates_keep_masks_geometry_auxiliaries_and_non_detail_tools():
    programs=candidates(Renderer(),CALLS);assert len(programs)==6
    for row in programs:
        assert row['model_calls'][0]==CALLS[0] and row['model_calls'][1]==CALLS[1] and row['model_calls'][-1]==CALLS[-1]
        blur=next(c for c in row['model_calls'] if c['op']=='blur' and 'target' not in c['params'])
        assert blur['params']['shape']=='gaussian' and blur['params']['boost']==.1
    assert candidates(Renderer(),CALLS[:2])==[{'name':'canonical_winner','aliases':['canonical_winner','all_blur_zero','global_blur_zero','targeted_blur_zero','all_detail_zero','fixed_pixel_detail_zero'],'program_sha256':digest(CALLS[:2]),'model_calls':CALLS[:2]}]


def test_screen_only_ranks_actual_native_selects_safeguard_and_verifies_lossless_program(tmp_path):
    e=Evaluator();result=run(e,CALLS,tmp_path);r=result['report']
    assert r['status']=='verified_native_selection' and r['verified_selected']
    assert r['selected']['program_sha256']==r['all_blur_zero_safeguard_sha256']
    assert r['selected']['program_sha256']!=r['screen_winner_sha256']
    assert r['canonical_primary']['canonical']['de00_mean']==0
    assert result['selected_replay']['metrics']['de00_mean']>0
    assert r['counts']=={'canonical_evaluations':6,'canonical_state_steps':3,'aligned_screens':6,'native_candidate_exports':3,'native_state_exports':1}
    assert r['actual_public_invocations']==19==len(e.context.actual)
    assert r['invocation_units']<=24 and len(r['native_requested_sha256'])==3
    assert result['selected_replay']['program_sha256']==result['selected_replay']['receipt']['program_sha256']==result['selected_replay']['native_receipt']['program_sha256']
    cached=run(e,CALLS,tmp_path);assert len(e.context.actual)==19
    assert np.array_equal(cached['selected_replay']['native_output'],result['selected_replay']['native_output'])
    assert cached['primary_replay']['cached_guard_resume']


def test_invalid_two_x_shape_has_typed_native_fallback_and_no_forced_aspect(tmp_path):
    e=Evaluator(invalid_screen=True);result=run(e,CALLS,tmp_path);r=result['report']
    assert r['status']=='verified_native_selection' and r['screen_winner_sha256'] is None
    assert all('screen_failure' in row for row in r['rows'])
    assert len(r['native_requested_sha256'])==2 and r['counts']['native_candidate_exports']==2
    assert r['selected']['program_sha256']==r['all_blur_zero_safeguard_sha256']
    assert all(shape in {None,(16,24)} for _,_,shape in e.context.actual)


def test_native_public_state_mismatch_or_unverified_primary_cannot_pass(tmp_path):
    a=run(Evaluator(bad_native_state=True),CALLS,tmp_path/'native')
    assert a['report']['status']=='terminal_pending' and a['selected_replay'] is None
    assert a['report']['counts']['native_candidate_exports']==3 and a['report']['counts']['native_state_exports']==1
    b=run(Evaluator(bad_repeat=True),CALLS,tmp_path/'primary')
    assert b['report']['status']=='terminal_pending'
    assert b['report']['canonical_primary']['primary_state_1']['status']=='refused'


def test_budget_pending_preserves_every_candidate_and_lossless_cache_tamper_refuses(tmp_path):
    r=run(Evaluator(),CALLS,tmp_path/'small',{'budget':5})['report']
    assert r['status']=='terminal_pending' and r['actual_public_invocations']<=5 and len(r['rows'])==6
    assert any(row.get('screen_failure',{}).get('status')=='unattempted_budget_or_wall' for row in r['rows'])
    e=Evaluator();run(e,CALLS,tmp_path/'good')
    cache=tmp_path/'good/verified_float32.npz';data=np.load(cache);np.savez_compressed(cache,canonical=data['canonical']+.01,native=data['native'])
    with pytest.raises(ValueError,match='recovery bytes'):run(e,CALLS,tmp_path/'good')
    cache.unlink()
    with pytest.raises(NativeGuardPending,match='recovery artifact absent'):run(e,CALLS,tmp_path/'good')


def test_interrupted_unknown_invocation_is_charged_and_never_silently_repeated(tmp_path):
    e=Evaluator();run(e,CALLS,tmp_path)
    summary=tmp_path/'summary.json';summary.unlink()
    progress=json.loads((tmp_path/'progress.json').read_text())
    progress['in_flight']={'label':'selected_native_state','kind':'native_state_exports','unit':progress['invocation_units']}
    (tmp_path/'progress.json').write_text(json.dumps(progress));before=len(e.context.actual)
    result=run(e,CALLS,tmp_path)
    assert result['report']['status']=='terminal_pending' and len(e.context.actual)==before
    assert result['report']['elapsed_seconds']>=480
    assert any(event['status']=='interrupted_unknown_result' for event in result['report']['events'])


def test_receipt_tamper_and_protocol_source_drift_refuse_without_new_renders(tmp_path):
    e=Evaluator();run(e,CALLS,tmp_path);before=len(e.context.actual)
    receipt=tmp_path/'final_selected_native_receipt.json';obj=json.loads(receipt.read_text());obj['program_sha256']='b'*64;receipt.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match='receipt changed'):run(e,CALLS,tmp_path)
    with pytest.raises(ValueError,match='binding changed'):run(e,CALLS,tmp_path,{'budget':23})
    e.original_source_sha256='c'*64
    with pytest.raises(ValueError,match='binding changed'):run(e,CALLS,tmp_path)
    assert len(e.context.actual)==before


def test_persisted_selected_bundle_never_mixes_primary_calls_scores_or_native_receipts(tmp_path):
    e=Evaluator();primary,report,selected=terminal_replay(e,CALLS,tmp_path)
    assert primary['program_sha256']!=selected['program_sha256']
    assert primary['metrics']['de00_mean']==0 and selected['canonical_metrics']['de00_mean']>0
    original=json.loads((tmp_path/'native_export_receipt.json').read_text())
    assert original['program_sha256']==primary['program_sha256']
    assert json.loads((tmp_path/'final_selected_native_receipt.json').read_text())['program_sha256']==selected['program_sha256']
    assert selected['lossless_float_artifact']['finite'] and (tmp_path/selected['lossless_float_artifact']['path']).exists()
    records=[{'pair_id':'a','status':'witness','best':primary['metrics'],'native_guard':report,'native_terminal_status':report['status'],'final_selected':selected}]
    summary=summarize([{'pair_id':'a'},{'pair_id':'b'}],records)['strata']['all']
    assert summary['terminal_native']['assigned']==2 and summary['terminal_native']['verified_selected']==1
    assert summary['terminal_native']['pending_or_unrequested']==1
    assert summary['terminal_native']['all_assigned_median_bound']['unbounded_upper']


def test_missing_summary_recovers_verified_checkpoint_without_fifth_native_export(tmp_path):
    e=Evaluator();original=run(e,CALLS,tmp_path);before=len(e.context.actual)
    (tmp_path/'summary.json').unlink()
    recovered=run(e,CALLS,tmp_path)
    assert len(e.context.actual)==before==19
    assert recovered['report']['status']=='verified_native_selection'
    assert recovered['report']['verification_recovered_without_invocation']
    assert recovered['report']['counts']['native_candidate_exports']==3
    assert recovered['report']['counts']['native_state_exports']==1
    assert np.array_equal(original['selected_replay']['native_output'],recovered['selected_replay']['native_output'])
    (tmp_path/'summary.json').unlink();(tmp_path/'verified_float32.npz').unlink()
    with pytest.raises(NativeGuardPending,match='recovery artifact absent'):run(e,CALLS,tmp_path)
    assert len(e.context.actual)==before


def test_saved_native_invocation_cap_refuses_even_if_verification_metadata_is_missing(tmp_path):
    e=Evaluator();result=run(e,CALLS,tmp_path);before=len(e.context.actual);(tmp_path/'summary.json').unlink()
    progress=json.loads((tmp_path/'progress.json').read_text())
    selected=progress['rows'][result['report']['selected']['program_sha256']]
    selected.pop('canonical_verification');selected.pop('native_verification')
    (tmp_path/'progress.json').write_text(json.dumps(progress))
    pending=run(e,CALLS,tmp_path)
    assert pending['report']['status']=='terminal_pending'
    assert pending['report']['counts']['native_candidate_exports']+pending['report']['counts']['native_state_exports']==4
    assert len(e.context.actual)==before+1  # charged canonical check only
    assert pending['report']['selected']['native_verification']['status']=='unattempted_fixed_invocation_cap'


def test_nonpreemptive_final_native_overrun_retains_arrays_but_stays_pending(tmp_path,monkeypatch):
    from . import native_guard_v1 as module
    class Clock:
        now=0.
        def monotonic(self):return self.now
    clock=Clock();monkeypatch.setattr(module,'time',clock)
    e=Evaluator();render=e.context.render
    def slow_final_native(calls,export=False,output_shape=None):
        result=render(calls,export,output_shape)
        native_count=sum(exported and shape is None for _,exported,shape in e.context.actual)
        if export and output_shape is None and native_count==4:clock.now=481.
        return result
    e.context.render=slow_final_native
    outcome=run(e,CALLS,tmp_path)
    assert outcome['report']['status']=='terminal_pending'
    assert outcome['report']['nonpreemptive_wall_overrun_seconds']==1
    assert outcome['report']['verified_selected'] and outcome['selected_replay'] is not None
    assert outcome['report']['counts']['native_state_exports']==1
    assert (tmp_path/'verified_float32.npz').exists()


def test_metric_only_summary_or_checkpoint_tamper_refuses_without_rendering(tmp_path):
    e=Evaluator();run(e,CALLS,tmp_path);before=len(e.context.actual);summary=tmp_path/'summary.json';original=summary.read_text()
    for location in ['selected_native','primary_canonical','unselected_screen']:
        report=json.loads(original)
        if location=='selected_native':report['selected']['native']['de00_mean']-=.1
        elif location=='primary_canonical':report['canonical_primary']['canonical']['de00_mean']+=.1
        else:report['rows'][-1]['screen']['de00_mean']-=.1
        summary.write_text(json.dumps(report))
        with pytest.raises(ValueError,match='metric ledger changed'):run(e,CALLS,tmp_path)
        assert len(e.context.actual)==before
    summary.unlink();progress=tmp_path/'progress.json';report=json.loads(progress.read_text())
    next(iter(report['rows'].values()))['canonical']['de00_mean']+=.1;progress.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='metric ledger changed'):run(e,CALLS,tmp_path)
    assert len(e.context.actual)==before
