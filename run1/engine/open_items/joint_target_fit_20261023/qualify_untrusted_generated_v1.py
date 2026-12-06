"""Bounded actual-v6 synthetic canonical qualification; never reads a JPEG."""
import argparse,copy,json,resource,time
from pathlib import Path
import cv2,numpy as np
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
import jpath_fast
from policy_native_v6.runtime import NativePolicyRenderer
from policy_masks_v3 import definitions,point_count
from policy_seed_v3 import build_local_seed
from policy_tools_v4.schema import export_contract,validate_payload
from policy_training_v3.adapter import EPISODE
from .evaluator_v3 import PolicyV3Evaluator
from .untrusted_native_v1 import propose
from .untrusted_stage_v1 import select
from .solver import atomic_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cfg',required=True);parser.add_argument('--models',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();cv2.setNumThreads(0);start=time.monotonic();out=Path(args.out);out.mkdir(exist_ok=False)
    H,W=384,512;y,x=np.mgrid[:H,:W].astype(np.float32);source=np.stack([.08+.52*x/(W-1),.09+.51*y/(H-1),.12+.2*(x/(W-1)+y/(H-1))],-1)
    source=np.ascontiguousarray(source,np.float32);binding={'source_sha256_float32':pixel_sha256(source),'framing_matches':None,'needs_homography':True}
    metadata={'local':{'corrections':[{'active':True,'amount':1.,'group':'generated','index':i,'sliders':{'LocalExposure2012':.03+.01*i},'curves':{},'range':None,
        'masks':[{'what':'Mask/Gradient','active':True,'blend':0,'attrs':{'ZeroX':.1+i*.002,'ZeroY':.2,'FullX':.8,'FullY':.6}}]} for i in range(13)],'tables':{}}}
    F=jpath_fast.Fast(args.cfg,args.models);renderer=NativePolicyRenderer(F,source_admission_registry_sha256=digest({'generated_binding':binding}))
    contract=export_contract(renderer);episode=copy.deepcopy(EPISODE);actual=[]
    def observe(context):
        real=context.render
        def render(calls,export=False,output_shape=None):
            if export:raise AssertionError('native/aligned export outside source-free canonical qualification')
            if len(actual)>=12:raise AssertionError('twelve actual public invocation cap reached')
            actual.append({'program_sha256':digest(calls),'export':False});return real(calls,export,output_shape)
        context.render=render
    setup=renderer.prepare(source,source_id='generated-uncertain-native-tier');observe(setup)
    base=[{'op':'exposure','params':{'Exposure2012':-.05}}]
    old=build_local_seed(metadata,setup.frame,geometry_binding=binding)
    assert not old['mask_specs'] and len(old['receipt']['corrections'])==13
    generated=propose(setup,metadata,base,geometry_binding=binding)
    literal=generated['programs']['composite'];validate_payload(contract,{'calls':literal})
    before=time.monotonic();target,setup_receipt=setup.render(literal);setup_seconds=time.monotonic()-before
    evaluator=PolicyV3Evaluator(renderer,source,target,None,'generated-uncertain-native-tier');observe(evaluator.context)
    evaluator.note_external_context_event('generated_target_setup',1,setup_seconds)
    baseline=evaluator(base)
    selected=select(evaluator,metadata,base,out/'literal_stage',geometry_binding=binding,budget=3600,wall_seconds=1200)
    assert selected['phase_cost_units']==4 and selected['all_emitted_literals_attempted']
    assert selected['best']['name']=='composite' and selected['best']['metrics']['de00_mean']==0.
    assert baseline['de00_mean']>0.1 and len(selected['selected_mask_specs'])==13
    state=evaluator.context.state();evaluator.public_state_step_invocations+=1;first,receipt=state.step(selected['best']['model_calls'])
    evaluator.public_state_step_invocations+=1;repeat,repeat_receipt=state.step(selected['best']['model_calls'])
    assert np.array_equal(first,target) and np.array_equal(repeat,target)
    assert receipt['program_sha256']==repeat_receipt['program_sha256']==digest(selected['best']['model_calls'])
    invocations=len(actual);(out/'literal_stage/summary.json').unlink()
    recovered=select(evaluator,metadata,base,out/'literal_stage',geometry_binding=binding,budget=3600,wall_seconds=1200)
    assert len(actual)==invocations and recovered['best']==selected['best']
    assert EPISODE==episode and len(actual)==evaluator.timing_receipt()['actual_public_context_render_total']<=12
    specs,_=definitions(selected['best']['model_calls']);points=sum(point_count(s) for s in specs.values())+4
    assert receipt['geometry_point_budget']['total']==points<=1024
    np.savez_compressed(out/'generated_pixels.npz',source=source,target=target,selected=first)
    atomic_json(out/'tool_contract.json',contract);atomic_json(out/'executor_identity.json',renderer.identity)
    atomic_json(out/'native_source_recipe.json',metadata);atomic_json(out/'old_pending_seed_receipt.json',old['receipt'])
    atomic_json(out/'setup_receipt.json',setup_receipt);atomic_json(out/'selected_receipt.json',receipt)
    atomic_json(out/'selected_calls.json',selected['best']['model_calls'])
    summary={'status':'actual_current_v6_synthetic_canonical_pass','source_binding':binding,'source_kind':'deterministic analytic generated RGB, no JPEG or photo',
        'baseline_metrics':baseline,'selected_metrics':selected['best']['metrics'],'mask_count':len(specs),'geometry_points':points,
        'public_invocations':len(actual),'native_exports':0,'public_invocation_log':actual,'phase_cost_units':selected['phase_cost_units'],
        'executor_identity_sha256':digest(renderer.identity),'tool_contract_sha256':contract['contract_sha256'],
        'selected_program_sha256':digest(selected['best']['model_calls']),'selected_float_sha256':pixel_sha256(first),
        'old_seed_alignment_fates_unchanged':True,'native_alignment_claim':False,'protection_claim':False,
        'exact_repeated_public_state_replay':True,'summary_loss_recovery_new_public_calls':len(actual)-invocations,'episode_unchanged':EPISODE,
        'elapsed_seconds':time.monotonic()-start,'peak_rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        'opencv_thread_request':0,'opencv_threads':cv2.getNumThreads(),'scope':'mechanical generated-source qualification only; no source/training/context admission or representative reachability'}
    atomic_json(out/'validation_summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
