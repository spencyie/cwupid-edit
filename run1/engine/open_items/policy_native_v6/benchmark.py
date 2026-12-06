"""Fixed source-only program checks, with optional already-authorized target report.

No parameter is fitted. Source scope/asset hashes are verified before decode.
Output JSON distinguishes a dense-operator diagnostic reference from human final.
"""
import argparse,gc,hashlib,json,resource,time
from pathlib import Path
import cv2
import numpy as np
import torch
import jpath_fast,training_renderer
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256,resize,fit_shape
from policy_detail_v4.runtime import DetailPolicyRenderer
from policy_geometry_v5 import GeometryPolicyRenderer
from joint_target_fit_20261023.sources import verify,sha_file
from training_renderer_io import decode_srgb
from .runtime import NativePolicyRenderer


PROGRAMS=[('exposure',[{'op':'exposure','params':{'Exposure2012':.45}}]),
 ('contrast',[{'op':'contrast','params':{'Contrast2012':35}}]),
 ('colour',[{'op':'wb','params':{'IncrementalTemperature':18,'IncrementalTint':-12}},
            {'op':'vibsat','params':{'Saturation':15,'Vibrance':25}}]),
 ('curves',[{'op':'curves','params':{'curves':{'ToneCurvePV2012':[[0,0],[64,48],[160,185],[255,255]]}}}])]


def code_errors(a,b):
 d=np.abs(a-b)*255
 return {'mean_codes':float(d.mean()),'max_codes':float(d.max())}


def de00(a,b):
 from skimage.color import rgb2lab,deltaE_ciede2000
 total=0.;count=0
 for start in range(0,len(a),128):
  values=deltaE_ciede2000(rgb2lab(a[start:start+128].astype(np.float64)),rgb2lab(b[start:start+128].astype(np.float64)))
  total+=float(values.sum());count+=values.size
 return total/count


def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--models',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--long-edge',type=int,default=1024)
 p.add_argument('--source',action='append',required=True);p.add_argument('--target-program',type=Path)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 if a.target_program and len(a.source)!=1:raise ValueError('offline fixed target report requires exactly one source')
 # Freeze the exact source/program plan before any decoding/outcome calculation.
 plan={'schema':'native-base-v6-fixed-plan/1','sources':a.source,'programs':PROGRAMS,'source_long_edge':a.long_edge,
  'target_program':None if not a.target_program else {'path':str(a.target_program),'sha256':sha_file(a.target_program)},
  'target_scope':'existing authorized engineering source only; no fitting or confirmation pixels',
  'code_sha256':{f.name:sha_file(f) for f in sorted(Path(__file__).parent.glob('*.py'))}}
 (a.output/'plan.json').write_text(json.dumps(plan,sort_keys=True))
 cv2.setNumThreads(0);torch.set_num_threads(1);assert cv2.getNumThreads()==1
 training_renderer._ACTIVE_BUNDLE_SHA=None
 F=jpath_fast.Fast(a.cache/'cfg_looks.json',a.models)
 old=DetailPolicyRenderer(F);geometry=GeometryPolicyRenderer(F);new=NativePolicyRenderer(F)
 report={'schema':'native-base-v6-fixed-benchmark/1','plan_sha256':sha_file(a.output/'plan.json'),
  'identities':{'v4':digest(old.identity),'v5':digest(geometry.identity),'v6':digest(new.identity)},
  'reference':'actual dense legacy native operator, not a human target or accuracy gate','rows':[]}
 for name in a.source:
  folder=a.cache/'sources'/name;assigned=json.loads((folder/'staging_receipt.json').read_bytes());verify(assigned,root_override=folder)
  original=decode_srgb(folder/'before.jpg')
  source=original if a.long_edge==0 else resize(original,fit_shape(original.shape[:2],a.long_edge))
  del original;gc.collect()
  programs=PROGRAMS if not a.target_program else [('frozen_engineering_witness',json.loads(a.target_program.read_bytes()))]
  # The program bytes were already frozen in plan before this optional target decode.
  target=None if not a.target_program else decode_srgb(folder/'final.jpg')
  if target is not None and target.shape!=source.shape:raise ValueError('target report requires exact native source/target shape; use --long-edge0')
  for label,calls in programs:
   ctx=old.prepare(source);canonical,_=ctx.render(calls);start=time.monotonic()
   old_native,old_receipt=ctx.render(calls,export=True);old_seconds=time.monotonic()-start
   v5,_=geometry.prepare(source).render(calls);nctx=new.prepare(source)
   actual,_=nctx.render(calls);start=time.monotonic();native,receipt=nctx.render(calls,export=True);new_seconds=time.monotonic()-start
   repeated,repeated_receipt=nctx.render(calls,export=True)
   row={'source':name,'family_id':assigned['family_id'],'pair_id':assigned['pair_id'],
    'staging_receipt_sha256':sha_file(folder/'staging_receipt.json'),'source_sha256_float32':pixel_sha256(source),
    'shape':list(source.shape),'program':label,'program_sha256':receipt['program_sha256'],
    'canonical_exact_v4':bool(np.array_equal(actual,canonical)),'canonical_exact_v5':bool(np.array_equal(actual,v5)),
    'native_repeat_exact':bool(np.array_equal(native,repeated)),'old_native_sha256':pixel_sha256(old_native),'native_sha256':pixel_sha256(native),
    'native_change':code_errors(native,old_native),'native_return_to_canonical':code_errors(resize(native,actual.shape[:2]),actual),
    'old_native_return_to_canonical':code_errors(resize(old_native,canonical.shape[:2]),canonical),
    'v4_native_seconds':old_seconds,'v6_native_seconds':new_seconds,
    'native_base':receipt['export']['legacy_base']['native_base'],
    'native_receipt_identity_sha256':receipt['executor_identity_sha256'],
    'repeat_receipt_identity_sha256':repeated_receipt['executor_identity_sha256']}
   if target is None:
    dense,_=ctx._legacy(ctx.frame.source_rgb,old.normalize(calls))
    row['dense_operator_reference_error_v4']=code_errors(old_native,dense)
    row['dense_operator_reference_error_v6']=code_errors(native,dense)
    del dense
   else:
    row['human_final_de00_v4']=de00(old_native,target);row['human_final_de00_v6']=de00(native,target)
   row['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
   report['rows'].append(row)
   (a.output/'report.json').write_text(json.dumps(report,sort_keys=True,allow_nan=False))
   (a.output/(name+'_'+label+'_receipt.json')).write_text(json.dumps(receipt,sort_keys=True,allow_nan=False))
   print(json.dumps({k:v for k,v in row.items() if k not in {'native_base'}}),flush=True)
   del ctx,nctx,old_native,native,repeated;gc.collect()
 report['all_canonical_exact']=all(r['canonical_exact_v4'] and r['canonical_exact_v5'] for r in report['rows'])
 report['all_native_repeat_exact']=all(r['native_repeat_exact'] for r in report['rows'])
 report['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 (a.output/'report.json').write_text(json.dumps(report,sort_keys=True,allow_nan=False))


if __name__=='__main__':main()
