"""Functional real-photo/native/replay checks; illustrative controls are not labels."""
import argparse,json,time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from action_units_v2 import digest
from algorithmic_tools_20261022.resolution_v2.context import resize,fit_shape,pixel_sha256
from joint_target_fit_20261023.sources import verify,read
from joint_target_fit_20261023.solver import Objective,atomic_json
from training_renderer_io import decode_srgb
import jpath_fast
from .runtime import DetailPolicyRenderer

CASES=[('luma_NR','nr_luminance',{'LuminanceSmoothing':80}),('chroma_NR','nr_colour',{'ColorNoiseReduction':80}),
       ('sharp','sharpen',{'Sharpness':85,'SharpenRadius':1.2,'SharpenDetail':40}),
       ('grain','grain',{'GrainAmount':45,'GrainSize':30,'GrainFrequency':60,'GrainSeed':17}),
       ('blur','blur',{'radius':5,'shape':'disk','boost':.1})]

def main():
 p=argparse.ArgumentParser();p.add_argument('--sources',required=True);p.add_argument('--cfg',required=True);p.add_argument('--models',required=True);p.add_argument('--out',required=True);args=p.parse_args()
 cv2.setNumThreads(1);dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
 renderer=DetailPolicyRenderer(jpath_fast.Fast(args.cfg,args.models));atomic_json(dest/'identity.json',renderer.identity)
 rows=[];canvas=Image.new('RGB',(6*250,3*260),'white');draw=ImageDraw.Draw(canvas)
 for index,folder in enumerate(sorted(Path(args.sources).iterdir())):
  if not (folder/'staging_receipt.json').exists():continue
  assigned=read(folder/'staging_receipt.json');assigned['path']=str(folder);verify(assigned)
  x=decode_srgb(folder/'before.jpg');final=decode_srgb(folder/'final.jpg');ctx=renderer.prepare(x,source_id=assigned['pair_id'])
  target=resize(final,ctx.frame.canonical_rgb.shape[:2]);objective=Objective(target);baseline,_=ctx.render([])
  definition={'op':'mask','params':{'name':'m','spec':{'kind':'polygon','points':[[.52,0],[1,0],[1,1],[.52,1]],'opacity':.55}}}
  predecessor,base_receipt=ctx.render([definition],export=True);mask=ctx._registry({'m':definition['params']['spec']}).native('m')
  outputs=[('source',ctx.frame.canonical_rgb)];records=[];start=time.monotonic()
  for label,op,params in CASES:
   calls=[definition,{'op':op,'params':{**params,'target':'m'}}]
   y,receipt=ctx.render(calls);rl,rlreceipt=ctx.state().step(calls);assert np.array_equal(y,rl)
   assert not np.array_equal(y,baseline),op
   native,nreceipt=ctx.render(calls,export=True);again,repeat_receipt=ctx.render(calls,export=True)
   assert np.array_equal(native,again) and nreceipt==repeat_receipt
   assert np.array_equal(native[mask==0],predecessor[mask==0])
   assert nreceipt['canonical_output_sha256']==receipt['canonical_output_sha256']
   native_layer=nreceipt['layers'][0]['native_export'];assert native_layer['fractional_opacity_bound'] and native_layer['mask_zero_exact']
   returned=np.abs(resize(native,y.shape[:2])-y)*255
   record={'tool':op,'calls':calls,'canonical_sha256':pixel_sha256(y),'native_sha256':pixel_sha256(native),'SFT_RL_exact':True,'repeat_native_exact':True,'mask_zero_exact':True,'soft_opacity_bound':True,'canonical_effect_mean_code':float(np.abs(y-baseline).mean()*255),'human_final_canonical_metrics':objective(y),'return_mean_code':float(returned.mean()),'return_max_code':float(returned.max()),'native_layer':native_layer}
   records.append(record);outputs.append((label,y))
  # Strong local full-detail stack, unchanged controls repeated from original.
  calls=[definition]+[{'op':op,'params':{**params,'target':'m'}} for _,op,params in CASES]
  y,receipt=ctx.render(calls);native,nreceipt=ctx.render(calls,export=True)
  assert np.array_equal(native[mask==0],predecessor[mask==0]) and receipt['canonical_output_sha256']==nreceipt['canonical_output_sha256']
  for column,(label,pixels) in enumerate(outputs):
   image=Image.fromarray(np.rint(np.clip(pixels,0,1)*255).astype(np.uint8));image.thumbnail((250,230));canvas.paste(image,(250*column,260*index+25));draw.text((250*column+3,260*index+4),assigned['family_id'][:7]+' '+label,fill='black')
  row={'family_id':assigned['family_id'],'source_shape':list(x.shape),'controls':'illustrative functionality checks; not inverse fitted/admitted labels','source_staging_receipt_sha256':digest(read(folder/'staging_receipt.json')),'cases':records,'stack':{'calls':calls,'canonical_sha256':receipt['canonical_output_sha256'],'native_sha256':pixel_sha256(native),'layers':nreceipt['layers']},'seconds':time.monotonic()-start};rows.append(row)
  atomic_json(dest/'report.json',{'identity_sha256':digest(renderer.identity),'scope':'three metadata-qualified engineering photographs; real functional/native/replay checks, not target coverage','rows':rows})
  canvas.save(dest/'comparison.jpg',quality=94)
  print(json.dumps({'family':row['family_id'],'tools':len(records),'native_replay':'exact','protection':'exact','max_return_mean_code':max(v['return_mean_code'] for v in records),'max_return_tail_code':max(v['return_max_code'] for v in records),'seconds':row['seconds']}),flush=True)
 return 0

if __name__=='__main__':raise SystemExit(main())
