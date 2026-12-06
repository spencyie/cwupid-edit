"""Resolve orientation using no-op controls only, before any mask quality score.

Enumerate the eight lossless EXIF/dihedral transforms. Rank by grayscale
Pearson correlation against native JPEG no-op at width128, retaining only
aspect-log-error<=0.02 candidates. Require nonidentity correlation>=0.90 and
margin>=0.05 over the next admissible transform. Never inspect mask exports,
change the decoder, omit a family, or introduce a fitted warp.
"""
from pathlib import Path
import sys,json,hashlib,datetime
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2])]
import numpy as np
from PIL import Image
from common import SSD
from range_v4.evaluate import verify_freeze
HERE=Path(__file__).parent
TRANSFORMS={'identity':None,'flip_x':Image.Transpose.FLIP_LEFT_RIGHT,'rotate180':Image.Transpose.ROTATE_180,'flip_y':Image.Transpose.FLIP_TOP_BOTTOM,'transpose':Image.Transpose.TRANSPOSE,'clockwise90':Image.Transpose.ROTATE_270,'transverse':Image.Transpose.TRANSVERSE,'counterclockwise90':Image.Transpose.ROTATE_90}

def main():
 verify_freeze();assert not (HERE/'test_results.json').exists(),'No mask-quality result may predate alignment'
 js=json.loads((SSD/'jobs/XRF4_test_manifest.json').read_text())['jobs'];rs=json.loads((SSD/'out/XRF4_test_manifest_receipts.json').read_text());groups={}
 for j in js:
  if j['kind']=='noop':groups.setdefault(j['family'],{})[j['domain']]=j
 rows=[]
 for fid,cs in sorted(groups.items()):
  rp=Path(rs[cs['raw']['job']]['output']);jp=Path(rs[cs['jpg']['job']]['output']);raw=Image.open(rp).convert('RGB');jpg=Image.open(jp).convert('RGB');size=(128,round(128*jpg.height/jpg.width));target=np.asarray(jpg.convert('L').resize(size,Image.Resampling.LANCZOS),float).ravel();scores=[]
  for name,method in TRANSFORMS.items():
   im=raw if method is None else raw.transpose(method);error=abs(np.log((im.width/im.height)/(jpg.width/jpg.height)))
   if error>.02:continue
   a=np.asarray(im.convert('L').resize(size,Image.Resampling.LANCZOS),float).ravel();corr=float(np.corrcoef(a,target)[0,1]);scores.append(dict(transform=name,corr=corr,aspect_error=float(error)))
  scores.sort(key=lambda r:r['corr'],reverse=True);best=scores[0];margin=best['corr']-scores[1]['corr'];assert best['transform']=='identity' or (best['corr']>=.90 and margin>=.05),(fid,scores)
  rows.append(dict(family=fid,transform=best['transform'],control_corr=best['corr'],margin=margin,candidates=scores,raw_noop=str(rp),raw_noop_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),jpeg_noop=str(jp),jpeg_noop_sha256=hashlib.sha256(jp.read_bytes()).hexdigest()))
 out=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),reason='Frozen scorer correctly stopped on two raw/no-op aspect mismatches; control-only orientation repair, unchanged model/metrics/thresholds, no exclusions',mask_quality_scores_before_alignment=0,controls_only=True,scope='Identical lossless transform applied to every raw export for each family before unchanged resizing/effect extraction',families=rows)
 (HERE/'control_alignment.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps([r for r in rows if r['transform']!='identity'],indent=2));print('identity',sum(r['transform']=='identity' for r in rows),'total',len(rows))
if __name__=='__main__':main()
