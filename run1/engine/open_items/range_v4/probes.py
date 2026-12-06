"""Bounded old-source metadata intervention and independently identifiable width probes."""
from metadata_diagnostics import *
from common import jpeg_packet
from xmp_edit import minimal_packet
from mask_check import with_children
JOBS=Path('/path/to/lr_x_20261018/range_v4_jobs')

def metadata_xml(meta):
 attrs=' '.join('crs:'+k+'="'+' '.join(f'{x:.6f}' for x in meta[k])+'"' for k in ['RGBMin','RGBMax','LabMin','LabMax']);curve=''.join('<rdf:li>'+f'{x:.6f} {y:.6f}'+'</rdf:li>' for x,y in meta['LumEq'])
 return '<crs:RangeMaskMapInfo rdf:parseType="Resource"><crs:RangeMaskMapInfo><rdf:Description '+attrs+'><crs:LumEq><rdf:Seq>'+curve+'</rdf:Seq></crs:LumEq></rdf:Description></crs:RangeMaskMapInfo></crs:RangeMaskMapInfo>'

def build():
 JOBS.mkdir(exist_ok=True);out=SSD/'range_v4/processed';out.mkdir(parents=True,exist_ok=True)
 if not (JOBS/'processed').exists():(JOBS/'processed').symlink_to(out,target_is_directory=True)
 old=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];rec=json.loads((SSD/'out/XR3_manifest_receipts.json').read_text());jobs=[]
 for group in ['chart','051907ac','561ab1d9','3f8b4e7a']:
  src=next(j for j in old if j['group']==group and j['variant']=='point_0');body=Path(src['path']).read_bytes();meta=parse(Path(rec[src['job']]['output']).read_bytes())
  variants=[]
  if group=='chart':
   for tag in ['default','recorded','rgb_identity','lab_identity','lum_identity','all_identity']:
    m={k:v.copy() for k,v in meta.items()}
    if tag in ['rgb_identity','all_identity']:m['RGBMin']=np.zeros(3);m['RGBMax']=np.ones(3)
    if tag in ['lab_identity','all_identity']:m['LabMin']=np.zeros(3);m['LabMax']=np.ones(3)
    if tag in ['lum_identity','all_identity']:m['LumEq']=np.array([[0.,0.],[1.,1.]])
    variants.append((tag,(.5,.5,.5),'' if tag=='default' else metadata_xml(m)))
  else:
   variants=[(f'interior_{i}',c,'') for i,c in enumerate([(.5,.5,.5),(.5,.25,.5),(.25,.5,.5)])]
  for tag,c,extra in variants:
   pk=with_children(minimal_packet({'WhiteBalance':'As Shot'}),rc.correction(rc.points([(*c,.5,.5)],.8))+extra);data=jpeg_packet(body,pk)[0];p=JOBS/f'XR4_{group}_{tag}.jpg'
   if p.exists():assert p.read_bytes()==data
   else:p.write_bytes(data)
   jobs.append(dict(job=p.name,path=str(p),source_sha256=__import__('hashlib').sha256(data).hexdigest(),group=group,variant=tag,centre=c))
 man=SSD/'jobs/XR4_manifest.json';data=json.dumps(dict(purpose='Development only, all sources previously observed. Six metadata interventions; nine independent centre probes. Never touches fresh tests.',jobs=jobs),indent=2)+'\n'
 if man.exists():assert man.read_text()==data
 else:man.write_text(data)
 print(len(jobs),'jobs',sum(Path(j['path']).stat().st_size for j in jobs)/2**20,'MiB',flush=True)
if __name__=='__main__':build()
