"""Dense chart tomography with neutral recorded normalization, development only."""
from probes import *

def build():
 old=json.loads((SSD/'jobs/XR3_manifest.json').read_text())['jobs'];src=next(j for j in old if j['group']=='chart');body=Path(src['path']).read_bytes();jobs=[]
 meta={'RGBMin':np.zeros(3),'RGBMax':np.ones(3),'LabMin':np.zeros(3),'LabMax':np.ones(3),'LumEq':np.array([[0.,0.],[1.,1.]])};extra=metadata_xml(meta)
 for i,c in enumerate(itertools.product([.2,.5,.8],repeat=3)):
  if c==(.5,.5,.5):continue # Already captured in XR4, immutable old source and reference.
  data=jpeg_packet(body,with_children(minimal_packet({'WhiteBalance':'As Shot'}),rc.correction(rc.points([(*c,.5,.5)],.8))+extra))[0];p=JOBS/f'XR4I_chart_{i:02d}.jpg'
  if p.exists():assert p.read_bytes()==data
  else:p.write_bytes(data)
  jobs.append(dict(job=p.name,path=str(p),source_sha256=__import__('hashlib').sha256(data).hexdigest(),group='chart',variant=f'point_{i}',centre=c))
 data=json.dumps(dict(purpose='Old chart only; all recorded normalization set to identity to measure upstream JPEG tone/colour conversion independently',jobs=jobs),indent=2)+'\n';man=SSD/'jobs/XR4I_manifest.json'
 if man.exists():assert man.read_text()==data
 else:man.write_text(data)
 print(len(jobs),'jobs',flush=True)
if __name__=='__main__':build()
