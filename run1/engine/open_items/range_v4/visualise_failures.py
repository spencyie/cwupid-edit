"""Deterministic before/LR-raw/LR-JPEG/v1/v4/error contact sheets for completed evaluation."""
import json,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2])]
import numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from range_v4 import evaluate as ev, decoder
from range_v4.fresh_benchmark import families
from common import SSD

def fmt(v):return f'{v:.3f}' if v is not None else 'undefined'

def main(split):
 result=json.loads((ev.HERE/f'{split}_results.json').read_text());rows=sorted(result['rows'],key=lambda r:r['v4']['mae']-r['lightroom_jpg']['mae'],reverse=True)[:3];ids=list(range(len(rows)))
 area=sorted([r for r in rows if r['sample_type']==1],key=lambda r:r['v4']['mae']);selected=[]
 for r in [rows[i] for i in ids]:
  key=(r['family'],r['mask'])
  if key not in selected:selected.append(key)
 config=json.loads((ev.HERE/'model.json').read_text());old=json.loads((ev.HERE.parent/'range_model.json').read_text());out=SSD/'range_v4'/f'{split}_failure_visuals';out.mkdir(exist_ok=True);panels=[];index=[]
 for f in families(split):
  for rr in f['rows']:
   key=f['family'],rr['job']['mask']
   if key not in selected:continue
   record=next(r for r in rows if (r['family'],r['mask'])==key);v1=ev.legacy.weight_map(rr['xml'],f['before'],old);v4=decoder.weight_map_file(rr['xml'],f['source_path'],config,height=f['before'].shape[0])
   def gray(x):return Image.fromarray(np.round(np.clip(x,0,1)*255).astype(np.uint8)).convert('RGB')
   images=[Image.fromarray(f['before']),gray(rr['raw']),gray(rr['jpg']),gray(v1),gray(v4),gray(np.abs(v4-rr['raw'])*3)]
   labels=['Before','Lightroom raw','Lightroom JPEG',f'V1 MAE {record["v1"]["mae"]:.4f}',f'V4 MAE {record["v4"]["mae"]:.4f}','3x absolute error']
   panel=Image.new('RGB',(1680,360),'#f1f1f1');d=ImageDraw.Draw(panel)
   d.text((10,8),f'{key[0]}  mask {key[1]}  {"point" if record["sample_type"]==0 else "area"}  corr V1 {fmt(record["v1"]["corr"])} / V4 {fmt(record["v4"]["corr"])}',fill='black')
   for i,(im,label) in enumerate(zip(images,labels)):
    im.thumbnail((276,302));panel.paste(im,(280*i+(280-im.width)//2,48+(302-im.height)//2));d.text((280*i+8,30),label,fill='black')
   panels.append((selected.index(key),panel));index.append(record)
 panels.sort(key=lambda r:r[0]);pages=[]
 for offset in range(0,len(panels),3):
  page=Image.new('RGB',(1680,360*len(panels[offset:offset+3])),'white')
  for i,(_,p) in enumerate(panels[offset:offset+3]):page.paste(p,(0,360*i))
  p=out/f'page_{1+offset//3}.png';page.save(p);pages.append(str(p))
 (out/'index.json').write_text(json.dumps({'selection':'Three largest V4-minus-Lightroom-JPEG MAE deficits, diagnostic only','rows':index,'pages':pages},indent=2)+'\n');print(json.dumps(pages),flush=True)
if __name__=='__main__':main(sys.argv[1])
