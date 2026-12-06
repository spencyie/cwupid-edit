"""Compare recovered normalization with unchanged kernel; calibrate only on old data."""
from range_v4.fit import *
from range_v4.image_io import load_input
from range_v4.normalization import normalised_lab
from common import SSD

def main():
 manifest=json.loads((HERE/'development_manifest.json').read_text());splits={r['family']:r['split'] for r in manifest['families']};paths={}
 for name in ['XRS2','XRF2_dev','XRF2_test','XRF3_test']:
  for j in json.loads((SSD/'jobs'/f'{name}_manifest.json').read_text())['jobs']:
   if j['domain']=='jpg' and j['kind']=='noop':paths[j['family']]=j['path']
 configs=[dict(stats_width=w,rgb_stretch='prophoto',clip_fraction=p,method=m) for w,p,m in itertools.product([128,192,256],[0,1/4096],['BILINEAR','BOX'])];samples=[[] for n in configs]
 for f in families():
  ms=[rm.parse(r['xml']) for r in f['rows']];counts={i:sum(m['sample_type']==i for m in ms) for i in [0,1]}
  for n,ss in zip(configs,samples):
   inputs=load_input(paths[f['family']],stats_max_side=n['stats_width'],method=n['method']);x=normalised_lab(inputs['rgb'],statistics_rgb=inputs['statistics_rgb'],colour_space=inputs['colour_space'],**n)
   assert x.shape[:2]==f['before'].shape[:2]
   for r,m in zip(f['rows'],ms):
    ix=np.flatnonzero(r['valid'])[::192];wt=1/np.sqrt(max(len(ix)*counts[m['sample_type']],1));ss.append((x.reshape(-1,3)[ix],m,r['raw'].ravel()[ix],r['jpg'].ravel()[ix],wt,f['family'],splits[f['family']]))
 print('features ready',len(samples[0]),flush=True);out=[]
 for i,(n,ss) in enumerate(zip(configs,samples)):
  for fitted in [False,True]:
   p0=np.zeros(7)
   def fun(p):return np.r_[np.concatenate([(predict(x,m,p)-jpg)*wt for x,m,raw,jpg,wt,fid,spl in ss if spl=='fit']),.01*p]
   fit=least_squares(fun,p0,max_nfev=60,bounds=([np.log(.85)]*3+[-.08]*3+[np.log(.8)],[np.log(1.15)]*3+[.08]*3+[np.log(1.2)]),loss='soft_l1',f_scale=.03) if fitted else None
   p=fit.x if fitted else p0
   row=dict(index=len(out),structure=i,fitted=fitted,normalisation=n,scale=np.exp(p[:3]).tolist(),offset=p[3:6].tolist(),response_gamma=float(np.exp(p[6])),width_base=.2,width_amount=.8,objective='same-domain Lightroom JPEG effects; 95 old families, family/type balanced',validation=summarise(ss,p,'val'),all_development=summarise(ss,p,'all'))
   out.append(row);(HERE/'recovered_candidates.json').write_text(json.dumps(out,indent=2)+'\n');print(row['index'],n,fitted,row['validation'],flush=True)
if __name__=='__main__':main()
