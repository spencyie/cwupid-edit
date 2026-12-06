"""32-bin CDF with four fixed binomial smoothing passes, on old probes only."""
from metadata_diagnostics import *
import range_masks as rm

def equalisation_curve(L):
 n=L.size;h,_=np.histogram(np.minimum(L,np.nextafter(1.,0)),32,range=(0,1));cdf=np.cumsum(h)/max(n-1,1);knots=np.r_[0,(np.arange(32)+.5)/32,1];values=np.r_[0,cdf,1];grid=np.linspace(0,1,33)
 for i in range(4):
  v=np.interp(grid,knots,values);v[1:-1]=.25*v[:-2]+.5*v[1:-1]+.25*v[2:];v[[0,-1]]=[0,1];knots,values=grid,v
 return knots,values

def run():
 out=[]
 for g in ['chart','051907ac','561ab1d9','3f8b4e7a']:
  z=np.load(P/'range_v2'/f'tomography_{g}.npz');good=z['valid']&(z['error']<.01)&np.isfinite(z['coords']).all(-1);res=[];im=Image.fromarray(z['source'])
  for width,stretch in itertools.product([64,128,192,256,384],[False,True,'linear']):
   x=rm.normalised_lab(z['source'],rgb_stretch=stretch,space='d50',equalise=False);small=np.asarray(im.resize((width,round(width*im.height/im.width)),Image.Resampling.LANCZOS));s=rm.normalised_lab(small,rgb_stretch=stretch,space='d50',equalise=False)
   x[...,0]=np.interp(x[...,0],*equalisation_curve(s[...,0]));x=rc.read_patches(x*255) if g=='chart' else x
   err=np.mean(abs(x[good]-z['coords'][good]),axis=0);res.append(dict(width=width,stretch=stretch,mae=err.tolist(),total=float(err.mean())))
  res.sort(key=lambda r:r['total']);out.append(dict(group=g,results=res));print(g,res[:5],flush=True)
 (HERE/'smoothing_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
