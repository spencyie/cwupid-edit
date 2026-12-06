"""Trilaterate chart colours from range responses, independently of RGB-to-Lab assumptions."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import range_chart as rc,range_decode as rd
r,rows=rd.chart_data('XR1');_,extra=rd.chart_data('XR2S');rows+=extra
rows=[t for t in rows if t[2]==.5 and t[4]==0]
rows=list({tuple(t[1]):t for t in rows}.values());cs=np.stack([t[1] for t in rows]);ys=np.stack([t[3] for t in rows])
grid=np.linspace(0,1,10001);ks=(1-grid)**2*(1+2*grid)
x=[];ids=[];errs=[];ws=[];const=[]
for i in range(ys.shape[1]):
 y=ys[:,i];valid=(y>.04)&(y<.96);c=cs[valid];y=y[valid]
 if len(c)<6:continue
 u=np.interp(y,ks[::-1],grid[::-1]);A=np.c_[-2*c,np.ones(len(c)),-u*u]
 p,_,rank,_=np.linalg.lstsq(A,-np.sum(c*c,axis=-1),rcond=None)
 if rank<5 or p[-1]<=0:continue
 x.append(p[:3]);ws.append(p[-1]**.5);errs.append(np.sqrt(np.mean((A@p+np.sum(c*c,axis=-1))**2)));const.append(p[3]-sum(p[:3]**2));ids.append(i)
x=np.array(x);ws=np.array(ws);errs=np.array(errs);const=np.array(const);ids=np.array(ids)
print('rows',len(rows),'points',len(x),'width',np.percentile(ws,[0,10,50,90,100]),'fiterr',np.percentile(errs,[0,50,90,100]),'constraint',np.percentile(const,[0,50,90,100]))
print('COLOURS examples')
for c in [(64,64,64),(128,128,128),(191,191,191),(255,255,255),(255,0,0),(0,255,0),(0,0,255),(128,0,255),(0,128,255)]:
 idx=np.argmin(np.sum((rc.grid_colours()-c)**2,axis=-1));k=np.flatnonzero(ids==idx)
 if len(k):print(rc.grid_colours()[idx],x[k[0]],ws[k[0]],errs[k[0]],const[k[0]])
np.savez_compressed(Path(__file__).parent/'latent_chart.npz',coords=x,width=ws,error=errs,constraint=const,ids=ids)
