"""Inspect airlight color failures before freezing the deployable variant."""
import cv2,numpy as np
import trial,trial_v2 as v2
from preview import cell
def main():
 cv2.setNumThreads(1);rows=[]
 for pid,x in trial.photos(size=512):
  if pid not in ['0abace9c_jpeg','05e9f3cc_jpeg','0023f7af_jpeg','096aa7e0_jpeg','0355bc71_jpeg']:continue
  items=[cell(x,pid+' original')]
  for name in ['neutral_white','bright_neutral_mix','floor_neutral_mix','dual_vector']:
   items.append(cell(v2.analyze(x,name).apply(90),name+' +90'))
  rows.append(np.hstack(items))
 cv2.imwrite(str(trial.ROOT/'airlight_alternatives.jpg'),cv2.cvtColor(np.vstack(rows),cv2.COLOR_RGB2BGR))
if __name__=='__main__':main()
