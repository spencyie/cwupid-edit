"""Versioned colour-picker frame adapter including mirrored EXIF orientations.

The shared frozen geometry helper supports only rotations. Preserve its crop,
straighten and Upright mapping, then apply all eight EXIF display orientations.
Only picker UI positions are remapped; colour model values are never changed.
"""
from range_check import frame as original_frame

def orient(o,a,b):
    return {1:(a,b),2:(1-a,b),3:(1-a,1-b),4:(a,1-b),5:(b,a),6:(1-b,a),7:(1-b,1-a),8:(b,1-a)}[o]

class PickerFrame:
    def __init__(self,cf):
        self.base=original_frame(cf);self.orientation=self.base.o;self.base.o=1
    def map(self,u,v):
        return orient(self.orientation,*self.base.map(u,v))

frame=PickerFrame
