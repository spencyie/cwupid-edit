import copy
import numpy as np
import pytest
from . import operators as op


def ramp(height=47,width=83):
 y,x=np.mgrid[:height,:width].astype(np.float64);u=(x+.5)/width;v=(y+.5)/height
 return np.stack([u,v,.15+.2*u+.3*v],axis=-1).astype(np.float32)


def test_identity_is_exact_and_input_is_not_mutated():
 source=ramp();before=source.copy();result,receipt=op.warp_rgb(source,op.IDENTITY)
 assert np.array_equal(result,source) and result is not source
 result[0,0]=0;assert np.array_equal(source,before)
 assert receipt['identity_exact'] and receipt['original_source_sha256_float32']==receipt['transformed_source_sha256_float32']


def test_projective_warp_follows_analytical_source_coordinate_ramps():
 source=ramp();quad=[[.12,.18],[.84,.09],[.91,.88],[.20,.79]]
 result,receipt=op.warp_rgb(source,quad);h=np.asarray(receipt['mapping']['derived_matrix'])
 y,x=np.mgrid[:source.shape[0],:source.shape[1]].astype(np.float64);x=(x+.5)/source.shape[1];y=(y+.5)/source.shape[0]
 den=h[2,0]*x+h[2,1]*y+h[2,2];u=(h[0,0]*x+h[0,1]*y+h[0,2])/den;v=(h[1,0]*x+h[1,1]*y+h[1,2])/den
 expected=np.stack([u,v,.15+.2*u+.3*v],axis=-1)
 assert np.max(np.abs(result-expected))<1e-7
 assert result.shape==source.shape and not receipt['out_of_input_synthesis']


def test_affine_central_crop_has_declared_canvas_and_corner_mapping():
 source=ramp();quad=[[.25,.25],[.75,.25],[.75,.75],[.25,.75]]
 result,receipt=op.warp_rgb(source,quad);h=np.asarray(receipt['mapping']['derived_matrix'])
 for dest,expected in zip(op.IDENTITY,quad):
  mapped=h@[*dest,1];assert np.max(np.abs(mapped[:2]/mapped[2]-expected))<1e-12
 assert result.shape==source.shape and np.array_equal(source,ramp())


@pytest.mark.parametrize('bad',[
 [],[[0,0],[1,0],[1,1]],[[0,0],[1,0],[1,1],[0,float('nan')]],
 [[0,0],[1,0],[1,1],[0,float('inf')]],[[False,0],[1,0],[1,1],[0,1]],
 [[-.1,0],[1,0],[1,1],[0,1]],[[0,0],[1,1],[1,0],[0,1]],
 [[0,0],[1,0],[.1,.1],[0,1]],[[0,0],[1,0],[1,0],[0,1]],
 [[0,0],[0,1],[1,1],[1,0]],[[0,0],[1,0],[1,1e-12],[0,1e-12]],
])
def test_invalid_reflected_or_ill_conditioned_quads_fail_closed(bad):
 with pytest.raises(op.GeometryInvalid):op.mapping(bad)


def test_banded_execution_is_numerically_identical(monkeypatch):
 source=ramp();quad=[[.1,.1],[.9,.2],[.85,.9],[.05,.8]]
 a,_=op.warp_rgb(source,quad);monkeypatch.setattr(op,'BAND_PIXELS',83)
 b,_=op.warp_rgb(source,quad);assert np.array_equal(a,b)
