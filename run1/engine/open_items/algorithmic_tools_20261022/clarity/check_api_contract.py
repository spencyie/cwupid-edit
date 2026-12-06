"""Small executable contract checks; run on the burner after freezing clarity.py."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import clarity


def main():
    cv2.setNumThreads(1)
    image=np.full((64,64,3),.5,np.float32)
    image[:,32:]=.6
    original=image.copy();mask=np.linspace(0,1,64,dtype=np.float32)[None].repeat(64,axis=0);mask_original=mask.copy()
    results=[]
    for dtype in (np.float32,np.float64):
        x=image.astype(dtype);assert np.array_equal(clarity.apply(x,0),x)
        results.append({'check':f'zero_identity_{dtype.__name__}','passed':True})
    for strength in (-100,100):
        output=clarity.apply(image,strength,mask=np.zeros((64,64),np.float32));assert np.array_equal(output,image)
        full=clarity.apply(image,strength,mask=np.ones((64,64),np.float32));assert np.array_equal(full,clarity.apply(image,strength))
        results.append({'check':f'zero_and_full_mask_{strength}','passed':True})
    clarity.apply(image,75,mask=mask)
    assert np.array_equal(image,original) and np.array_equal(mask,mask_original)
    results.append({'check':'no_input_or_mask_mutation','passed':True})
    invalid=[]
    for strength in (np.nan,np.inf,-np.inf,-101,101):invalid.append((f'strength_{strength}',lambda strength=strength:clarity.apply(image,strength)))
    for value in (np.nan,np.inf,-np.inf,-.01,1.01):
        x=image.copy();x[0,0,0]=value;invalid.append((f'image_{value}',lambda x=x:clarity.apply(x,20)))
        m=mask.copy();m[0,0]=value;invalid.append((f'mask_{value}',lambda m=m:clarity.apply(image,20,mask=m)))
    invalid.extend([('image_shape_2d',lambda:clarity.apply(image[:,:,0],20)),('image_shape_rgba',lambda:clarity.apply(np.zeros((64,64,4),np.float32),20)),('image_shape_1x1',lambda:clarity.apply(np.zeros((1,1,3),np.float32),20)),('mask_wrong_shape',lambda:clarity.apply(image,20,mask=np.zeros((32,32),np.float32)))])
    for name,fn in invalid:
        try:fn()
        except ValueError:results.append({'check':name,'passed':True})
        else:raise AssertionError(f'expected ValueError: {name}')
    source=Path(clarity.__file__)
    result={'version':clarity.VERSION,'default':clarity.DEFAULT,'clarity_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'passed':len(results),'checks':results}
    (source.parent/'api_contract_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
