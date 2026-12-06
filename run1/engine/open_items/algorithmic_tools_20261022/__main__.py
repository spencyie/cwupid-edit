"""CLI: python -m algorithmic_tools_20261022 INPUT OUTPUT --dehaze 60 --clarity 30."""
import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np
from .renderer import render,TOOLS

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--dehaze',type=float,default=0);parser.add_argument('--clarity',type=float,default=0)
    parser.add_argument('--mask',type=Path,help='Optional single-channel uint8/uint16 mask, same dimensions as image')
    parser.add_argument('--receipt',type=Path)
    args=parser.parse_args()
    if args.output.suffix.lower()!='.png':parser.error('output must be a PNG')
    if args.output.resolve()==args.input.resolve():parser.error('input and output must differ')
    receipt_path=args.receipt or args.output.with_suffix('.receipt.json')
    if args.output.exists() or receipt_path.exists():parser.error('output and receipt must not already exist')
    if receipt_path.resolve() in {args.input.resolve(),args.output.resolve()} or (args.mask and receipt_path.resolve()==args.mask.resolve()):parser.error('receipt must be separate from input, output and mask')
    buf=np.frombuffer(args.input.read_bytes(),np.uint8);bgr=cv2.imdecode(buf,cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.ndim!=3 or bgr.shape[-1]!=3 or bgr.dtype not in [np.uint8,np.uint16]:parser.error('input must be a decoded three-channel uint8/uint16 image')
    image=bgr[...,::-1].astype(np.float32)/np.iinfo(bgr.dtype).max
    mask=None
    if args.mask:
        m=cv2.imdecode(np.frombuffer(args.mask.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
        if m is None or m.ndim!=2 or m.dtype not in [np.uint8,np.uint16]:parser.error('mask must be uint8/uint16 grayscale')
        mask=m.astype(np.float32)/np.iinfo(m.dtype).max
    actions=[{'tool':name,'version':TOOLS[name].VERSION,'strength':getattr(args,name),**({'mask':mask} if mask is not None else {})} for name in ['dehaze','clarity']]
    out,receipt=render(image,actions)
    receipt.update({'input_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),'input_assumption':'sRGB; no ICC or orientation conversion','output_quantization':'uint16 PNG'})
    encoded=cv2.imencode('.png',np.rint(out[...,::-1]*65535).astype(np.uint16))[1].tobytes()
    receipt['output_sha256']=hashlib.sha256(encoded).hexdigest()
    # Exclusive creation preserves existing artifacts; no overwrite flag.
    with args.output.open('xb') as f:f.write(encoded)
    with receipt_path.open('x') as f:f.write(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'receipt':str(receipt_path)}))
if __name__=='__main__':main()
