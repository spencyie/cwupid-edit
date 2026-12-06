"""Read frozen engineering metadata only; never decode before/final images."""
import argparse,json,re,xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
from local_xmp import top_description,CRS
from joint_target_fit_20261023.sources import read,sha_file
from joint_target_fit_20261023.solver import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--selection',required=True);p.add_argument('--sha256',required=True);p.add_argument('--out',required=True);args=p.parse_args()
    if sha_file(args.selection)!=args.sha256:raise ValueError('selection bytes differ')
    selection=read(args.selection);records=[]
    for row in selection['rows']:
        flags=row.get('geometry_and_capability_flags',{});path=Path(row['path'])/'after_xmp.xmp'
        direct=[]
        if path.exists():
            top=top_description(ET.fromstring(path.read_bytes()))
            if top is not None:
                for element in top:
                    if element.tag==CRS+'LensBlur':direct.append({key.rsplit('}',1)[-1]:value for key,value in element.attrib.items()})
        if direct or flags.get('needs_homography') is True:
            records.append({'pair_id':row['pair_id'],'family_id':row['family_id'],'stratum':row.get('stratum'),
                'framing_matches':flags.get('framing_matches'),'needs_homography':flags.get('needs_homography'),
                'top_level_lens_blur':direct,'after_xmp_sha256':sha_file(path) if path.exists() else None,
                'renderer_problems':flags.get('renderer_problems'),'renderer_drops':flags.get('renderer_drops')})
    result={'selection_sha256':args.sha256,'assigned':len(selection['rows']),
        'flags':{key:dict(Counter(str(r.get('geometry_and_capability_flags',{}).get(key)) for r in selection['rows'])) for key in ['framing_matches','needs_homography','renderer_ok','has_local_edits']},
        'mask_kinds':dict(Counter(kind for r in selection['rows'] for kind in r.get('geometry_and_capability_flags',{}).get('local_kinds',[]))),
        'parameter_evidence':records,'scope':'native metadata only; unavailable controls are not proven target impossibility'}
    atomic_json(args.out,result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
