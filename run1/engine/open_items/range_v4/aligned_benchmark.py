"""Control-only, lossless orientation adapter around the unchanged frozen benchmark."""
from pathlib import Path
import json
from range_v4.control_alignment import TRANSFORMS
from range_v4.fresh_benchmark import families as original_families
from range_v2 import image_io
from common import SSD

def families(split,verify=True):
    align=json.loads(Path(__file__).with_name('control_alignment.json').read_text())
    transforms={r['family']:TRANSFORMS[r['transform']] for r in align['families']}
    jobs=json.loads((SSD/'jobs/XRF4_test_manifest.json').read_text())['jobs']
    receipts=json.loads((SSD/'out/XRF4_test_manifest_receipts.json').read_text())
    by_path={str(Path(receipts[j['job']]['output']).resolve()):transforms[j['family']] for j in jobs if j['domain']=='raw'}
    original=image_io.open_rgb
    def oriented(path):
        im=original(path)
        method=by_path.get(str(Path(path).resolve())) if isinstance(path,(str,Path)) else None
        return im if method is None else im.transpose(method)
    image_io.open_rgb=oriented
    try:
        yield from original_families(split,verify=verify)
    finally:
        image_io.open_rgb=original
