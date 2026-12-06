import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parent
REPLAY = R / 'lightroom_replay_qualification_20261014'
RB = REPLAY / 'review_batch'
PILOT = R / 'lightroom_extraction_pilot_20261011'
# The study root (jobs/ manifests, out/ receipts). LR_STUDY_ROOT points a machine without the study SSD (the burner)
# at its own folder with the same layout.
SSD = Path(os.environ.get('LR_STUDY_ROOT', '/path/to/cwupid_units_translation_20261016')).expanduser()
sys.path.insert(0, str(REPLAY))
sys.path.insert(0, str(HERE))
from batch_jpeg_replay import jpeg_packet, dng_packet  # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


def case_files(asset):
    rec = json.loads((PILOT / 'data/records' / f'{asset}.json').read_text())
    files = {f['role']: f for f in rec['files']}
    if 'source_proxy_dng' not in files:
        parent = json.loads((PILOT / 'data/records' / f'{rec["family_id"]}.json').read_text())
        files['source_proxy_dng'] = next(f for f in parent['files'] if f['role'] == 'source_proxy_dng')

    def read(role):
        f = files[role]
        data = (PILOT / f['path']).read_bytes()
        assert sha(data) == f['receipt']['sha256'], role
        return data
    return {'before_jpg': read('preview_before'), 'after_jpg': read('preview_after'),
            'before_xmp': read('preview_before_settings'), 'after_xmp': read('preview_after_settings'),
            'proxy': read('source_proxy_dng'), 'proxy_path': PILOT / files['source_proxy_dng']['path']}


def write_job(name, data):
    p = SSD / 'jobs' / name
    if p.exists():
        assert p.read_bytes() == data, f'job input changed: {p}'
    else:
        p.write_bytes(data)
    return p
