"""Complete-batch capture audit, independent of quality metrics."""
import datetime
import hashlib
import json
import sys
from pathlib import Path
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
from common import SSD
from range_v4.evaluate import HERE, verify_freeze


def main():
    frozen = verify_freeze()
    manifest = SSD / 'jobs/XRF4_test_manifest.json'
    receipt = SSD / 'out/XRF4_test_manifest_receipts.json'
    jobs = json.loads(manifest.read_text())['jobs']
    records = json.loads(receipt.read_text())
    assert len(jobs) == 218 and set(records) == {j['job'] for j in jobs}
    outputs, dimensions, times = [], {}, []
    for job in jobs:
        r = records[job['job']]
        assert r['source'] == job['path']
        assert r['source_sha256'] == job['source_sha256']
        for path, field in [('source', 'source_sha256'), ('output', 'sha256')]:
            assert hashlib.sha256(Path(r[path]).read_bytes()).hexdigest() == r[field]
        with Image.open(r['output']) as im:
            im.load()
            assert im.format == 'JPEG' and min(im.size) > 0
            dimensions[job['job']] = list(im.size)
        outputs.append(r['output'])
        times.append(Path(r['output']).stat().st_mtime)
    assert len(set(outputs)) == 218
    log = (SSD / 'out/XRF4_test_run.log').read_text()
    out = {'verified_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'manifest': str(manifest), 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
           'receipts': str(receipt), 'receipts_sha256': hashlib.sha256(receipt.read_bytes()).hexdigest(),
           'jobs': len(jobs), 'sources_hash_verified': len(jobs), 'outputs_hash_verified': len(jobs),
           'outputs_fully_decoded': len(jobs), 'unique_output_paths': len(set(outputs)),
           'request_retries': log.count('retry '), 'skips': log.count('SKIPPED'),
           'disk_guard_stops': log.count('RuntimeError: Refusing to render'),
           'max_bridge_attempts': max(r.get('attempts', 1) for r in records.values()),
           'late_export_recoveries': sum(bool(r.get('recovered_late_export')) for r in records.values()),
           'freeze_hashes_matched': len(frozen['sha256']), 'freeze_utc': frozen['created_utc'],
           'earliest_output_mtime_utc': datetime.datetime.fromtimestamp(min(times), datetime.timezone.utc).isoformat(),
           'latest_output_mtime_utc': datetime.datetime.fromtimestamp(max(times), datetime.timezone.utc).isoformat(),
           'output_dimensions': dimensions}
    assert out['request_retries'] == 0 and out['skips'] == 0
    (HERE / 'capture_verification.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k:v for k,v in out.items() if k != 'output_dimensions'}, indent=2))

if __name__ == '__main__':
    main()
