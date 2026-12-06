"""Bounded public processor/tokenizer download at an immutable model revision.

Adopted design §Architecture and runtime: Qwen3.5-4B, not the historical
Qwen3-VL context proof. No weights or remote inference are requested here.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

MODEL = 'Qwen/Qwen3.5-4B'
REVISION = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
ALLOWED = {'config.json', 'tokenizer_config.json', 'tokenizer.json', 'vocab.json', 'merges.txt',
    'chat_template.jinja', 'preprocessor_config.json', 'video_preprocessor_config.json', 'LICENSE'}


def download_pin(directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    url = f'https://huggingface.co/api/models/{MODEL}/revision/{REVISION}'
    with urllib.request.urlopen(url, timeout=30) as response:
        raw = response.read(2**21+1)
    if len(raw) > 2**21:
        raise ValueError('bounded model metadata response exceeded')
    metadata = json.loads(raw)
    if metadata.get('sha') != REVISION or not ALLOWED <= {s['rfilename'] for s in metadata['siblings']}:
        raise ValueError('immutable model revision or complete processor files differ')
    (root/'model_metadata_at_pin.json').write_bytes(raw)
    receipt = {'model': MODEL, 'revision': REVISION, 'metadata_url': url,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'files': {},
        'license_metadata': metadata.get('cardData', {}).get('license'),
        'scope': 'public tokenizer/processor/config/license only; no weights, inference or training'}
    total = 0
    for name in sorted(ALLOWED):
        link = f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}'
        with urllib.request.urlopen(link, timeout=30) as response:
            data = response.read(32*2**20+1)
        # Engineering network bounds, not model/program support limits.
        total += len(data)
        if len(data) > 32*2**20 or total > 64*2**20:
            raise ValueError('bounded public tokenizer metadata allowance exceeded')
        (root/name).write_bytes(data)
        receipt['files'][name] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'url': link}
    receipt['total_bytes'] = total
    (root/'pin_receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')
    return receipt


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    result = download_pin(parser.parse_args().out)
    print(json.dumps({'model': result['model'], 'revision': result['revision'], 'total_bytes': result['total_bytes']}))
