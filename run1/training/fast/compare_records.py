"""Compare two directories of compiled records field by field (same indices).

Used to validate cpu_capture (tiny decoder, CPU) against gpu_parity records
(original strict GPU path). Reference losses differ by construction (they come
from different decoders) and are not compared.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

SKIP = {'reference_sft_loss', 'reference_whole_log_prob', 'pixels_match', 'pixels_error', 'capture',
        'pixel_values_bf16'}


def main(a, b):
    a, b = Path(a), Path(b)
    shared = sorted(set(p.name for p in a.glob('0*.pkl')) & set(p.name for p in b.glob('0*.pkl')))
    mismatches = []
    for name in shared:
        x, y = pickle.loads((a / name).read_bytes()), pickle.loads((b / name).read_bytes())
        for key in sorted((set(x) | set(y)) - SKIP):
            if key not in x or key not in y:
                mismatches.append((name, key, 'missing'))
                continue
            u, v = x[key], y[key]
            same = (np.array_equal(u, v) if isinstance(u, np.ndarray) else u == v)
            if not same:
                mismatches.append((name, key, 'differs'))
    print('compared', len(shared), 'records; mismatching fields', len(mismatches))
    for item in mismatches[:40]:
        print(*item)
    return 0 if shared and not mismatches else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:3]))
