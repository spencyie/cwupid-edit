"""H1: the weight average of a run's last saved judges (H1_PLAN_20261115.md, "Checkpoint averaging").

Every saved judge holds the trainable backbone tensors (the LoRA weights), the heads and the change statistics. The
average is taken tensor by tensor in float32 and cast back; the statistics are the last judge's. All the inputs
must come from one run (same tensors, same shapes).

    python -m training.fast.judge.h1_average --judges JUDGE_u018000.pt JUDGE_u020000.pt ... JUDGE.pt --out JUDGE_avg.pt
"""
from __future__ import annotations

import argparse
import json


def average(states):
    import torch
    first = states[0]
    for s in states[1:]:
        if set(s['backbone']) != set(first['backbone']) or set(s['heads']) != set(first['heads']):
            raise ValueError('the judges do not hold the same tensors')
    out = {'stats': states[-1]['stats'], 'backbone': {}, 'heads': {}}
    for part in ('backbone', 'heads'):
        for name, value in first[part].items():
            if not torch.is_floating_point(value):
                out[part][name] = states[-1][part][name]
                continue
            total = torch.zeros_like(value, dtype=torch.float32)
            for s in states:
                if s[part][name].shape != value.shape:
                    raise ValueError('shape differs for %s' % name)
                total += s[part][name].float()
            out[part][name] = (total / len(states)).to(value.dtype)
    return out


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--judges', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    states = [torch.load(p, map_location='cpu') for p in a.judges]
    torch.save(average(states), a.out + '.tmp')
    import os
    os.replace(a.out + '.tmp', a.out)
    print(json.dumps({'averaged': a.judges, 'out': a.out, 'backbone_tensors': len(states[0]['backbone'])}))


if __name__ == '__main__':
    main()
