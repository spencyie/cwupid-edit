"""Attribute idle GPU time to trainer phases from one CPU+CUDA chrome trace.

The GPU is idle whenever no kernel/copy is executing. Each idle instant is
charged to the phase span (``ph_*`` record_function on the main thread) that
the CPU was inside at that instant, so the table answers "what was Python
doing while the GPU waited". CPU-op tracing inflates launch cost, so use the
split, not the absolute busy fraction (that comes from the CUDA-only profile).
"""
from __future__ import annotations

import bisect
import json
from collections import Counter, defaultdict
from pathlib import Path

GPU_CATEGORIES = ('kernel', 'gpu_memcpy', 'gpu_memset')
RUNTIME_CATEGORIES = ('cuda_runtime', 'cuda_driver')


def attribute_trace(trace_path, *, top=25):
    events = [e for e in json.loads(Path(trace_path).read_text())['traceEvents'] if e.get('ph') == 'X']
    phases = sorted((e['ts'], e['ts'] + e.get('dur', 0), e['name']) for e in events
                    if e.get('cat') == 'user_annotation' and e['name'].startswith('ph_'))
    if not phases:
        return {'error': 'no phase spans in trace'}
    starts = [p[0] for p in phases]

    def phase_at(ts):
        i = bisect.bisect_right(starts, ts) - 1
        return phases[i][2] if i >= 0 and ts < phases[i][1] else 'outside_phases'

    busy, gaps = [], []
    last_name = None
    for a, b, name in sorted((e['ts'], e['ts'] + e.get('dur', 0), e['name']) for e in events
                             if e.get('cat') in GPU_CATEGORIES):
        if busy and a <= busy[-1][1]:
            if b >= busy[-1][1]:
                last_name = name
            busy[-1][1] = max(busy[-1][1], b)
        else:
            if busy:
                gaps.append((busy[-1][1], a, last_name, name))
            busy.append([a, b])
            last_name = name
    window = (phases[0][0], phases[-1][1])
    rows = defaultdict(lambda: {'wall_s': 0., 'gpu_busy_s': 0., 'spans': 0})
    j = 0
    for a, b, name in phases:
        row = rows[name]
        row['wall_s'] += (b - a) / 1e6
        row['spans'] += 1
        while j < len(busy) and busy[j][1] <= a:
            j += 1
        k = j
        while k < len(busy) and busy[k][0] < b:
            row['gpu_busy_s'] += (min(b, busy[k][1]) - max(a, busy[k][0])) / 1e6
            k += 1
    gpu_names, runtime, cpu_ops, sync_s = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), Counter()
    cpu_time = defaultdict(Counter)
    for e in events:
        cat = e.get('cat')
        if cat in RUNTIME_CATEGORIES:
            phase = phase_at(e['ts'])
            runtime[phase][e['name']] += 1
            if 'ynchronize' in e['name']:
                sync_s[phase] += e.get('dur', 0) / 1e6
        elif cat == 'cpu_op':
            phase = phase_at(e['ts'])
            cpu_ops[phase][e['name']] += 1
            cpu_time[phase][e['name']] += e.get('dur', 0) / 1e6
        elif cat in ('gpu_memcpy', 'gpu_memset'):
            gpu_names[phase_at(e['ts'])][e['name']] += 1
    total = (window[1] - window[0]) / 1e6
    busy_total = sum(min(b, window[1]) - max(a, window[0]) for a, b in busy if b > window[0] and a < window[1]) / 1e6
    out = {'window_s': total, 'gpu_busy_s': busy_total, 'gpu_idle_s': total - busy_total,
           'note': 'CPU-op tracing inflates launch cost; use the split', 'phases': {}}
    covered = 0.
    for name, row in sorted(rows.items(), key=lambda kv: -(kv[1]['wall_s'] - kv[1]['gpu_busy_s'])):
        idle = row['wall_s'] - row['gpu_busy_s']
        covered += row['wall_s']
        launches = sum(n for k, n in runtime[name].items() if 'aunch' in k)
        out['phases'][name] = {
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()},
            'gpu_idle_s': round(idle, 4), 'share_of_idle': round(idle / max(total - busy_total, 1e-9), 4),
            'kernel_launches': launches, 'blocked_in_sync_s': round(sync_s[name], 4),
            'runtime_calls': dict(runtime[name].most_common(6)),
            'gpu_copies': dict(gpu_names[name].most_common(4)),
            'cpu_ops_by_count': [[k, n, round(cpu_time[name][k], 4)] for k, n in cpu_ops[name].most_common(top)]}
    out['outside_phases_s'] = round(total - covered, 4)
    # Idle gaps grouped by the CPU phase they fall in and the kernel that ends
    # the gap (what the GPU was waiting to be given), largest total first.
    by_next, sizes = defaultdict(lambda: [0., 0]), Counter()
    for a, b, before, after in gaps:
        if b <= window[0] or a >= window[1]:
            continue
        key = (phase_at((a + b) / 2), _short(after))
        by_next[key][0] += (b - a) / 1e6
        by_next[key][1] += 1
        width = b - a
        sizes['<5us' if width < 5 else '5-20us' if width < 20 else '20-100us' if width < 100 else
              '100us-1ms' if width < 1000 else '>=1ms'] += width / 1e6
    out['idle_by_next_kernel'] = [[phase, name, round(s, 4), n] for (phase, name), (s, n)
                                  in sorted(by_next.items(), key=lambda kv: -kv[1][0])[:top]]
    out['idle_by_gap_size_s'] = {k: round(v, 4) for k, v in sizes.items()}
    return out


def _short(name, width=90):
    name = name or '?'
    return name if len(name) <= width else name[:width] + '...'



if __name__ == '__main__':
    import sys
    print(json.dumps(attribute_trace(sys.argv[1]), indent=1))
