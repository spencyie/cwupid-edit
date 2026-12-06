"""Automatic stops and warnings of a long RL run.

Source: HANDOFF_RL_FULL_RUN_20261126.md, part A3, settings 7 and 8 (the session's choices under design review
D11, which the owner left to the session: "I'll let you handle D11"). They are rung A's limits, which
assess_rung_a.py applied after the run (RUNG_A_PASS_RULE.md, "How it is judged", items 1, 2 and 5), turned
into checks the trainer makes after every update:

    the run saves and stops at the next update boundary when
        a loss is not finite;
        a probe is more than 2 widths from the SFT editor (unnarrowed units; November rule R1s);
        the probe's distance per decision averages over 2 nats or exceeds 20 (November rule R2d);
        a sampled decision exceeds 100 nats (November rule S);
        invalid draws exceed 5% over 20 updates;
        any head group's width falls below 0.7 of the start;
        host memory is low;
    and prints a warning line, without stopping, at half of each limit.

What each check reads is the update's own entry (the one written to RL_UPDATES.jsonl), field for field as
assess_rung_a.py read it. Nothing here touches the model or the reward.

PLACEHOLDER values, not given by A3 and chosen here (each can be set with --auto-stop-limits):
    host_available_gib 12    "host memory is low" names no number. 12 GiB is the limit the outside guard of
                             both pilot rungs used (memguard.sh: "available host memory falls below 12 GiB").
    "half of each limit"     for a limit that is a ceiling: half its value. For the width floor (0.7 of the
                             start, where 1.0 is the start): halfway there, 0.85. For host memory: twice the
                             floor. A non-finite loss has no halfway point and no warning.
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

EXIT_CODE = 3                      # the trainer's exit code after an automatic stop
STOP_FILE = 'STOPPED.json'

# A3 setting 7. The names are this module's; each value is the handoff's.
LIMITS = {
    'probe_widths': 2.0,               # a probe is more than 2 widths from the SFT editor
    'probe_kl_mean': 2.0,              # the probe distance per decision averages over 2 nats
    'probe_kl_max': 20.0,              # ... or exceeds 20
    'sampled_decision_nats': 100.0,    # a sampled decision exceeds 100 nats
    'invalid_share': 0.05,             # invalid draws exceed 5%
    'invalid_window': 20,              # ... over 20 updates
    'width_ratio_floor': 0.7,          # any head group's width falls below 0.7 of the start
    'host_available_gib': 12.0,        # PLACEHOLDER (see the module text): host memory is low
    # Not in A3 setting 7: heads whose sampled decisions are warned about and never stop the run. Empty here,
    # so the limits above are the handoff's. The first full run's limits file names coverage_curve_x (the
    # owner's decision of 27 Nov 2026, see _sampled_with_spared_heads).
    'sampled_decision_warn_only_heads': [],
}
CEILINGS = ('probe_widths', 'probe_kl_mean', 'probe_kl_max', 'sampled_decision_nats', 'invalid_share')


def host_available_gib() -> Optional[float]:
    """Available host memory in GiB (Linux: MemAvailable of /proc/meminfo), or None where it cannot be read."""
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    return None


def load_limits(path=None) -> dict:
    """The limits, with a JSON file of limit name -> value laid over them (a test that forces a stop, or a
    later decision). An unknown name is refused."""
    limits = dict(LIMITS)
    if path is not None:
        given = {name: value for name, value in json.loads(Path(path).read_text()).items()
                 if not name.startswith('_')}             # names starting with "_" are notes
        unknown = sorted(set(given) - set(LIMITS))
        if unknown:
            raise ValueError('unknown automatic-stop limits: %s' % ', '.join(unknown))
        limits.update(given)
    return limits


class Stops:
    """After every update: ``check(entry)`` -> {'stop': [...], 'warn': [...]}, each item naming the limit, the
    value seen and where. ``loss(update, value)`` is called when an update's loss has been read (the trainer
    reads it without holding the card, an update or two late).

    probe_heads: {'probe': [head names], 'probe2': [...]}, the heads each probe reports (the run report's
    report[probe]['heads']), as assess_rung_a.py took them.
    """

    def __init__(self, limits: Optional[Mapping[str, float]] = None, *,
                 probe_heads: Optional[Mapping[str, Sequence[str]]] = None,
                 available_gib: Callable[[], Optional[float]] = host_available_gib):
        self.limits = dict(LIMITS if limits is None else limits)
        self.probe_heads = {name: list(heads) for name, heads in (probe_heads or {}).items()}
        self._available = available_gib
        self._terminals = collections.deque(maxlen=int(self.limits['invalid_window']))
        self.pending: list = []           # stops found by ``loss`` between two checks

    # ---- one reading against one limit ---------------------------------------

    def _ceiling(self, out, name, value, update, where):
        if value is None:
            return
        limit = self.limits[name]
        item = {'limit': name, 'value': value, 'limit_value': limit, 'update': update, 'where': where}
        if not math.isfinite(value) or value > limit:
            out['stop'].append(item)
        elif value > limit / 2:
            out['warn'].append(dict(item, warn_above=limit / 2))

    def _sampled_with_spared_heads(self, out, by_kind, tail, spared, update):
        """The sampled-decision limit when some heads only warn.

        The owner's decision of 27 Nov 2026, after stage 1 of the first full run stopped itself at update 971
        on a 121-nat decision of coverage_curve_x (the curves tool's point layout; RUN_LOG.md of
        exe/work/rl-fullrun-20261127): "Warn, keep going": for curve point-layout decisions only, the 100-nat
        line becomes a logged warning; every other stop stays, the 100-nat stop for all other decisions
        included. That decision is one draw of many on/off point choices whose log-probabilities add, so 100
        nats means less for it than for a single choice.

        Each law kind is read by itself (the entry's largest decision per kind is complete). A kind's largest
        decision is spared the stop only when the update's own attribution (tail.top_decisions, the ten
        largest decisions with their heads) names it as a decision of a spared head. A largest decision the
        attribution does not name, and every decision of another head (top_decisions and tail.by_head), is
        held to the stop as ever."""
        top = [t for t in tail.get('top_decisions') or () if t.get('d') is not None]
        heads = tail.get('by_head') or ()
        limit = self.limits['sampled_decision_nats']
        for kind, value in sorted(by_kind.items()):
            named = [t for t in top if t.get('kind') == kind]
            mine = [abs(t['d']) for t in named if t.get('head') in spared]
            others = [(abs(t['d']), t.get('head')) for t in named if t.get('head') not in spared]
            others += [(h['max_abs_d'], h.get('head')) for h in heads
                       if h.get('kind') == kind and h.get('head') not in spared and h.get('max_abs_d') is not None]
            attributed = (bool(mine) and math.isfinite(value) and all(math.isfinite(v) for v in mine)
                          and max(mine) >= value - 1e-6 * max(1., abs(value)))
            if not attributed:
                largest = max(named, key=lambda t: abs(t['d']))['head'] if named else None
                self._ceiling(out, 'sampled_decision_nats', value, update,
                              'a %s decision' % kind + (' (largest named: %s)' % largest if largest else ''))
                continue
            if value > limit / 2:
                head = max((t for t in named if t.get('head') in spared), key=lambda t: abs(t['d']))['head']
                out['warn'].append({'limit': 'sampled_decision_nats', 'value': value, 'limit_value': limit,
                                    'update': update, 'warn_above': limit / 2, 'warn_only_head': head,
                                    'over_the_stop_limit': value > limit,
                                    'where': 'a %s decision of %s (this head warns and does not stop)' % (kind, head)})
            if others:
                worst, head = max(others, key=lambda pair: (not math.isfinite(pair[0]), pair[0]))
                self._ceiling(out, 'sampled_decision_nats', worst, update, 'a %s decision of %s' % (kind, head))

    def loss(self, update: int, value: Optional[float]) -> Optional[dict]:
        """A loss that is not finite stops the run at the next update boundary."""
        if value is None or math.isfinite(value):
            return None
        item = {'limit': 'loss_finite', 'value': repr(value), 'limit_value': 'finite', 'update': update,
                'where': 'the loss of update %d' % update}
        self.pending.append(item)
        return item

    def check(self, entry: Mapping[str, Any]) -> dict:
        out = {'stop': list(self.pending), 'warn': []}
        self.pending = []
        update = entry.get('update')
        held = entry.get('status') == 'HELD_DISCARDED'
        if entry.get('loss') is not None and not math.isfinite(entry['loss']):
            out['stop'].append({'limit': 'loss_finite', 'value': repr(entry['loss']), 'limit_value': 'finite',
                                'update': update, 'where': 'the loss of update %s' % update})
        # ---- the probes: fixed human edits scored by the actor against the frozen reference
        for probe in ('probe', 'probe2'):
            summary = entry.get(probe)
            if not summary:
                continue
            widths = [(summary[head]['distance_unnarrowed_sigma_mean'], head)
                      for head in self.probe_heads.get(probe, ())
                      if summary.get(head) and summary[head].get('decisions')]
            if widths:
                value, head = max(widths, key=lambda pair: (not math.isfinite(pair[0]), pair[0]))
                self._ceiling(out, 'probe_widths', value, update, '%s, head %s' % (probe, head))
            kl = summary.get('exact_kl_per_decision_of_trace') or {}
            self._ceiling(out, 'probe_kl_mean', kl.get('mean'), update, probe)
            self._ceiling(out, 'probe_kl_max', kl.get('max'), update, probe)
        # ---- the sampled edits
        tail = entry.get('tail')
        if tail and not held:
            by_kind = tail.get('decision_abs_max_by_kind') or {}
            spared = set(self.limits.get('sampled_decision_warn_only_heads') or ())
            if by_kind and spared:
                self._sampled_with_spared_heads(out, by_kind, tail, spared, update)
            elif by_kind:
                kind = max(by_kind, key=lambda k: (not math.isfinite(by_kind[k]), by_kind[k]))
                top = (tail.get('top_decisions') or [{}])[0]
                where = 'a %s decision' % kind + (' (largest named: %s, %s)' % (top.get('head'), top.get('operation'))
                                                  if top.get('head') else '')
                self._ceiling(out, 'sampled_decision_nats', by_kind[kind], update, where)
        terminals = entry.get('terminals')
        if terminals:
            self._terminals.append((int(terminals.get('invalid', 0)), int(sum(terminals.values()))))
            if len(self._terminals) == self._terminals.maxlen:
                draws = sum(total for _, total in self._terminals)
                if draws:
                    self._ceiling(out, 'invalid_share', sum(bad for bad, _ in self._terminals) / draws, update,
                                  'the last %d updates' % self._terminals.maxlen)
        # ---- widths against the start, sampled edits and replay edits
        floor = self.limits['width_ratio_floor']
        halfway = 1.0 - (1.0 - floor) / 2
        for where, ratios in (('sampled edits', entry.get('width_ratio')),
                              ('replay edits', (entry.get('replay') or {}).get('width_ratio'))):
            for group, row in (ratios or {}).items():
                ratio = (row or {}).get('ratio')
                if ratio is None:
                    continue
                item = {'limit': 'width_ratio_floor', 'value': ratio, 'limit_value': floor, 'update': update,
                        'where': '%s, head group %s' % (where, group)}
                if not math.isfinite(ratio) or ratio < floor:
                    out['stop'].append(item)
                elif ratio < halfway:
                    out['warn'].append(dict(item, warn_below=halfway))
        # ---- the host
        available = self._available()
        if available is not None:
            floor = self.limits['host_available_gib']
            item = {'limit': 'host_available_gib', 'value': available, 'limit_value': floor, 'update': update,
                    'where': 'available host memory'}
            if available < floor:
                out['stop'].append(item)
            elif available < 2 * floor:
                out['warn'].append(dict(item, warn_below=2 * floor))
        return out


def weights_usable(stops: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a checkpoint written at this stop is worth its 52 GB: not after a loss that was not finite
    (the optimizer step that followed it has put that into the weights)."""
    return not any(item['limit'] == 'loss_finite' for item in stops)


def write_stop(out_dir, *, update: int, stops: Sequence[Mapping[str, Any]], checkpoint: Optional[str],
               limits: Mapping[str, float]) -> Path:
    """STOPPED.json in the run folder: which limits, what was seen, and where the weights were saved."""
    path = Path(out_dir) / STOP_FILE
    path.write_text(json.dumps({'schema': 'rl-automatic-stop/1', 'stopped_after_update': update,
                                'updates_done': update + 1, 'reasons': list(stops), 'checkpoint': checkpoint,
                                'exit_code': EXIT_CODE, 'limits': dict(limits)}, indent=1, default=str) + '\n')
    return path
