"""The automatic stops of a long RL run (training/fast/rl_stops.py; handoff of 26 Nov 2026, A3 settings 7 and 8).

- every limit, forced one at a time on an update entry shaped like the trainer's: over the limit stops,
  over half of it warns, under half is silent
- through rl_train.run on the tiny model: a run that passes a limit writes its checkpoint and STOPPED.json and
  ends there; resumed, it goes on from that update; the full reward's run with the faster path (worker inputs,
  queued model passes) resumes to the same weights as a straight run

Run: python -B -m unittest training.fast.test_rl_stops
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from training.fast import rl_stops
from training.fast import test_support as ts

AVAILABLE = ts.available()
HEADS = {'probe': ['all', 'dab_point', 'dab_radius'], 'probe2': ['all', 'mask_linear_']}


def probe(width=0.1, kl_mean=0.01, kl_max=0.04, heads=('all', 'dab_point', 'dab_radius')):
    out = {head: {'decisions': 100, 'distance_unnarrowed_sigma_mean': width} for head in heads}
    out['exact_kl_per_decision_of_trace'] = {'mean': kl_mean, 'median': kl_mean, 'max': kl_max}
    return out


def entry(update=5, **changes):
    """An update entry as the trainer writes it, well inside every limit."""
    base = {'update': update, 'loss': 0.5, 'terminals': {'complete': 126, 'invalid': 2},
            'probe': probe(), 'probe2': probe(heads=('all', 'mask_linear_')),
            'tail': {'decision_abs_max_by_kind': {'bernoulli': 2.0, 'censored_normal': 4.4},
                     'top_decisions': [{'d': 4.4, 'head': 'SplitToningHighlightHue', 'operation': 'grade'}]},
            'width_ratio': {'amounts': {'ratio': 0.92}, 'choices': {'ratio': 1.02}, 'curve': {'ratio': 0.99}},
            'replay': {'width_ratio': {'amounts': {'ratio': 0.99}, 'choices': {'ratio': 1.01}, 'curve': {'ratio': None}}}}
    base.update(changes)
    return base


def stops(available=200.0, **limits):
    return rl_stops.Stops(dict(rl_stops.LIMITS, **limits), probe_heads=HEADS, available_gib=lambda: available)


def names(items):
    return sorted(item['limit'] for item in items)


class Limits(unittest.TestCase):
    def test_the_limits_are_the_handoffs(self):
        self.assertEqual(rl_stops.LIMITS, {'probe_widths': 2.0, 'probe_kl_mean': 2.0, 'probe_kl_max': 20.0,
                                           'sampled_decision_nats': 100.0, 'invalid_share': 0.05,
                                           'invalid_window': 20, 'width_ratio_floor': 0.7,
                                           'host_available_gib': 12.0,
                                           'sampled_decision_warn_only_heads': []})     # empty: no head is spared
        self.assertEqual(rl_stops.EXIT_CODE, 3)

    def test_an_update_inside_every_limit_is_silent(self):
        self.assertEqual(stops().check(entry()), {'stop': [], 'warn': []})

    def test_a_probe_too_far_from_the_sft_editor(self):
        for name in ('probe', 'probe2'):
            heads = HEADS[name]
            far = probe(heads=heads)
            far[heads[-1]]['distance_unnarrowed_sigma_mean'] = 2.01
            verdict = stops().check(entry(**{name: far}))
            self.assertEqual((names(verdict['stop']), verdict['warn']), (['probe_widths'], []))
            self.assertIn(heads[-1], verdict['stop'][0]['where'])
            near = probe(heads=heads)
            near[heads[0]]['distance_unnarrowed_sigma_mean'] = 1.2
            verdict = stops().check(entry(**{name: near}))
            self.assertEqual((verdict['stop'], names(verdict['warn'])), ([], ['probe_widths']))
        exact = probe(width=2.0)                        # at the limit is not over it
        self.assertEqual(stops().check(entry(probe=exact))['stop'], [])
        empty = probe()
        empty['dab_radius'] = {'decisions': 0}          # a head the probe did not sample is not read
        self.assertEqual(stops().check(entry(probe=empty)), {'stop': [], 'warn': []})

    def test_the_probes_distance_per_decision(self):
        self.assertEqual(names(stops().check(entry(probe=probe(kl_mean=2.5)))['stop']), ['probe_kl_mean'])
        self.assertEqual(names(stops().check(entry(probe2=probe(kl_max=20.5, heads=HEADS['probe2'])))['stop']),
                         ['probe_kl_max'])
        verdict = stops().check(entry(probe=probe(kl_mean=1.1, kl_max=11.0)))
        self.assertEqual((verdict['stop'], names(verdict['warn'])), ([], ['probe_kl_max', 'probe_kl_mean']))

    def test_a_sampled_decision_over_100_nats(self):
        tail = {'decision_abs_max_by_kind': {'bernoulli': 2.0, 'cardinality': 101.0},
                'top_decisions': [{'d': 101.0, 'head': 'tone_curve__points', 'operation': 'curve'}]}
        verdict = stops().check(entry(tail=tail))
        self.assertEqual(names(verdict['stop']), ['sampled_decision_nats'])
        self.assertIn('cardinality', verdict['stop'][0]['where'])
        self.assertIn('tone_curve__points', verdict['stop'][0]['where'])
        rung_b = {'decision_abs_max_by_kind': {'cardinality': 64.0}}        # rung B's near-warning at update 200
        verdict = stops().check(entry(tail=rung_b))
        self.assertEqual((verdict['stop'], names(verdict['warn'])), ([], ['sampled_decision_nats']))
        held = entry(tail=tail, status='HELD_DISCARDED')                   # a discarded update's edits are not read
        self.assertEqual(stops().check(held)['stop'], [])

    def test_a_head_that_only_warns(self):
        """The owner's decision of 27 Nov 2026 for the first full run: the curves tool's point-layout decision
        (coverage_curve_x) is warned about and never stops the run; every other decision is held to the stop."""
        spared = dict(sampled_decision_warn_only_heads=['coverage_curve_x'])

        def tail(by_kind, top, by_head=()):
            return {'decision_abs_max_by_kind': by_kind, 'top_decisions': top, 'by_head': list(by_head)}

        def named(d, head, kind):
            return {'d': d, 'head': head, 'kind': kind, 'operation': 'curves'}
        # stage 1's update 971: one edit with four point-layout decisions over 100 nats
        stage_1 = tail({'bernoulli': 1.8, 'categorical': 16.0, 'cardinality': 121.27, 'censored_normal': 3.1},
                       [named(121.27, 'coverage_curve_x', 'cardinality'), named(116.86, 'coverage_curve_x', 'cardinality'),
                        named(16.04, 'coverage_curve_y', 'categorical')],
                       [{'head': 'coverage_curve_x', 'kind': 'cardinality', 'max_abs_d': 121.27},
                        {'head': 'coverage_curve_y', 'kind': 'categorical', 'max_abs_d': 16.04}])
        self.assertEqual(names(stops().check(entry(tail=stage_1))['stop']), ['sampled_decision_nats'])   # as it stopped
        verdict = stops(**spared).check(entry(tail=stage_1))
        self.assertEqual(verdict['stop'], [])
        self.assertEqual(names(verdict['warn']), ['sampled_decision_nats'])
        self.assertTrue(verdict['warn'][0]['over_the_stop_limit'])
        self.assertEqual(verdict['warn'][0]['warn_only_head'], 'coverage_curve_x')
        # between half the limit and the limit it warns as before; under half it is silent
        mid = tail({'cardinality': 64.0}, [named(64.0, 'coverage_curve_x', 'cardinality')])
        verdict = stops(**spared).check(entry(tail=mid))
        self.assertEqual((verdict['stop'], names(verdict['warn'])), ([], ['sampled_decision_nats']))
        self.assertFalse(verdict['warn'][0]['over_the_stop_limit'])
        low = tail({'cardinality': 20.0}, [named(20.0, 'coverage_curve_x', 'cardinality')])
        self.assertEqual(stops(**spared).check(entry(tail=low)), {'stop': [], 'warn': []})
        # a negative d of the same size is the same decision
        minus = tail({'cardinality': 121.0}, [named(-121.0, 'coverage_curve_x', 'cardinality')])
        self.assertEqual(stops(**spared).check(entry(tail=minus))['stop'], [])
        # another kind over the limit stops, whatever the spared head did
        other_kind = tail({'cardinality': 121.27, 'categorical': 101.0},
                          [named(121.27, 'coverage_curve_x', 'cardinality'), named(101.0, 'coverage_curve_y', 'categorical')])
        verdict = stops(**spared).check(entry(tail=other_kind))
        self.assertEqual(names(verdict['stop']), ['sampled_decision_nats'])
        self.assertIn('categorical', verdict['stop'][0]['where'])
        # another head of the same kind over the limit stops: named among the largest decisions ...
        same_kind = tail({'cardinality': 121.27}, [named(121.27, 'coverage_curve_x', 'cardinality'),
                                                   named(104.0, 'hsl_fields', 'cardinality')])
        verdict = stops(**spared).check(entry(tail=same_kind))
        self.assertEqual(names(verdict['stop']), ['sampled_decision_nats'])
        self.assertIn('hsl_fields', verdict['stop'][0]['where'])
        # ... or only in the per-head table
        by_head = tail({'cardinality': 121.27}, [named(121.27, 'coverage_curve_x', 'cardinality')],
                       [{'head': 'hsl_fields', 'kind': 'cardinality', 'max_abs_d': 104.0}])
        self.assertEqual(names(stops(**spared).check(entry(tail=by_head))['stop']), ['sampled_decision_nats'])
        # the kind's largest decision is another head's, or is not named at all: the stop applies as ever
        theirs = tail({'cardinality': 130.0}, [named(130.0, 'hsl_fields', 'cardinality'),
                                               named(121.27, 'coverage_curve_x', 'cardinality')])
        self.assertEqual(names(stops(**spared).check(entry(tail=theirs))['stop']), ['sampled_decision_nats'])
        unnamed = tail({'cardinality': 130.0}, [named(121.27, 'coverage_curve_x', 'cardinality')])
        self.assertEqual(names(stops(**spared).check(entry(tail=unnamed))['stop']), ['sampled_decision_nats'])
        bare = {'decision_abs_max_by_kind': {'cardinality': 130.0}}
        self.assertEqual(names(stops(**spared).check(entry(tail=bare))['stop']), ['sampled_decision_nats'])
        # a value that is not a number stops
        nan = tail({'cardinality': float('nan')}, [named(float('nan'), 'coverage_curve_x', 'cardinality')])
        self.assertEqual(names(stops(**spared).check(entry(tail=nan))['stop']), ['sampled_decision_nats'])
        # every other limit is untouched by the option
        verdict = stops(**spared).check(entry(tail=stage_1, probe=probe(width=2.1)))
        self.assertEqual(names(verdict['stop']), ['probe_widths'])

    def test_invalid_draws_over_twenty_updates(self):
        checker = stops()
        for update in range(19):
            verdict = checker.check(entry(update, terminals={'complete': 100, 'invalid': 28}))
            self.assertEqual(verdict['stop'], [])                           # no verdict before 20 updates are in
        verdict = checker.check(entry(19, terminals={'complete': 100, 'invalid': 28}))
        self.assertEqual(names(verdict['stop']), ['invalid_share'])
        self.assertAlmostEqual(verdict['stop'][0]['value'], 28 / 128)
        checker = stops()
        for update in range(20):
            verdict = checker.check(entry(update, terminals={'complete': 124, 'invalid': 4}))
        self.assertEqual((verdict['stop'], names(verdict['warn'])), ([], ['invalid_share']))   # 3.1%: over half of 5%
        for update in range(20, 40):                                         # the window moves on
            verdict = checker.check(entry(update, terminals={'complete': 128}))
        self.assertEqual(verdict, {'stop': [], 'warn': []})

    def test_a_head_groups_width_under_the_floor(self):
        narrow = {'amounts': {'ratio': 0.69}, 'choices': {'ratio': 1.0}}
        verdict = stops().check(entry(width_ratio=narrow))
        self.assertEqual(names(verdict['stop']), ['width_ratio_floor'])
        self.assertIn('sampled edits, head group amounts', verdict['stop'][0]['where'])
        verdict = stops().check(entry(replay={'width_ratio': {'curve': {'ratio': 0.5}}}))
        self.assertIn('replay edits, head group curve', verdict['stop'][0]['where'])
        verdict = stops().check(entry(width_ratio={'amounts': {'ratio': 0.8}}))
        self.assertEqual((verdict['stop'], names(verdict['warn'])), ([], ['width_ratio_floor']))
        self.assertEqual(verdict['warn'][0]['warn_below'], 0.85)
        self.assertEqual(stops().check(entry(width_ratio={'amounts': {'ratio': 0.86}})), {'stop': [], 'warn': []})

    def test_low_host_memory(self):
        self.assertEqual(names(stops(available=11.5).check(entry())['stop']), ['host_available_gib'])
        verdict = stops(available=20.0).check(entry())
        self.assertEqual((verdict['stop'], names(verdict['warn'])), ([], ['host_available_gib']))
        self.assertEqual(stops(available=None).check(entry()), {'stop': [], 'warn': []})     # nowhere to read it

    def test_a_loss_that_is_not_finite(self):
        self.assertEqual(names(stops().check(entry(loss=math.nan))['stop']), ['loss_finite'])
        self.assertEqual(names(stops().check(entry(loss=math.inf))['stop']), ['loss_finite'])
        self.assertEqual(stops().check(entry(loss=None)), {'stop': [], 'warn': []})          # not read yet
        late = stops()
        self.assertIsNone(late.loss(4, 0.25))
        self.assertEqual(late.loss(4, math.nan)['limit'], 'loss_finite')                     # read an update late
        verdict = late.check(entry(6))
        self.assertEqual((names(verdict['stop']), verdict['stop'][0]['update']), (['loss_finite'], 4))
        self.assertEqual(late.check(entry(7)), {'stop': [], 'warn': []})                     # reported once
        self.assertFalse(rl_stops.weights_usable(verdict['stop']))
        self.assertTrue(rl_stops.weights_usable(stops(available=1.0).check(entry())['stop']))

    def test_a_value_that_is_not_a_number_stops(self):
        self.assertEqual(names(stops().check(entry(probe=probe(kl_mean=math.nan)))['stop']), ['probe_kl_mean'])
        self.assertEqual(names(stops().check(entry(width_ratio={'amounts': {'ratio': math.nan}}))['stop']),
                         ['width_ratio_floor'])

    def test_several_limits_at_once_are_all_named(self):
        verdict = stops(available=3.0).check(entry(loss=math.nan, probe=probe(width=5.0, kl_max=30.0)))
        self.assertEqual(names(verdict['stop']), ['host_available_gib', 'loss_finite', 'probe_kl_max', 'probe_widths'])

    def test_limits_from_a_file_and_the_stop_file(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / 'limits.json').write_text(json.dumps({'_note': 'forces a stop', 'sampled_decision_nats': 1.0}))
            limits = rl_stops.load_limits(work / 'limits.json')
            self.assertEqual((limits['sampled_decision_nats'], limits['probe_widths']), (1.0, 2.0))
            (work / 'bad.json').write_text(json.dumps({'no_such_limit': 1}))
            with self.assertRaises(ValueError):
                rl_stops.load_limits(work / 'bad.json')
            verdict = rl_stops.Stops(limits, probe_heads=HEADS, available_gib=lambda: None).check(entry())
            path = rl_stops.write_stop(work, update=5, stops=verdict['stop'], checkpoint='ck/update_000006', limits=limits)
            written = json.loads(path.read_text())
            self.assertEqual((path.name, written['stopped_after_update'], written['updates_done'], written['exit_code']),
                             ('STOPPED.json', 5, 6, 3))
            self.assertEqual(written['reasons'][0]['limit'], 'sampled_decision_nats')
            self.assertEqual(written['checkpoint'], 'ck/update_000006')


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class InTheTrainer(unittest.TestCase):
    def test_a_passed_limit_saves_stops_and_can_be_resumed(self):
        from training.fast import rl_train
        from training.fast.test_rl_train import Hooks, _flat, _full_args
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            straight = rl_train.run(_full_args(work, repairs=False), Hooks(work, 4, full=True, inline=True))
            self.assertIsNone(straight['stopped'])
            # every update has at least 0% invalid draws: with the share limit below 0 over a window of two
            # updates, the run must stop after its second update
            limits = work / 'limits.json'
            limits.write_text(json.dumps({'invalid_share': -1.0, 'invalid_window': 2}))
            ck = work / 'ck'
            stopped = rl_train.run(_full_args(work, out=work / 'a', repairs=False, checkpoint_dir=ck, auto_stop=1,
                                              auto_stop_limits=limits), Hooks(work, 4, full=True, inline=True))
            self.assertEqual([u['update'] for u in stopped['updates']], [0, 1])
            self.assertEqual(stopped['stopped']['after_update'], 1)
            self.assertEqual(stopped['stopped']['reasons'][0]['limit'], 'invalid_share')
            self.assertEqual(stopped['updates'][1]['auto_stop']['stop'][0]['limit'], 'invalid_share')
            self.assertNotIn('auto_stop', stopped['updates'][0])
            written = json.loads((work / 'a' / rl_stops.STOP_FILE).read_text())
            self.assertEqual((written['stopped_after_update'], written['checkpoint']), (1, str(ck / 'update_000002')))
            self.assertTrue((ck / 'update_000002' / 'optimizer.pt').exists())
            self.assertEqual(len((work / 'a' / 'RL_UPDATES.jsonl').read_text().splitlines()), 2)
            self.assertEqual(json.loads((work / 'a' / 'RL_TIMING.json').read_text())['stopped']['after_update'], 1)
            # resumed without the forced limit, it finishes where a straight run finishes
            resumed = rl_train.run(_full_args(work, out=work / 'b', repairs=False, checkpoint_dir=ck, resume=True,
                                              auto_stop=1), Hooks(work, 4, full=True, inline=True))
            self.assertIsNone(resumed['stopped'])
            self.assertEqual([u['update'] for u in resumed['updates']], [2])
            self.assertTrue(torch.equal(_flat(straight['final_state']), _flat(resumed['final_state'])))
            self.assertEqual(resumed['auto_stop']['limits'], rl_stops.LIMITS)

    def test_a_resume_that_changes_the_pull_strength_on_purpose(self):
        """--resume-changed beta: the owner's option of 27 Nov 2026 to drop the pull toward the SFT editor at a
        stage boundary. A checkpoint written at one strength is refused at another unless the change is named;
        a named change that is not made is refused too; nothing else can be changed."""
        from training.fast import rl_checkpoint, rl_train
        from training.fast.test_rl_train import Hooks, _full_args
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            ck = work / 'ck'
            base = dict(repairs=False, checkpoint_dir=ck, penalty='latent', tail_diagnostics=1)
            first = rl_train.run(_full_args(work, out=work / 'a', updates=2, beta=0.25, **base),
                                 Hooks(work, 4, full=True, inline=True))
            self.assertEqual([u['update'] for u in first['updates']], [0, 1])
            self.assertGreater(first['updates'][-1]['tail']['coefficient']['penalty_abs_mean'], 0.)
            with self.assertRaises(ValueError):                 # another strength, not named
                rl_train.run(_full_args(work, out=work / 'b', updates=3, beta=0., resume=True, **base),
                             Hooks(work, 4, full=True, inline=True))
            with self.assertRaises(ValueError):                 # named, not changed
                rl_train.run(_full_args(work, out=work / 'b', updates=3, beta=0.25, resume=True,
                                        resume_changed='beta', **base), Hooks(work, 4, full=True, inline=True))
            with self.assertRaises(ValueError):                 # something that is not the pull strength
                rl_train.run(_full_args(work, out=work / 'b', updates=3, beta=0., resume=True,
                                        resume_changed='beta,seed', **base), Hooks(work, 4, full=True, inline=True))
            resumed = rl_train.run(_full_args(work, out=work / 'c', updates=3, beta=0., resume=True,
                                              resume_changed='beta', **base), Hooks(work, 4, full=True, inline=True))
            self.assertEqual([u['update'] for u in resumed['updates']], [2])
            self.assertEqual(resumed['resumed_from']['changed'], {'beta': [0.25, 0.0]})
            entry = resumed['updates'][0]
            self.assertTrue(math.isfinite(entry['loss']))
            self.assertEqual(entry['tail']['coefficient']['penalty_abs_mean'], 0.)       # no pull in the update
            self.assertGreater(entry['tail']['d']['abs_mean'], 0.)                     # the distance is still measured
            # the next checkpoint is a strength-0 run's: it resumes without the option, and not at 0.25
            state = json.loads((rl_checkpoint.latest(ck) / 'STATE.json').read_text())
            self.assertEqual(state['beta'], 0.)
            again = rl_train.run(_full_args(work, out=work / 'd', updates=4, beta=0., resume=True, **base),
                                 Hooks(work, 4, full=True, inline=True))
            self.assertEqual([u['update'] for u in again['updates']], [3])

    def test_the_limits_file_needs_the_option(self):
        from training.fast import rl_train
        from training.fast.test_rl_train import Hooks, _full_args
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            limits = work / 'limits.json'
            limits.write_text('{}')
            with self.assertRaises(ValueError):
                rl_train.run(_full_args(work, updates=1, auto_stop_limits=limits), Hooks(work, 4, full=True, inline=True))

    def test_the_full_rewards_faster_path_resumes_to_a_straight_runs_weights(self):
        """--reward full with the inputs prepared in the pool and the model passes queued: three updates
        straight against one, a checkpoint, and two more in a new run. Rewards and weights must be equal."""
        from training.fast.reward.test_pool_reward import StreamScorers
        from training.fast.test_rl_reward import FullReward, _full_run
        from training.fast.test_rl_train import _flat
        options = dict(reward_worker_inputs=1, reward_stream=1, pool_balance=1, auto_stop=1)
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / 's').mkdir()
            straight, _ = _full_run(work / 's', updates=3, scorers=StreamScorers(), **options)
            paid_straight = FullReward._paid(work / 's', 3)
            ck = work / 'ck'
            (work / 'r').mkdir()
            first, _ = _full_run(work / 'r', updates=1, scorers=StreamScorers(), checkpoint_dir=ck,
                                 checkpoint_every=1, **options)
            resumed, _ = _full_run(work / 'r', updates=3, scorers=StreamScorers(), checkpoint_dir=ck,
                                   checkpoint_every=1, resume=True, **options)
            self.assertEqual(resumed['resumed_from']['update'], 1)
            self.assertEqual([u['update'] for u in resumed['updates']], [1, 2])
            self.assertEqual(FullReward._paid(work / 'r', 3), paid_straight)       # reward logs 0, 1, 2 of both
            self.assertTrue(torch.equal(_flat(straight['final_state']), _flat(resumed['final_state'])))
            self.assertEqual([u['loss'] for u in straight['updates']],
                             [u['loss'] for u in first['updates'] + resumed['updates']])
            self.assertEqual(len((work / 'r' / 'run' / 'RL_UPDATES.jsonl').read_text().splitlines()), 3)


if __name__ == '__main__':
    unittest.main()
