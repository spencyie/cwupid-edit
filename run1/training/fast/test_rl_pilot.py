"""CPU checks of the RL pilot preparation that are not about requests or visit order
(those are in test_rl_visits; the narrowing tool itself is in test_narrow).

- beta per decision (--beta-by-width): with the latent penalty every decision carries the square
  of its head group's width, in sampled edits and in replay edits; a slider's normal draw and its
  "default or set" draw carry their own; the knot vector's sampled log-ratio carries its own; and
  the point of it holds: a shifted slider is pulled as hard against the narrowed reference as the
  same shift is against the unnarrowed one
- the width monitor recovers a known narrowing exactly, reads 1.0 before the first step, and the
  alarm flags the groups below its threshold; the per-update edit statistics
- a learning run from a narrowed copy: the copy is the actor's start and the frozen reference
- brushes off together with the replay penalty and both probes (never run together before)
- the monitor on the default estimator leaves the update unchanged

Run: python -B -m unittest training.fast.test_rl_pilot
"""
from __future__ import annotations

import copy
import json
import math
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.fast import narrow, rl
from training.fast import test_support as ts

AVAILABLE = ts.available()
WIDTHS = {'amounts': .5, 'choices': .7, 'curve': .35}


class EditStats(unittest.TestCase):
    def test_counts_from_rollout_logs(self):
        from training.fast import engine

        def log(terminal, decisions, masks=(), curves=()):
            out = engine.Log()
            out.terminal = terminal
            for kind in decisions:
                out.decisions.append(engine.Decision('S', ('exposure_presence', 'exposure', -1, (), 0, 0), 0, 0, kind,
                                                     [0] * 4, None, None, True, None, None))
            for points in curves:
                bits = tuple(i < points for i in range(256))
                out.decisions.append(engine.Decision('G', ('coverage_curve_x', 'curves', -1, (), 0, 0), 0, 0, 2,
                                                     [2, 64, 0, 0], None, bits, bits, None, None))
            out.structure = {'mask_count': len(masks), 'nodes': [{'kind': k} for k in masks]}
            return out
        logs = [log('complete', [0, 0, -1], masks=('linear', 'radial'), curves=(2,)),
                log('invalid', [0], curves=(5, 7)),
                log('complete', [0, 1, 1, -1], masks=('linear',)),
                log('stopped', [0, 0])]
        held = engine.Log()                              # a held rollout never set its structure
        held.terminal = 'held'
        self.assertFalse(hasattr(held, 'structure'))
        stats = rl.edit_stats(logs + [held])
        self.assertEqual(stats['draws'], 5)
        self.assertAlmostEqual(stats['decisions_per_edit'], (4 + 3 + 4 + 2 + 0) / 5)
        self.assertAlmostEqual(stats['scored_decisions_per_edit'], (3 + 3 + 3 + 2 + 0) / 5)
        self.assertEqual(stats['terminal_share'], {'complete': .4, 'held': .2, 'invalid': .2, 'stopped': .2})
        self.assertEqual(stats['invalid_share'], .2)
        self.assertEqual(stats['curves'], {'curves': 3, 'draws_with_a_curve_share': .4,
                                           'points_per_curve': 14 / 3, 'points_per_curve_largest': 7,
                                           'points_histogram': {'2': 1, '5': 1, '7': 1},
                                           'invalid_share_of_draws_with_a_curve': .5})
        self.assertEqual(stats['masks'], {'draws_with_a_mask_share': .4, 'masks_per_draw': .6,
                                          'draws_with_kind_share': {'linear': .4, 'radial': .2}})
        self.assertIsNone(rl.edit_stats([]))
        self.assertIsNone(rl.edit_stats([log('complete', [0])])['curves']['points_per_curve'])


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class Weights(unittest.TestCase):
    """The tiny decoder on the sampled edits of test_narrow (every law kind)."""

    @classmethod
    def setUpClass(cls):
        from training.fast.test_narrow import Copy
        Copy.setUpClass()
        cls.f = Copy
        cls.reference, _ = narrow.narrow_decoder(Copy.decoder, WIDTHS)
        cls.actor = cls.moved(cls.reference, 0)

    @staticmethod
    def moved(decoder, seed, size=.05):
        """A copy whose output layers are a little off (so every decision has a KL)."""
        twin = copy.deepcopy(decoder)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for layer in twin.output_heads:
                if hasattr(layer, 'bias') and layer.bias is not None and layer.bias.numel():
                    layer.bias += size * torch.randn(layer.bias.shape, generator=g, dtype=layer.bias.dtype)
        return twin

    def banks(self, prepared, actor=None, reference=None):
        f = self.f
        return (rl.bank_of(self.actor if actor is None else actor, prepared, f.taps).detach(),
                rl.bank_of(self.reference if reference is None else reference, prepared, f.taps).detach())

    def prepare(self, widths=None):
        f = self.f
        return rl.prepare(f.records, f.blocks, f.block_tokens, f.schema, 'cpu', kl_atoms=True, labels=True,
                          width_scale=None if widths is None else (f.groups, widths))

    def expected(self, prepared, bank_a, bank_r, widths):
        """Per record: the weighted latent penalty and the weighted sampled rest, written out by law
        kind and head name (independent of narrow.penalty_weights and rl.weighted_latent)."""
        from training.fast import kl
        from training.fast.batch import K_BERN, K_CARD, K_CAT, K_CCNORM, K_CNORM, K_LUM, K_UNIF
        f = self.f
        B = prepared['records']
        penalty, rest = torch.zeros(B, dtype=torch.float64), torch.zeros(B, dtype=torch.float64)
        a2, c2, k2 = widths['amounts'] ** 2, widths['choices'] ** 2, widths['curve'] ** 2
        for entry in prepared['bank']['kinds']:
            kind = entry['kind']
            if kind == K_UNIF:
                continue
            names = [f.schema.heads[h].name for h in narrow.decision_heads(prepared, entry)]
            x_a, x_r = narrow.entry_outputs(bank_a, entry), narrow.entry_outputs(bank_r, entry)
            logits = torch.tensor([k2 if n in ('coverage_curve_x', 'coverage_curve_y') else c2 for n in names],
                                  dtype=torch.float64)
            if kind == K_CARD:
                d = rl._law(kind, x_a, entry) - rl._law(kind, x_r, entry)
                rest.index_add_(0, entry['record'], d * logits)
            elif kind in (K_BERN, K_CAT):
                penalty.index_add_(0, entry['record'], kl.exact(kind, x_a, x_r, entry, entry) * logits)
            elif kind == K_CNORM:
                component, normal = kl.latent_parts(x_a, x_r, entry, entry)
                self.assertLess(float((component + normal - kl.latent(kind, x_a, x_r, entry, entry)).abs().max()), 1e-12)
                penalty.index_add_(0, entry['record'], component * c2 + normal * a2)
            else:
                self.assertIn(kind, (K_CCNORM, K_LUM))
                penalty.index_add_(0, entry['record'], kl.latent(kind, x_a, x_r, entry, entry) * a2)
        return penalty, rest

    def test_every_decision_carries_its_groups_width_squared(self):
        plain, weighted = self.prepare(), self.prepare(WIDTHS)
        terms_plain = rl.trace_terms(*self.banks(plain), plain, latent=True)
        bank_a, bank_r = self.banks(weighted)
        terms = rl.trace_terms(bank_a, bank_r, weighted, latent=True)
        penalty, rest = self.expected(weighted, bank_a, bank_r, WIDTHS)
        self.assertGreater(float(penalty.min()), 0.)
        self.assertLess(float((terms['exact_kl'] - penalty).abs().max()), 1e-10)
        self.assertLess(float((terms['sampled_rest'] - rest).abs().max()), 1e-10)
        self.assertGreater(float(rest.abs().max()), 0.)                    # the fixture holds knot vectors
        # only the penalty is weighted: probabilities, the drift measure and its split by kind are not
        for key in ('actor_whole', 'reference_whole', 'penalty_reference_whole', 'd_kind', 'n_kind'):
            self.assertTrue(torch.equal(terms[key], terms_plain[key]), key)
        one = {g: 1. for g in narrow.GROUPS}
        unweighted, unweighted_rest = self.expected(plain, *self.banks(plain), one)
        self.assertLess(float((terms_plain['exact_kl'] - unweighted).abs().max()), 1e-10)
        self.assertLess(float((terms_plain['sampled_rest'] - unweighted_rest).abs().max()), 1e-10)
        self.assertLess(float((terms['exact_kl'] / terms_plain['exact_kl']).max()), .5)   # every width is below 0.71
        # the loss part: beta x that sum, through the root numerator's penalty
        utility = torch.zeros(len(self.f.records) // 4, 4, dtype=torch.float64)
        n = utility.numel()
        _, part, _ = rl.penalized_root_parts(terms, utility, beta=.3, penalty='latent')
        centred = lambda x: x - (x.sum(dim=1, keepdim=True) - x) / 3
        want = (.3 * centred(rest[:n].view(-1, 4)) * terms['actor_whole'][:n].view(-1, 4)).sum() + .3 * penalty[:n].sum()
        self.assertLess(abs(float(part - want)), 1e-9)
        # the replay penalty of the same edits carries the same weights (its knot vectors are left out, as before)
        self.assertLess(float((rl.replay_kl(bank_a, bank_r, weighted) - penalty).abs().max()), 1e-10)
        self.assertLess(float((rl.replay_kl(*self.banks(plain), plain) - unweighted).abs().max()), 1e-10)
        # the widths of width 1 change nothing and add no weight
        same = self.prepare(one)
        self.assertFalse(any(k in c for c in same['bank']['kinds']
                             for k in ('penalty_weight', 'penalty_weight_atoms', 'rest_weight')))
        self.assertTrue(torch.equal(rl.trace_terms(*self.banks(same), same, latent=True)['exact_kl'],
                                    terms_plain['exact_kl']))

    def test_arm_one_weights_amounts_and_curve_only(self):
        """Choices at width 1 (arm 1 of the width measurement): a yes/no or pick-one decision and a
        slider's "default or set" draw keep the plain beta; amounts and the curve's shape are scaled."""
        from training.fast.batch import K_BERN, K_CARD, K_CAT, K_CCNORM, K_CNORM, K_LUM
        widths = {'amounts': .35, 'choices': 1., 'curve': .5}
        prepared = self.prepare(widths)
        for entry in prepared['bank']['kinds']:
            kind = entry['kind']
            names = np.asarray([self.f.schema.heads[h].name for h in narrow.decision_heads(prepared, entry)])
            if kind == K_CNORM:                       # "default or set" is a choice: weight 1, stated
                self.assertTrue(np.allclose(entry['penalty_weight_atoms'].numpy(), 1.))
            else:
                self.assertNotIn('penalty_weight_atoms', entry)
            if kind == K_BERN:
                self.assertNotIn('penalty_weight', entry)
            elif kind == K_CAT:
                want = np.where(names == 'coverage_curve_y', .25, 1.)
                self.assertTrue(np.allclose(entry['penalty_weight'].numpy(), want))
            elif kind in (K_CNORM, K_CCNORM, K_LUM):
                self.assertTrue(np.allclose(entry['penalty_weight'].numpy(), .35 ** 2))
            elif kind == K_CARD:
                want = np.where(names == 'coverage_curve_x', .25, 1.)
                if (want != 1.).any():
                    self.assertTrue(np.allclose(entry['rest_weight'].numpy(), want))
                else:
                    self.assertNotIn('rest_weight', entry)
        bank_a, bank_r = self.banks(prepared)
        penalty, rest = self.expected(prepared, bank_a, bank_r, widths)
        terms = rl.trace_terms(bank_a, bank_r, prepared, latent=True)
        self.assertLess(float((terms['exact_kl'] - penalty).abs().max()), 1e-10)
        self.assertLess(float((terms['sampled_rest'] - rest).abs().max()), 1e-10)
        # the grouped penalty (brush test) and the width weights multiply
        dab = [i for i, h in enumerate(self.f.schema.heads) if 'dab' in h.name]
        both = rl.prepare(self.f.records, self.f.blocks, self.f.block_tokens, self.f.schema, 'cpu', kl_atoms=True,
                          group_heads=dab, width_scale=(self.f.groups, widths))
        grouped = rl.prepare(self.f.records, self.f.blocks, self.f.block_tokens, self.f.schema, 'cpu', kl_atoms=True,
                             group_heads=dab)
        for c_both, c_grouped, c_width in zip(both['bank']['kinds'], grouped['bank']['kinds'], prepared['bank']['kinds']):
            if 'penalty_weight' in c_grouped and 'penalty_weight' in c_width:
                self.assertTrue(torch.allclose(c_both['penalty_weight'],
                                               c_grouped['penalty_weight'] * c_width['penalty_weight']))

    def test_the_pull_is_the_same_in_slider_units(self):
        """Why width squared (proposal section 4.3): move a slider's centre by the same amount in the
        SFT editor and in its narrowed copy. Against the narrowed reference the latent penalty is
        1 / width^2 as large; with the weight it is the same number as against the unnarrowed one."""
        from training.fast import kl
        from training.fast.batch import K_CNORM
        f = self.f
        widths = {'amounts': .5, 'choices': 1., 'curve': 1.}
        narrowed, _ = narrow.narrow_decoder(f.decoder, widths)

        def shifted(decoder):
            twin = copy.deepcopy(decoder)
            with torch.no_grad():
                for head, layer in zip(decoder.config.heads, twin.output_heads):
                    if head.kind == 'normal':
                        layer.bias[0] += .01 * (head.high - head.low)
            return twin
        prepared = self.prepare(widths)
        entry = next(e for e in prepared['bank']['kinds'] if e['kind'] == K_CNORM)
        outputs = lambda decoder: narrow.entry_outputs(rl.bank_of(decoder, prepared, f.taps).detach(), entry)
        x_original, x_narrowed = outputs(f.decoder), outputs(narrowed)
        _, against_original = kl.latent_parts(outputs(shifted(f.decoder)), x_original, entry, entry)
        _, against_narrowed = kl.latent_parts(outputs(shifted(narrowed)), x_narrowed, entry, entry)
        clear = ~narrow.within_reach_of_floor(rl.bank_of(f.decoder, prepared, f.taps).detach(), entry,
                                              amounts_width=.5, narrowed=False)
        self.assertGreater(int(clear.sum()), 1000)
        self.assertGreater(float(against_original[clear].min()), 0.)
        self.assertLess(float((against_narrowed / against_original - 4.)[clear].abs().max()), 1e-9)    # 1 / 0.5^2
        weighted = against_narrowed * entry['penalty_weight']
        self.assertLess(float((weighted / against_original - 1.)[clear].abs().max()), 1e-9)

    def test_width_monitor_recovers_a_known_narrowing_and_alarms(self):
        f = self.f
        prepared = self.prepare()
        original = rl.bank_of(f.decoder, prepared, f.taps).detach()
        same = narrow.width_ratio([(original, original, prepared)], f.groups)
        self.assertEqual([same[g]['ratio'] for g in narrow.GROUPS], [1., 1., 1.])
        self.assertEqual(same['amounts']['reference_sigma_on_floor'], 0)
        self.assertGreater(min(same[g]['decisions'] for g in narrow.GROUPS), 50)
        known = {'amounts': .8, 'choices': .9, 'curve': .7}
        narrower, _ = narrow.narrow_decoder(f.decoder, known)
        stats = narrow.WidthStats(f.groups)
        stats.add(rl.bank_of(narrower, prepared, f.taps).detach(), original, prepared)
        ratios = stats.result()
        self.assertAlmostEqual(ratios['choices']['ratio'], .9, places=10)
        self.assertAlmostEqual(ratios['curve']['ratio'], .7, places=10)
        self.assertAlmostEqual(ratios['amounts']['ratio'], .8, places=3)      # a few sliders stop at the sigma floor
        self.assertAlmostEqual(ratios['amounts']['smallest'], .8, places=10)
        self.assertLessEqual(ratios['amounts']['largest'], 1.)
        # adding the same batch twice changes no ratio (it accumulates sums, not ratios)
        stats.add(rl.bank_of(narrower, prepared, f.taps).detach(), original, prepared)
        again = stats.result()
        self.assertAlmostEqual(again['choices']['ratio'], ratios['choices']['ratio'], places=12)
        self.assertEqual(again['amounts']['decisions'], 2 * ratios['amounts']['decisions'])
        # measured from a narrowed reference: its floor-limited sigmas are counted
        halved, _ = narrow.narrow_decoder(f.decoder, {'amounts': .5, 'choices': 1., 'curve': 1.})
        bank = rl.bank_of(halved, prepared, f.taps).detach()
        census = narrow.floor_census([(bank, prepared)], amounts_width=.5, narrowed=True)
        self.assertEqual(narrow.width_ratio([(bank, bank, prepared)], f.groups)['amounts']['reference_sigma_on_floor'],
                         census['within_reach_of_floor'])
        # the alarm: the groups below the threshold, and nothing for a group without a ratio
        alarms = narrow.width_alarms(ratios, .85, 'sampled edits')
        self.assertEqual([(a['group'], a['where'], a['threshold']) for a in alarms],
                         [('amounts', 'sampled edits', .85), ('curve', 'sampled edits', .85)])
        self.assertEqual(narrow.width_alarms(ratios, .5, 'x'), [])
        self.assertEqual(narrow.width_alarms(None, .85, 'x'), [])
        self.assertEqual(narrow.width_alarms({'curve': {'decisions': 0, 'ratio': None}}, .85, 'x'), [])

    def test_a_human_brush_edit_under_no_brush_still_has_a_replay_penalty_and_a_probe(self):
        """With the brush choice removed where traces are scored, a human edit that holds a brush has no
        probability (minus infinity under actor and reference alike), but the quantities replay and the
        probes use are distances between the two laws over the remaining choices, and stay finite."""
        from training.fast import batch as batch_module
        f = self.f
        brush = [r for r in f.records if rl.head_events(r, 'dab') > 0][:2]
        self.assertEqual(len(brush), 2)
        tokens = [f.block_tokens[0]] * 2
        taps = [torch.cat([f.block_taps[0][i]] * 2) for i in range(3)]
        names = [h.name for h in f.schema.heads]
        kinds = {names.index(n): (list(f.decoder.config.heads[names.index(n)].values).index('brush'),)
                 for n in ('node_kind', 'leaf_kind')}
        self.addCleanup(setattr, batch_module, 'MASKED_CHOICES', {})
        results = {}
        for label, masked in (('plain', {}), ('no_brush', kinds)):
            batch_module.MASKED_CHOICES = masked
            prepared = rl.prepare(brush, [0, 1], tokens, f.schema, 'cpu', kl_atoms=True, labels=True)
            bank_a = rl.bank_of(self.moved(f.decoder, 3, size=.3), prepared, taps).detach()
            bank_r = rl.bank_of(f.decoder, prepared, taps).detach()
            replay = rl.replay_kl(bank_a, bank_r, prepared)
            dab_heads = {'dab': [i for i, n in enumerate(names) if n in ('mask_brush_dab_point', 'mask_brush_dab_radius')]}
            probe = rl.probe_stats([(bank_a, bank_r, prepared)], dab_heads)
            whole = rl.trace_terms(bank_a, bank_r, prepared)['actor_whole']
            results[label] = (replay, probe, whole)
            self.assertTrue(torch.isfinite(replay).all() and float(replay.min()) > 0.)
            self.assertTrue(np.isfinite(probe['exact_kl_per_trace']['mean']))
            self.assertGreater(probe['dab']['decisions'], 0)
            self.assertTrue(np.isfinite(probe['dab']['distance_sigma_mean']))
        batch_module.MASKED_CHOICES = {}
        self.assertTrue(torch.isfinite(results['plain'][2]).all())
        self.assertTrue(torch.isneginf(results['no_brush'][2]).all())          # the human brush choice itself
        self.assertFalse(torch.equal(results['plain'][0], results['no_brush'][0]))   # the kind law is renormalised
        self.assertEqual(results['plain'][1]['dab'], results['no_brush'][1]['dab'])  # dab sliders are untouched


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class Runs(unittest.TestCase):
    """rl_train.run on the tiny model."""

    @classmethod
    def setUpClass(cls):
        from training.fast.test_narrow import Copy
        Copy.setUpClass()
        records = Copy.records
        brush = [r for r in records if rl.head_events(r, 'dab') > 0]
        plain = [r for r in records if rl.head_events(r, 'dab') == 0]
        cls.replay = brush[:2] + plain[:1]                      # replay edits: two with a brush mask
        cls.probe = brush[2:5] or brush[:2]                     # brush probe
        cls.probe2 = [r for r in plain if rl.head_events(r, 'mask_linear_') + rl.head_events(r, 'mask_radial_') > 0][:4]
        assert len(brush) >= 2 and cls.probe2
        cls.dab_head = 'mask_brush_dab_point'

    def folders(self, work):
        out = {}
        for name, records in (('replay', self.replay), ('probe', self.probe), ('probe2', self.probe2)):
            out[name] = work / name
            out[name].mkdir(exist_ok=True)
            for i, record in enumerate(records):
                (out[name] / ('%06d.pkl' % i)).write_bytes(pickle.dumps(record))
        return out

    def run_(self, work, name, **over):
        from training.fast import rl_train
        from training.fast.test_rl_train import Hooks, _full_args
        options = dict(out=work / name, updates=3, penalty='latent', tail_diagnostics=1) | over
        return rl_train.run(_full_args(work, **options), Hooks(work, 4, full=True, inline=True))

    def test_no_brush_with_replay_and_both_probes(self):
        from training.fast import batch as batch_module
        from training.fast.test_rl_train import _flat
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            d = self.folders(work)
            probes = dict(probe_records=d['probe'], probe_heads='dab_point,dab_radius', probe2_records=d['probe2'])
            both = self.run_(work, 'both', no_brush=1, replay_records=d['replay'], replay_microbatch=2, **probes)
            self.assertEqual(both['estimator'], 'experimental arm')
            self.assertIn('node_kind', both['no_brush']['masked'])
            self.assertEqual(both['replay']['records'], 3)
            self.assertEqual(batch_module.MASKED_CHOICES, {})              # the mask does not outlive the run
            # both probes score before the first update (actor == reference: no distance) and after every update
            for key in ('probe', 'probe2'):
                start = both[key]['start']
                self.assertLess(abs(start['exact_kl_per_trace']['max']), 1e-9)
                self.assertEqual(start['traces'], len(getattr(self, key)))
            self.assertGreater(both['probe']['start']['dab_point']['decisions'], 0)
            self.assertLess(both['probe']['start']['dab_point']['distance_sigma_max'], 1e-9)
            first = both['updates'][0]['replay']
            self.assertEqual(first['traces'], 3)
            self.assertLess(abs(first['kl_max']), 1e-9)                    # nothing to pull before a step
            for u in both['updates']:
                self.assertTrue(np.isfinite(u['loss']))
                self.assertEqual(sum(u['terminals'].values()), 12)
                brush = u['sampled_brush']
                self.assertEqual(brush['root_decisions'] + brush['repair_decisions'], 0)   # no brush sampled
                self.assertNotIn('brush', u['edits']['masks']['draws_with_kind_share'])
                for key in ('probe', 'probe2'):
                    self.assertTrue(np.isfinite(u[key]['exact_kl_per_trace']['mean']))
                    self.assertGreater(u[key]['exact_kl_per_trace']['mean'], 0.)
                self.assertTrue(np.isfinite(u['probe']['dab_point']['distance_sigma_mean']))
                self.assertTrue(np.isfinite(u['replay']['kl_mean']))
                self.assertTrue(np.isfinite(u['tail']['d']['abs_max']))
            self.assertGreater(both['updates'][-1]['replay']['kl_mean'], 0.)
            # the two pieces each change the run, and together they are neither
            replay_only = self.run_(work, 'replay', replay_records=d['replay'], replay_microbatch=2, **probes)
            masked_only = self.run_(work, 'masked', no_brush=1, **probes)
            self.assertFalse(torch.equal(_flat(both['final_state']), _flat(replay_only['final_state'])))
            self.assertFalse(torch.equal(_flat(both['final_state']), _flat(masked_only['final_state'])))
            # with replay holding the brush heads, the brush probe ends no further from the reference
            self.assertLessEqual(both['updates'][-1]['probe']['exact_kl_per_trace']['mean'],
                                 masked_only['updates'][-1]['probe']['exact_kl_per_trace']['mean'] * 1.5)

    def test_replay_queued_in_a_wait_is_the_same_update(self):
        """--replay-early: the replay passes go to the card the first time the trainer only waits for final
        renders. With the one-process pool nothing is ever waited for, so the run is the run without the
        option, bit for bit. With two real worker processes the wait happens: the passes are queued early and
        the update is the same up to the order its gradients were summed in."""
        from training.fast import rl_train
        from training.fast.test_rl_train import Hooks, _flat, _full_args
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            d = self.folders(work)
            common = dict(no_brush=1, replay_records=d['replay'], replay_microbatch=2, updates=2, repairs=False)
            late = self.run_(work, 'late', **common)
            same = self.run_(work, 'same', replay_early=1, **common)
            self.assertTrue(same['replay_early'] and not late['replay_early'])
            self.assertFalse(any(u['replay']['queued_early'] for u in same['updates']))
            self.assertTrue(torch.equal(_flat(late['final_state']), _flat(same['final_state'])))
            # the full reward's final renders take real time in two worker processes: there the trainer waits
            from training.fast.reward.test_pool_reward import StreamScorers
            from training.fast.test_rl_reward import FullReward, _full_run
            full = dict(updates=2, penalty='latent', tail_diagnostics=1, no_brush=1, replay_records=d['replay'],
                        replay_microbatch=2, reward_worker_inputs=1, reward_stream=1)
            runs = {}
            # both with worker processes: their OpenCV settings differ from this process's by float32 ulps in a render
            for name, options in (('late', dict(inline=False)), ('early', dict(inline=False, replay_early=1, timeline=1))):
                (work / name).mkdir(exist_ok=True)
                runs[name], _ = _full_run(work / name, scorers=StreamScorers(), **full, **options)
            late, early = runs['late'], runs['early']
            self.assertTrue(any(u['replay']['queued_early'] for u in early['updates']))
            self.assertEqual(FullReward._paid(work / 'early', 1), FullReward._paid(work / 'late', 1))   # update 0: same edits, same pay
            first_late, first_early = late['updates'][0], early['updates'][0]
            self.assertEqual(first_late['terminals'], first_early['terminals'])
            self.assertAlmostEqual(first_late['loss'], first_early['loss'], places=6)
            self.assertAlmostEqual(first_late['replay']['kl_mean'], first_early['replay']['kl_mean'], places=6)
            self.assertEqual(first_late['replay']['traces'], first_early['replay']['traces'])
            queued = [u['timeline'].get('replay_queued') for u in early['updates'] if u['replay']['queued_early']]
            self.assertTrue(queued and all(q is not None for q in queued))
            drift = float((_flat(late['final_state']) - _flat(early['final_state'])).abs().max())
            self.assertLess(drift, 5e-3)                 # two Adam steps of 1e-3: the same update, another summing order

    def test_narrowed_start_is_actor_and_reference_and_beta_follows_width(self):
        from training.fast import rl_train
        from training.fast.test_rl_train import _flat
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            d = self.folders(work)
            # an SFT export, as checkpoint.save_final writes it, from the tiny model's own weights
            start = self.run_(work, 'start', updates=0, penalty='sampled', tail_diagnostics=0)['final_state']
            policy = work / 'pass_6'
            policy.mkdir()
            torch.save({n: p.detach().clone() for n, p in start['backbone']}, policy / 'backbone.pt')
            torch.save(start['decoder'].state_dict(), policy / 'decoder.pt')
            (policy / 'STATE.json').write_text(json.dumps({'stage': 'action', 'pass': 6}))
            heads = list(start['decoder'].config.heads)
            narrowed = work / 'narrowed'
            record = narrow.write_narrowed(policy, narrowed, heads, WIDTHS)
            want, _ = narrow.narrow_decoder(start['decoder'], WIDTHS)
            common = dict(init_policy=narrowed, replay_records=d['replay'], replay_microbatch=2,
                          probe_records=d['probe'], probe_heads='dab_point,dab_radius')
            # no update: the actor IS the copy
            zero = self.run_(work, 'zero', updates=0, beta_by_width=1, **common)
            for (name, a), (_, b) in zip(zero['final_state']['decoder'].named_parameters(), want.named_parameters()):
                self.assertTrue(torch.equal(a, b), name)
            for (name, a), (_, b) in zip(zero['final_state']['backbone'], start['backbone']):
                self.assertTrue(torch.equal(a, b), name)
            self.assertEqual(zero['narrowing']['widths'], WIDTHS)
            self.assertTrue(zero['narrowing']['beta_by_width'])
            self.assertEqual(zero['narrowing']['source_decoder_sha256'], record['source']['decoder_sha256'])
            self.assertEqual(zero['beta_by_width'], WIDTHS)
            self.assertTrue(zero['width_monitor']['on'])                    # on by itself for a narrowed start
            floor = zero['replay']['reference_sigma_floor']
            self.assertGreater(floor['slider_decisions'], 0)
            self.assertAlmostEqual(floor['margin_nats'], math.log(2), places=12)
            # three updates: before the first step the actor is the reference (the same copy): no drift,
            # no penalty, width ratio exactly 1
            run = self.run_(work, 'narrowed', beta_by_width=1, width_alarm=.999, **common)
            self.assertEqual(run['estimator'], 'experimental arm')
            first = run['updates'][0]
            self.assertLess(first['tail']['d']['abs_max'], 1e-8)
            self.assertLess(first['tail']['penalty_in_loss']['abs_max'], 1e-8)
            self.assertLess(abs(first['replay']['kl_max']), 1e-9)
            for where in (first['width_ratio'], first['replay']['width_ratio'], run['probe']['start']['width_ratio']):
                for group in narrow.GROUPS:
                    if where[group]['decisions']:
                        self.assertAlmostEqual(where[group]['ratio'], 1., places=9)
            self.assertEqual(first['alarms'], [])
            later = run['updates'][-1]
            self.assertNotAlmostEqual(later['width_ratio']['amounts']['ratio'], 1., places=6)
            self.assertNotAlmostEqual(later['replay']['width_ratio']['amounts']['ratio'], 1., places=6)
            # the probe's distances also in sigmas of the unnarrowed editor: reference sigmas x the amounts width
            probe = later['probe']['dab_point']
            self.assertAlmostEqual(probe['distance_unnarrowed_sigma_mean'], probe['distance_sigma_mean'] * .5, places=12)
            self.assertAlmostEqual(probe['distance_unnarrowed_sigma_max'], probe['distance_sigma_max'] * .5, places=12)
            # alarms: every flagged group is below the threshold, in the entry, printed and counted
            flagged = [a for u in run['updates'] for a in u['alarms']]
            self.assertEqual(run['alarms'], len(flagged))
            self.assertTrue(all(a['ratio'] < .999 and a['alarm'] == 'width' for a in flagged))
            below = [(u['update'], g) for u in run['updates'] for g in narrow.GROUPS
                     if (u['width_ratio'][g]['ratio'] or 1.) < .999]
            self.assertEqual(sorted((u['update'], a['group']) for u in run['updates'] for a in u['alarms']
                                    if a['where'] == 'sampled edits'), sorted(below))
            # the drift of the decoder is measured from the copy, not from the SFT weights
            self.assertGreater(run['fingerprint']['decoder_drift_l2'], 0.)
            # one beta for every decision is a different, harder pull: another run
            plain = self.run_(work, 'plain_beta', **common)
            self.assertFalse(plain['narrowing']['beta_by_width'])
            self.assertIn('1 / width^2', plain['narrowing']['beta_of_a_decision'])
            self.assertIsNone(plain['beta_by_width'])
            self.assertFalse(torch.equal(_flat(run['final_state']), _flat(plain['final_state'])))
            # refusals
            with self.assertRaisesRegex(ValueError, 'written by training.fast.narrow'):
                self.run_(work, 'not_narrowed', beta_by_width=1, init_policy=policy)
            with self.assertRaisesRegex(ValueError, 'needs --penalty latent'):
                self.run_(work, 'sampled', beta_by_width=1, penalty='sampled', tail_diagnostics=0, init_policy=narrowed)
            torch.save(start['decoder'].state_dict(), narrowed / 'decoder.pt')       # the record no longer matches
            with self.assertRaisesRegex(ValueError, 'not the narrowed decoder'):
                self.run_(work, 'tampered', beta_by_width=1, init_policy=narrowed)
            # a resume with the per-decision beta switched off is another run
            ck = work / 'ck'
            narrow.write_narrowed(policy, work / 'again', heads, WIDTHS)
            again = dict(common, init_policy=work / 'again')
            self.run_(work, 'ck_a', updates=1, beta_by_width=1, checkpoint_dir=ck, checkpoint_every=1, **again)
            with self.assertRaisesRegex(ValueError, 'different RL run'):
                self.run_(work, 'ck_b', updates=2, checkpoint_dir=ck, resume=True, **again)
            resumed = self.run_(work, 'ck_c', updates=2, beta_by_width=1, checkpoint_dir=ck, resume=True, **again)
            self.assertEqual(resumed['resumed_from']['update'], 1)

    def test_monitor_on_the_default_estimator_leaves_the_update_unchanged(self):
        from training.fast.test_rl_train import _flat
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            plain = self.run_(work, 'plain', updates=2, penalty='sampled', tail_diagnostics=0)
            self.assertEqual(plain['estimator'], 'adopted')
            self.assertFalse(plain['width_monitor']['on'])
            self.assertEqual(plain['alarms'], 0)
            self.assertNotIn('narrowing', plain)
            for u in plain['updates']:
                self.assertIsNone(u['width_ratio'])
                self.assertEqual(u['alarms'], [])
                self.assertIsNone(u['visit_kinds'])
                self.assertEqual(len(u['record_ids']), 3)
                edits = u['edits']
                self.assertEqual(edits['draws'], 12)
                self.assertAlmostEqual(edits['decisions_per_edit'], u['decisions_per_rollout'], places=12)
                self.assertAlmostEqual(edits['invalid_share'], u['terminals'].get('invalid', 0) / 12, places=12)
                self.assertAlmostEqual(sum(edits['terminal_share'].values()), 1., places=12)
                self.assertGreaterEqual(edits['decisions_per_edit'], edits['scored_decisions_per_edit'])
            self.assertEqual(plain['visit_order']['order'], 'file order')
            self.assertIsNone(plain['visit_order']['photo_repeats'])       # a cycling timing run has no pass
            watched = self.run_(work, 'watched', updates=2, penalty='sampled', tail_diagnostics=0, width_monitor=1,
                                width_alarm=10.)
            self.assertEqual(watched['estimator'], 'adopted')
            self.assertLess(float((_flat(plain['final_state']) - _flat(watched['final_state'])).abs().max()), 1e-9)
            for a, b in zip(plain['updates'], watched['updates']):
                self.assertAlmostEqual(a['loss'], b['loss'], places=9)
                self.assertEqual(a['terminals'], b['terminals'])
            first, second = (u['width_ratio'] for u in watched['updates'])
            for group in narrow.GROUPS:
                if first[group]['decisions']:
                    self.assertAlmostEqual(first[group]['ratio'], 1., places=9)
            self.assertNotAlmostEqual(second['amounts']['ratio'], 1., places=9)
            # a threshold of 10 flags every group that has a ratio, at every update
            for u in watched['updates']:
                groups = sorted(g for g in narrow.GROUPS if u['width_ratio'][g]['ratio'] is not None)
                self.assertEqual(sorted(a['group'] for a in u['alarms']), groups)
            self.assertEqual(watched['alarms'], sum(len(u['alarms']) for u in watched['updates']))
            # a scan (no learning pass) also reports what its sampled edits look like
            scan = self.run_(work, 'scan', scan_seeds='11', updates=1, penalty='sampled', tail_diagnostics=0,
                             dump_traces=work / 'traces', dump_min_events=10 ** 9)
            self.assertEqual(scan['updates'][0]['edits']['draws'], 12)
            self.assertEqual(len(scan['updates'][0]['record_ids']), 3)


if __name__ == '__main__':
    unittest.main()
