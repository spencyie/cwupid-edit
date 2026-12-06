"""CPU checks of the narrowed start policy (training.fast.narrow).

- the copy's head outputs and its probabilities equal the narrowed law of the original, decision
  by decision, for every law kind: sigma times the amounts width with the centre unchanged; every
  yes/no, pick-one, y-chain and "default or set" probability to the power 1/width, renormalised;
  the knot-vector law of every whole set of positions to the power 1/width (by enumeration)
- the sigma floor: the decisions the floor census counts are exactly the ones where the copy is
  not the narrowed law
- width 1 changes nothing; the tool writes a policy folder ``rl_train --init-policy`` reads, with
  the backbone untouched; stored-precision rounding is measured
- where the copy differs from the preview option ``--sample-noise``: the knot vector (whole-set
  power against position-by-position), and the host-side split and dab draws that option never
  scaled

Run: python -B -m unittest training.fast.test_narrow
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.fast import narrow
from training.fast import test_support as ts

AVAILABLE = ts.available()
WIDTHS = {'amounts': .5, 'choices': .7, 'curve': .35}


class Parts(unittest.TestCase):
    """Head groups from head specifications alone (no decoder, no renderer)."""

    HEADS = [{'name': 'exposure__Exposure2012', 'kind': 'normal', 'low': -5., 'high': 5., 'defaults': (0.,)},
             {'name': 'mask_linear_zero', 'kind': 'normal', 'low': -2., 'high': 3., 'defaults': ()},
             {'name': 'exposure_presence', 'kind': 'presence'},
             {'name': 'node_kind', 'kind': 'categorical', 'values': ('linear', 'radial', 'brush')},
             {'name': 'coverage_curve_y', 'kind': 'categorical', 'values': tuple(range(256))},
             {'name': 'coverage_curve_x', 'kind': 'knot_vector', 'size': 256, 'minimum': 2, 'maximum': 64},
             {'name': 'hsl_fields', 'kind': 'knot_vector', 'size': 24, 'minimum': 1, 'maximum': 24},
             {'name': 'grain__GrainSeed', 'kind': 'uniform_integer'}]

    def test_every_output_row_has_one_group(self):
        want = [[('amounts', 'shift', 1, 2), ('choices', 'scale', 2, 4)], [('amounts', 'shift', 1, 2)],
                [('choices', 'scale', 0, 1)], [('choices', 'scale', 0, 3)], [('curve', 'scale', 0, 256)],
                [('curve', 'scale', 0, 256)], [('choices', 'scale', 0, 24)], []]
        self.assertEqual([narrow.head_parts(h) for h in self.HEADS], want)
        self.assertEqual([narrow.output_width(h) for h in self.HEADS], [4, 2, 1, 3, 256, 256, 24, 0])
        groups = narrow.HeadGroups(self.HEADS)
        self.assertEqual(groups.main.tolist(), [0, 0, 1, 1, 2, 2, 1, -1])
        self.assertEqual(groups.has_atoms.tolist(), [True] + [False] * 7)
        self.assertEqual(groups.table()[0], {'head': 'exposure__Exposure2012',
                                             'parts': [{'group': 'amounts', 'change': 'shift', 'rows': [1, 2]},
                                                       {'group': 'choices', 'change': 'scale', 'rows': [2, 4]}]})

    def test_widths_are_checked(self):
        self.assertEqual(narrow.check_widths({'amounts': 1, 'choices': '0.7', 'curve': .35}),
                         {'amounts': 1., 'choices': .7, 'curve': .35})
        for bad in ({'amounts': .5, 'choices': .7}, {'amounts': 0., 'choices': 1., 'curve': 1.},
                    {'amounts': 1.2, 'choices': 1., 'curve': 1.}, {'amounts': float('nan'), 'choices': 1., 'curve': 1.},
                    {'amounts': .5, 'choices': 1., 'curve': 1., 'masks': 1.}, [.5, 1., 1.]):
            with self.assertRaises(ValueError):
                narrow.check_widths(bad)

    def test_state_dict_rows(self):
        """Exactly the listed rows change, by exactly the stated amount; the rest is the same tensor."""
        g = torch.Generator().manual_seed(0)
        state = {'final_norm.weight': torch.randn(5, generator=g, dtype=torch.float64)}
        for i, head in enumerate(self.HEADS):
            width = narrow.output_width(head)
            if width:                                   # the fixed uniform law has no output layer
                state['output_heads.%d.weight' % i] = torch.randn(width, 5, generator=g, dtype=torch.float64)
                state['output_heads.%d.bias' % i] = torch.randn(width, generator=g, dtype=torch.float64)
        new, report = narrow.narrow_state(state, self.HEADS, WIDTHS)
        self.assertIs(new['final_norm.weight'], state['final_norm.weight'])
        self.assertEqual(report['layers_changed'], 7)
        w0, b0 = state['output_heads.0.weight'], state['output_heads.0.bias']
        self.assertTrue(torch.equal(new['output_heads.0.weight'][:2], w0[:2]))             # centre and log-sigma rows
        self.assertTrue(torch.equal(new['output_heads.0.bias'][:1], b0[:1]))
        self.assertAlmostEqual(float(new['output_heads.0.bias'][1] - b0[1]), math.log(.5), places=14)
        self.assertLess(float((new['output_heads.0.weight'][2:] - w0[2:] / .7).abs().max()), 1e-14)
        self.assertLess(float((new['output_heads.0.bias'][2:] - b0[2:] / .7).abs().max()), 1e-14)
        self.assertLess(float((new['output_heads.4.weight'] - state['output_heads.4.weight'] / .35).abs().max()), 1e-13)
        self.assertLess(float((new['output_heads.6.bias'] - state['output_heads.6.bias'] / .7).abs().max()), 1e-13)
        self.assertEqual(report['rounding'], {'logit_rows_largest_relative_error': 0.,
                                              'log_sigma_bias_largest_error_nats': 0.})
        # width 1 everywhere: nothing is touched
        same, report = narrow.narrow_state(state, self.HEADS, {g: 1. for g in narrow.GROUPS})
        self.assertEqual(report['layers_changed'], 0)
        self.assertTrue(all(same[k] is state[k] for k in state))
        # only the amounts: logit rows keep their tensors' values
        amounts, _ = narrow.narrow_state(state, self.HEADS, {'amounts': .5, 'choices': 1., 'curve': 1.})
        self.assertTrue(torch.equal(amounts['output_heads.3.weight'], state['output_heads.3.weight']))
        self.assertTrue(torch.equal(amounts['output_heads.0.weight'], w0))
        self.assertAlmostEqual(float(amounts['output_heads.1.bias'][1] - state['output_heads.1.bias'][1]),
                               math.log(.5), places=14)
        # a head list that does not describe the weights is refused
        with self.assertRaisesRegex(ValueError, 'does not describe these weights'):
            narrow.narrow_state(state, self.HEADS[1:] + self.HEADS[:1], WIDTHS)
        with self.assertRaisesRegex(ValueError, 'beyond'):
            narrow.narrow_state(state, self.HEADS[:-2], WIDTHS)
        with self.assertRaisesRegex(ValueError, 'no output layer'):
            narrow.narrow_state(state, self.HEADS + self.HEADS[:1], WIDTHS)

    def test_stored_precision_rounding_is_measured(self):
        """bfloat16 weights (the real decoder's format): dividing by a power of two is exact, any
        other width is rounded, and the report says by how much."""
        g = torch.Generator().manual_seed(1)
        state = {}
        for i, head in enumerate(self.HEADS):
            width = narrow.output_width(head)
            if width:
                state['output_heads.%d.weight' % i] = torch.randn(width, 5, generator=g).to(torch.bfloat16)
                state['output_heads.%d.bias' % i] = torch.randn(width, generator=g).to(torch.bfloat16)
        halves, report = narrow.narrow_state(state, self.HEADS, {'amounts': 1., 'choices': .5, 'curve': .5})
        self.assertEqual(report['rounding']['logit_rows_largest_relative_error'], 0.)
        self.assertEqual(halves['output_heads.3.weight'].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(halves['output_heads.3.weight'].float(), state['output_heads.3.weight'].float() * 2))
        _, report = narrow.narrow_state(state, self.HEADS, WIDTHS)
        rounding = report['rounding']
        self.assertGreater(rounding['logit_rows_largest_relative_error'], 0.)
        self.assertLess(rounding['logit_rows_largest_relative_error'], 2 ** -8)     # half a unit in bf16's last place
        self.assertGreater(rounding['log_sigma_bias_largest_error_nats'], 0.)
        self.assertLess(rounding['log_sigma_bias_largest_error_nats'], 2 ** -6)


class KnotVector(unittest.TestCase):
    """The knot-vector law by enumeration: dividing the logits by w gives every whole set of
    positions its probability to the power 1/w, renormalised over the allowed sets. The preview
    option's position-by-position scaling gives a different law."""

    LOGITS = [2., 2., -1., -1., .5, 0.]
    MINIMUM, MAXIMUM, WIDTH = 2, 3, .35

    def sets(self):
        n = len(self.LOGITS)
        return [bits for bits in itertools.product((False, True), repeat=n)
                if self.MINIMUM <= sum(bits) <= self.MAXIMUM]

    def law(self, logits):
        from training.fast import laws
        sets = self.sets()
        bits = torch.tensor(sets)
        x = torch.tensor(logits, dtype=torch.float64).expand(len(sets), -1)
        raw, _ = laws.cardinality(x, bits, self.MINIMUM, self.MAXIMUM)
        return raw.exp()

    def test_logits_over_w_is_the_whole_set_law_to_the_power(self):
        original = self.law(self.LOGITS)
        self.assertAlmostEqual(float(original.sum()), 1., places=12)
        narrowed = self.law([v / self.WIDTH for v in self.LOGITS])
        want = original.pow(1 / self.WIDTH)
        want = want / want.sum()
        self.assertLess(float((narrowed - want).abs().max()), 1e-12)
        self.assertGreater(float(narrowed.max()), float(original.max()))             # it did narrow

    def test_sampling_the_copy_draws_that_law_and_sample_noise_does_not(self):
        from training.fast import sampler
        sets = self.sets()
        index = {bits: i for i, bits in enumerate(sets)}
        want = self.law([v / self.WIDTH for v in self.LOGITS]).numpy()
        n = 40000

        def frequencies(logits, noise):
            self.addCleanup(setattr, sampler, 'NOISE', 1.0)
            sampler.NOISE = noise
            g = torch.Generator().manual_seed(7)
            drawn = sampler.sample_cardinality(torch.tensor(logits, dtype=torch.float64).expand(n, -1).contiguous(),
                                               self.MINIMUM, self.MAXIMUM, g)
            sampler.NOISE = 1.0
            counts = np.zeros(len(sets))
            for row in drawn.tolist():
                counts[index[tuple(row)]] += 1
            return counts / n
        copy_law = frequencies([v / self.WIDTH for v in self.LOGITS], 1.0)          # the copy, normal setting
        preview = frequencies(self.LOGITS, self.WIDTH)                              # --sample-noise on the original
        tolerance = 4 * math.sqrt(.25 / n)                                           # four standard errors at most
        self.assertLess(float(np.abs(copy_law - want).max()), tolerance)
        self.assertGreater(float(np.abs(preview - want).max()), 5 * tolerance)       # a different law


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class Copy(unittest.TestCase):
    """The tiny decoder on sampled edits that hold every law kind."""

    @classmethod
    def setUpClass(cls):
        from action_units_v2 import digest
        from policy_decoder_v1 import observe_rasters
        from training.fast import engine, rl, sampler
        from training.fast.batch import DecoderSchema
        f = ts.frame()
        cls.decoder = ts.bias_decoder(ts.tiny_decoder(3), 3)
        cls.tables = engine.Tables(f['profile'], f['schema'], cls.decoder.config)
        cls.schema = DecoderSchema.from_decoder(cls.decoder)
        cls.groups = narrow.HeadGroups(list(cls.decoder.config.heads))
        source = ts.source_image()
        sha = digest(f['renderer'].identity)
        observe = lambda s: observe_rasters(f['renderer'], source, s, expected_renderer_sha256=sha).body
        memories = [ts.memory_bank(cls.decoder, source, tokens=n, seed=s) for n, s in ((6, 1), (4, 2), (5, 3), (7, 4))]
        cls.block_taps = [[m.hidden_states[i][0] for i in cls.decoder.config.memory_layers] for m in memories]
        cls.taps = [torch.cat([b[i] for b in cls.block_taps]) for i in range(3)]
        cls.block_tokens = [6, 4, 5, 7]
        cls.records, cls.blocks = [], []
        for seed in (5, 6, 7):
            logs = [engine.Log('s%d_r%d' % (seed, i)) for i in range(16)]
            rollouts = [{'gen': engine.rollout(cls.tables, log), 'log': log, 'block': i // 4}
                        for i, log in enumerate(logs)]
            smp = sampler.Sampler(cls.tables, cls.decoder, seed=seed)
            done = sampler.run_rollouts(smp, rollouts, cls.taps, cls.block_tokens,
                                        rasterize=lambda b, s: sampler.InlineRaster(engine._raster_rows(observe(s))))
            for i, log in enumerate(done):
                if log.terminal != 'held':
                    cls.records.append(engine.compile_log(cls.tables, log))
                    cls.blocks.append(i // 4)
        cls.prepared = rl.prepare(cls.records, cls.blocks, cls.block_tokens, cls.schema, 'cpu', kl_atoms=True,
                                  labels=True)
        cls.bank = rl.bank_of(cls.decoder, cls.prepared, cls.taps).detach()

    def entries(self):
        return self.prepared['bank']['kinds']

    def narrowed_outputs(self, entry, x, widths):
        """The narrowed law's outputs from the original's, written out per law kind (independent of
        narrow.transform_outputs and of the weights)."""
        from training.fast.batch import K_BERN, K_CARD, K_CAT, K_CCNORM, K_CNORM, K_LUM
        names = [self.schema.heads[h].name for h in narrow.decision_heads(self.prepared, entry)]
        kind = entry['kind']
        out = x.clone()
        if kind in (K_CNORM, K_CCNORM, K_LUM):
            out[:, 1] = x[:, 1] + math.log(widths['amounts'])
            if kind != K_LUM:
                out[:, 2:] = x[:, 2:] / widths['choices']              # -inf padding stays -inf
            return out
        divisor = torch.tensor([widths['curve'] if name in ('coverage_curve_x', 'coverage_curve_y')
                                else widths['choices'] for name in names], dtype=torch.float64)[:, None]
        self.assertIn(kind, (K_BERN, K_CAT, K_CARD))
        return x / divisor

    def test_fixture_holds_every_law_kind(self):
        from training.fast.records import KINDS
        present = {KINDS[e['kind']] for e in self.entries()}
        self.assertEqual(present, set(KINDS))
        names = {self.schema.heads[h].name for e in self.entries() for h in narrow.decision_heads(self.prepared, e)}
        for name in ('coverage_curve_x', 'coverage_curve_y', 'hsl_fields', 'mask_luminance_range', 'dab_fields'):
            self.assertIn(name, names)
        self.assertTrue(any(n.startswith('coverage_curves_Parametric') and n.endswith('Split') for n in names))

    def test_copy_equals_the_narrowed_law_decision_by_decision(self):
        from training.fast import rl
        from training.fast.batch import K_BERN, K_CARD, K_CAT, K_CCNORM, K_CNORM, K_LUM, K_UNIF
        twin, report = narrow.narrow_decoder(self.decoder, WIDTHS)
        self.assertGreater(report['layers_changed'], 150)
        bank = rl.bank_of(twin, self.prepared, self.taps).detach()
        # the tiny random decoder puts a few wide-range sliders within ln 2 of their sigma floor; the
        # census says which, and everywhere else sigma must be exactly halved
        census = narrow.floor_census([(self.bank, self.prepared)], amounts_width=WIDTHS['amounts'], narrowed=False)
        self.assertGreater(census['slider_decisions'], 1000)
        self.assertLess(census['share'], .02)
        self.assertEqual(census, {**narrow.floor_census([(bank, self.prepared)], amounts_width=WIDTHS['amounts'],
                                                        narrowed=True)})
        checked = stopped = 0
        for entry in self.entries():
            kind = entry['kind']
            if kind == K_UNIF:
                continue                                   # the fixed uniform law has no outputs
            x_o, x_c = narrow.entry_outputs(self.bank, entry), narrow.entry_outputs(bank, entry)
            x_n = self.narrowed_outputs(entry, x_o, WIDTHS)
            finite = torch.isfinite(x_n)
            self.assertTrue(torch.equal(finite, torch.isfinite(x_c)))
            self.assertLess(float((x_c - x_n)[finite].abs().max()), 1e-11)
            # the probability of the recorded value: the copy scored by the trainer's own laws against
            # the trainer's laws on the narrowed outputs
            p_copy, p_want = rl._law(kind, x_c, entry), rl._law(kind, x_n, entry)
            self.assertTrue(torch.isfinite(p_copy).all())
            self.assertLess(float((p_copy - p_want).abs().max()), 1e-10)
            self.assertGreater(float((p_copy - rl._law(kind, x_o, entry)).abs().max()), 1e-3)   # it is a different law
            # and the whole law of the decision, not only the recorded value
            if kind == K_BERN:
                p_o, p_c = torch.sigmoid(x_o[:, 0]), torch.sigmoid(x_c[:, 0])
                w = WIDTHS['choices']
                want = p_o.pow(1 / w) / (p_o.pow(1 / w) + (1 - p_o).pow(1 / w))
                self.assertLess(float((p_c - want).abs().max()), 1e-12)
            elif kind == K_CAT:
                names = [self.schema.heads[h].name for h in narrow.decision_heads(self.prepared, entry)]
                w = torch.tensor([WIDTHS['curve'] if n == 'coverage_curve_y' else WIDTHS['choices'] for n in names],
                                 dtype=torch.float64)[:, None]
                log_o, log_c = torch.log_softmax(x_o, dim=1), torch.log_softmax(x_c, dim=1)
                want = torch.log_softmax(log_o / w, dim=1)             # p^(1/w), renormalised over the support
                support = ~entry['pad']
                self.assertLess(float((log_c - want)[support].abs().max()), 1e-10)
            elif kind in (K_CNORM, K_CCNORM, K_LUM):
                floor = narrow.slider_floor(entry)
                sigma_o, sigma_c = torch.maximum(x_o[:, 1], floor).exp(), torch.maximum(x_c[:, 1], floor).exp()
                reach = narrow.within_reach_of_floor(self.bank, entry, amounts_width=WIDTHS['amounts'], narrowed=False)
                self.assertLess(float((sigma_c / sigma_o - WIDTHS['amounts'])[~reach].abs().max()), 1e-12)
                if reach.any():                                  # stopped at the floor: narrower, but not halved
                    self.assertGreater(float((sigma_c / sigma_o)[reach].min()), WIDTHS['amounts'])
                    self.assertLess(float((sigma_c - floor.exp())[reach].abs().max()), 1e-15)
                    stopped += int(reach.sum())
                self.assertTrue(torch.equal(x_c[:, 0], x_o[:, 0]) or float((x_c[:, 0] - x_o[:, 0]).abs().max()) < 1e-12)
                if kind != K_LUM:
                    log_o, log_c = torch.log_softmax(x_o[:, 2:], dim=1), torch.log_softmax(x_c[:, 2:], dim=1)
                    want = torch.log_softmax(log_o / WIDTHS['choices'], dim=1)
                    support = torch.isfinite(log_o)
                    self.assertLess(float((log_c - want)[support].abs().max()), 1e-10)
            else:
                self.assertEqual(kind, K_CARD)             # by enumeration in KnotVector; here: logits / w
            checked += int(entry['record'].numel())
        self.assertGreater(checked, 500)
        self.assertEqual(stopped, census['within_reach_of_floor'])
        # narrow.transform_outputs is the same definition, head by head
        for h, head in enumerate(self.decoder.config.heads):
            if not head.output_width:
                continue
            g = torch.Generator().manual_seed(h)
            features = torch.randn(3, self.decoder.output_heads[h].in_features, generator=g, dtype=torch.float64)
            want = narrow.transform_outputs(self.decoder.output_heads[h](features), self.groups.parts[h], WIDTHS)
            self.assertLess(float((twin.output_heads[h](features) - want).abs().max()), 1e-11)
        # nothing but the output layers moved
        for (name, a), (_, b) in zip(self.decoder.named_parameters(), twin.named_parameters()):
            if not name.startswith('output_heads.'):
                self.assertTrue(torch.equal(a, b), name)

    def test_amounts_only_leaves_every_choice_alone(self):
        """Arm 1 of the width measurement: amounts and curve shape narrowed, choices at 1."""
        from training.fast import rl
        from training.fast.batch import K_BERN, K_CAT
        widths = {'amounts': .35, 'choices': 1., 'curve': .5}
        twin, _ = narrow.narrow_decoder(self.decoder, widths)
        bank = rl.bank_of(twin, self.prepared, self.taps).detach()
        for entry in self.entries():
            if entry['kind'] not in (K_BERN, K_CAT):
                continue
            names = np.asarray([self.schema.heads[h].name for h in narrow.decision_heads(self.prepared, entry)])
            x_o, x_c = narrow.entry_outputs(self.bank, entry), narrow.entry_outputs(bank, entry)
            same = torch.from_numpy(names != 'coverage_curve_y')
            finite = torch.isfinite(x_o)
            self.assertTrue(torch.equal(x_c[same][finite[same]], x_o[same][finite[same]]))
            if (~same).any():
                self.assertGreater(float((x_c[~same] - x_o[~same])[finite[~same]].abs().max()), 1e-3)

    def test_sigma_floor_is_where_the_copy_is_not_the_narrowed_law(self):
        """A slider whose log-sigma sits 0.3 nats above its floor cannot be halved (ln 2 = 0.69): the
        copy's sigma stops at the floor. The census counts exactly those decisions, from the original's
        outputs and from the copy's."""
        from training.fast import rl
        from training.fast.batch import K_CNORM
        entry = next(e for e in self.entries() if e['kind'] == K_CNORM)
        heads = narrow.decision_heads(self.prepared, entry)
        head = int(np.bincount(heads).argmax())                     # the slider with most decisions here
        spec = self.decoder.config.heads[head]
        floor = math.log(1e-3 * (spec.high - spec.low))
        low = copy.deepcopy(self.decoder)
        with torch.no_grad():
            low.output_heads[head].weight[1].zero_()
            low.output_heads[head].bias[1] = floor + .3
        widths = {'amounts': .5, 'choices': 1., 'curve': 1.}
        twin, _ = narrow.narrow_decoder(low, widths)
        bank_o = rl.bank_of(low, self.prepared, self.taps).detach()
        bank_c = rl.bank_of(twin, self.prepared, self.taps).detach()
        # the head's decisions, plus the few other decisions the unchanged decoder already has near a floor
        before = narrow.within_reach_of_floor(self.bank, entry, amounts_width=.5, narrowed=False).numpy()
        elsewhere = narrow.floor_census([(self.bank, self.prepared)], amounts_width=.5,
                                        narrowed=False)['within_reach_of_floor'] - int(before.sum())
        n_head = int(((heads == head) | before).sum()) + elsewhere
        self.assertGreater(int((heads == head).sum()), 20)
        for bank, narrowed in ((bank_o, False), (bank_c, True)):
            census = narrow.floor_census([(bank, self.prepared)], amounts_width=.5, narrowed=narrowed)
            self.assertEqual(census['within_reach_of_floor'], n_head)
            self.assertAlmostEqual(census['margin_nats'], math.log(2), places=12)
            self.assertAlmostEqual(census['share'], n_head / census['slider_decisions'], places=12)
        x_o, x_c = narrow.entry_outputs(bank_o, entry), narrow.entry_outputs(bank_c, entry)
        log_floor = narrow.slider_floor(entry)
        ratio = torch.maximum(x_c[:, 1], log_floor).exp() / torch.maximum(x_o[:, 1], log_floor).exp()
        at = torch.from_numpy(heads == head)
        clear = torch.from_numpy(~((heads == head) | before))
        self.assertLess(float((ratio[clear] - .5).abs().max()), 1e-12)              # exact everywhere else
        self.assertLess(float((ratio[at] - math.exp(-.3)).abs().max()), 1e-12)      # stopped at the floor: 0.74, not 0.5
        # with a margin the width can reach, the same head is exact again
        with torch.no_grad():
            low.output_heads[head].bias[1] = floor + .7
        bank_o = rl.bank_of(low, self.prepared, self.taps).detach()
        self.assertFalse(bool(narrow.within_reach_of_floor(bank_o, entry, amounts_width=.5, narrowed=False)[at].any()))

    def test_host_draws_the_preview_option_never_scaled(self):
        """Curve split positions and brush dab fields are drawn on the host from the raw head outputs:
        --sample-noise left them at full width; the copy's outputs narrow them."""
        from training.fast import engine, sampler

        class Host:
            t = self.tables
        split = 'coverage_curves_ParametricMidtoneSplit'
        head = self.tables.head_index[split]
        self.assertEqual(self.tables.special[head], engine.LAW_SPLIT)
        request = type('Request', (), {'queries': [(split, 'curves', -1, (), 0, 0)]})()
        raw = np.array([50., math.log(8.), 6., -6.])                 # centre 50, sigma 8, almost never the default

        def draws(outputs, noise, n=400):
            self.addCleanup(setattr, sampler, 'NOISE', 1.0)
            sampler.NOISE = noise
            host = Host()
            host.cpu_generator = torch.Generator().manual_seed(3)
            result = sampler.StageResult(host, np.zeros(1), outputs, np.array([0, 4]), request)
            values = [result.split(0, self.tables.heads[head], 1., 99., 50.) for _ in range(n)]
            sampler.NOISE = 1.0
            return np.asarray(values)
        full = draws(raw, 1.0)
        self.assertTrue(np.array_equal(draws(raw, .05), full))       # the preview scale does nothing here
        narrowed = draws(np.asarray(narrow.transform_outputs(torch.from_numpy(raw), self.groups.parts[head],
                                                             {'amounts': .25, 'choices': 1., 'curve': 1.})), 1.0)
        self.assertLess(narrowed.std(), .4 * full.std())             # a quarter of the sigma
        self.assertGreater(narrowed.std(), .15 * full.std())
        # brush dab optional fields: one host draw per dab from the head's logits
        dab = self.tables.head_index['dab_fields']
        self.assertEqual(self.tables.special[dab], engine.LAW_DAB)
        request = type('Request', (), {'queries': [('dab_fields', 'mask', 0, (), 0, 0)]})()
        logits = np.array([1., .5, 0., -.5, 0., .2, -1., .3])

        def dab_draws(outputs, noise):
            self.addCleanup(setattr, sampler, 'NOISE', 1.0)
            sampler.NOISE = noise
            host = Host()
            host.rng = np.random.default_rng(4)
            result = sampler.StageResult(host, np.zeros(1), outputs, np.array([0, 8]), request)
            values = [result.categorical(0, k) for k in range(1024)]
            sampler.NOISE = 1.0
            return np.bincount(values, minlength=8) / 1024.
        full = dab_draws(logits, 1.0)
        self.assertTrue(np.array_equal(dab_draws(logits, .05), full))
        narrowed = dab_draws(np.asarray(narrow.transform_outputs(torch.from_numpy(logits), self.groups.parts[dab],
                                                                 {'amounts': 1., 'choices': .25, 'curve': 1.})), 1.0)
        self.assertGreater(narrowed[0], full[0] + .3)                # the most likely choice takes most draws

    def test_tool_writes_a_policy_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            source = work / 'pass_6'
            source.mkdir()
            backbone = {'model.language_model.norm.weight': torch.arange(4.)}
            torch.save(backbone, source / 'backbone.pt')
            torch.save(self.decoder.state_dict(), source / 'decoder.pt')
            (source / 'STATE.json').write_text(json.dumps({'stage': 'action', 'updates': 9324, 'pass': 6}))
            torch.save({'steps': 1}, source / 'moments.pt')
            heads = [dict(name=h.name, kind=h.kind, values=h.values, defaults=h.defaults, size=h.size, low=h.low,
                          high=h.high, minimum=h.minimum, maximum=h.maximum, stages=h.stages)
                     for h in self.decoder.config.heads]
            (work / 'META.pkl').write_bytes(pickle.dumps({'decoder_config': {'heads': heads, 'operations': []}}))
            self.assertEqual(narrow.meta_heads(work / 'META.pkl'), heads)
            out = work / 'narrowed'
            record = narrow.write_narrowed(source, out, narrow.meta_heads(work / 'META.pkl'), WIDTHS)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ['NARROWING.json', 'STATE.json', 'backbone.pt', 'decoder.pt'])     # no moments.pt
            self.assertEqual((out / 'backbone.pt').read_bytes(), (source / 'backbone.pt').read_bytes())
            self.assertEqual(record['backbone'], 'hard link')
            self.assertTrue(record['source']['moments_not_carried'])
            self.assertEqual(record['widths'], WIDTHS)
            self.assertEqual(record['source']['decoder_sha256'], narrow.file_sha256(source / 'decoder.pt'))
            self.assertEqual(record['decoder_sha256'], narrow.file_sha256(out / 'decoder.pt'))
            self.assertEqual(json.loads((out / 'STATE.json').read_text()),
                             {'stage': 'action', 'updates': 9324, 'pass': 6, 'narrowing': WIDTHS})
            self.assertEqual(narrow.read_record(out)['widths'], WIDTHS)
            self.assertIsNone(narrow.read_record(source))
            self.assertEqual(len(record['groups']), len(heads))
            # the written decoder is the in-memory copy
            twin, _ = narrow.narrow_decoder(self.decoder, WIDTHS)
            written = torch.load(out / 'decoder.pt')
            for name, value in twin.state_dict().items():
                self.assertTrue(torch.equal(written[name], value), name)
            self.assertFalse(list(work.glob('*.tmp')))
            with self.assertRaisesRegex(ValueError, 'exists'):
                narrow.write_narrowed(source, out, heads, WIDTHS)
            with self.assertRaisesRegex(ValueError, 'already a narrowed copy'):
                narrow.write_narrowed(out, work / 'twice', heads, WIDTHS)
            with self.assertRaisesRegex(ValueError, 'is missing'):
                narrow.write_narrowed(work, work / 'bad', heads, WIDTHS)
            with self.assertRaises(ValueError):
                narrow.write_narrowed(source, work / 'wide', heads, {'amounts': 1.5, 'choices': 1., 'curve': 1.})
            self.assertFalse((work / 'wide').exists())
            copied = narrow.write_narrowed(source, work / 'copied', heads, WIDTHS, link=False)
            self.assertEqual(copied['backbone'], 'copy')


if __name__ == '__main__':
    unittest.main()
