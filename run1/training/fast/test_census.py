"""CPU checks for the loss split and slider census (training.fast.census).

Float64 tiny decoder on the test_fast synthetic originals (all seven law
kinds). The census must reproduce the trainer's per-original SFT loss from its
per-event contributions, keep training batches unchanged when off, and its
limit/default probabilities must equal the ORIGINAL law classes' atom masses
(policy_probability_v1: CensoredNormal, ConditionalCensoredNormal,
LuminanceCensoring), including at the 1e-3 scale floor.
Run: python -m unittest training.fast.test_census  (from the repo root)
"""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from training.fast import test_fast
from training.fast.batch import K_CARD, K_CCNORM, K_CNORM, K_LUM, DecoderSchema, collate
from training.fast.census import Census, _kind_log_probs, slider_terms
from training.fast.decoder import decoder_outputs, stage_nll, to_torch
from training.fast.records import GROUPS, compile_result
from policy_decoder_v1 import SharedDecoder
from policy_probability_v1.conditional import ConditionalCensoredNormal, LuminanceCensoring
from policy_probability_v1.distributions import CensoredNormal


class CensusChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.decoder = SharedDecoder(test_fast.config()).to(test_fast.DTYPE).eval()
        self.schema = DecoderSchema.from_decoder(self.decoder)
        self.items = [test_fast.build_record(self.decoder, seed, tokens)
                      for seed, tokens in ((1, 5), (2, 9), (3, 3), (4, 6), (7, 4))]
        self.records = [compile_result(result, self.decoder.config, pair_id=str(i),
                                       tokens={'input_ids': list(range(memory.hidden_states[0].shape[1])),
                                               'image_grid_thw': [1, 1, 1]})
                        for i, (result, memory) in enumerate(self.items)]
        self.taps = [torch.cat([memory.hidden_states[i][0] for _, memory in self.items]).detach()
                     for i in self.decoder.config.memory_layers]

    def _batch(self, census):
        return to_torch(collate(self.records, self.schema, loss_denominator=len(self.records), bucket_ratio=4.,
                                census=census))

    def _bank(self, batch):
        with torch.no_grad():
            return decoder_outputs(self.decoder, batch, self.taps)

    def test_training_batches_unchanged_when_off(self):
        plain, labelled = self._batch(False), self._batch(True)
        self.assertNotIn('census_host', plain)
        self.assertIn('census_host', labelled)
        self.assertTrue(all('members_host' not in c for c in plain['bank']['kinds']))
        bank = self._bank(plain)
        loss0, sft0, _ = stage_nll(bank, plain)
        loss1, sft1, _ = stage_nll(self._bank(labelled), labelled)
        self.assertEqual(float(loss0), float(loss1))
        self.assertTrue(torch.equal(sft0, sft1))

    def test_contributions_reproduce_sft_loss(self):
        batch = self._batch(True)
        bank = self._bank(batch)
        _, sft, _ = stage_nll(bank, batch)
        acc = Census([h.name for h in self.schema.heads], list(self.schema.operations))
        acc.add(bank, batch, sft)
        acc.add(bank, batch, sft)            # a second batch: record offsets accumulate
        self.assertLess(acc.max_sft_mismatch, 1e-12)
        report = acc.report()
        self.assertEqual(report['records'], 2 * len(self.records))
        self.assertAlmostEqual(report['sft_mean'], float(sft.mean()), places=10)
        self.assertAlmostEqual(report['sft_mean_from_contributions'], float(sft.mean()), places=10)
        self.assertAlmostEqual(sum(r['sft_share'] for r in report['loss_split']), 1., places=12)
        self.assertAlmostEqual(sum(r['sft_share'] for r in report['stage_totals']), 1., places=12)
        counts = batch['group_counts'].view(-1, len(GROUPS)).sum(dim=0)
        for row in report['stage_totals']:
            self.assertEqual(row['events'], 2 * int(counts[GROUPS.index(row['group'])]))
        # Per-stage figure equals the trainer's held-out stage means.
        _, _, _, means, present = stage_nll(bank, batch, details=True)
        for row in report['stage_totals']:
            g = GROUPS.index(row['group'])
            expected = float(means[present[:, g] > 0, g].mean())
            self.assertAlmostEqual(row['stage_figure_mean_of_original_means'], expected, places=10)
        knots = [r for r in report['loss_split'] if r['kind'] == 'cardinality']
        self.assertTrue(knots)
        for r in knots:
            self.assertGreater(r['positions'], r['events'])
            self.assertAlmostEqual(r['nll_per_position'], r['nll_per_event'] * r['events'] / r['positions'], places=10)
        for r in report['loss_split']:
            if r['kind'] != 'cardinality':
                self.assertEqual(r['positions'], r['events'])
        sliders = report['sliders']
        self.assertEqual(set(sliders['by_kind']),
                         {'censored_normal', 'conditional_censored_normal', 'luminance'})
        self.assertEqual(sliders['all']['events'], sum(v['events'] for v in sliders['by_kind'].values()))

    def _check_against_original(self, bank, batch):
        meta = {k: np.asarray(v) for k, v in batch['census_host'].items()}
        checked = {K_CNORM: 0, K_CCNORM: 0, K_LUM: 0}
        floors = 0
        for c in batch['bank']['kinds']:
            if c['kind'] not in checked:
                continue
            members = np.asarray(c['members_host'])
            _, _, x = _kind_log_probs(bank, c)
            terms = slider_terms(c['kind'], x, c, meta['float'][members], meta['int'][members])
            for e, m in enumerate(members):
                fl, it = meta['float'][m], meta['int'][m]
                mean, log_scale = x[e, 0], x[e, 1]
                if c['kind'] == K_LUM:
                    previous, value = float(fl[0]), float(fl[1])
                    law = LuminanceCensoring(previous, mean, log_scale)
                    atoms = [previous, 1.] if previous < 1. else [1.]
                    p_limit = sum(math.exp(float(law.atom_log_mass(a))) for a in atoms)
                    p_default = 0.
                    sigma = float(law.base.sigma)
                    span = 1. - previous
                    floor = log_scale <= math.log(1e-3)
                else:
                    low, high, value = float(fl[0]), float(fl[1]), float(fl[2])
                    defaults = tuple(float(v) for v in fl[3:3 + int(it[0])])
                    logits = x[e, 2:3 + len(defaults)] if defaults else None
                    base = CensoredNormal(low, high, mean, log_scale, defaults=defaults, atom_logits=logits)
                    sigma, span = float(base.sigma), high - low
                    floor = log_scale <= math.log(1e-3 * span)
                    if c['kind'] == K_CNORM:
                        p_limit = sum(math.exp(float(base.atom_log_mass(a))) for a in dict.fromkeys((low, high)))
                        p_default = sum(math.exp(float(base.log_weights[i + 1])) for i in range(len(defaults)))
                    else:
                        law = ConditionalCensoredNormal(base, float(fl[5]), float(fl[6]))
                        mass = lambda a: math.exp(float(base.atom_log_mass(a) - law.log_normalizer))  # noqa: E731
                        p_limit = sum(mass(a) for a in law.atoms if a in (low, high))
                        p_default = sum(mass(a) for a in law.atoms if a in defaults)
                self.assertAlmostEqual(float(terms['p_limit'][e]), p_limit, places=12)
                self.assertAlmostEqual(float(terms['p_default'][e]), p_default, places=12)
                self.assertAlmostEqual(float(terms['sigma_fraction'][e]), sigma / span, places=12)
                self.assertEqual(bool(terms['at_floor'][e]), bool(floor))
                floors += bool(floor)
                if bool(terms['human_atom'][e]):
                    self.assertTrue(math.isnan(terms['z'][e]))
                else:
                    self.assertAlmostEqual(float(terms['z'][e]), (value - float(mean)) / sigma, places=10)
                checked[c['kind']] += 1
        self.assertTrue(all(checked.values()), checked)
        return floors, sum(checked.values())

    def test_slider_terms_equal_original_laws(self):
        batch = self._batch(True)
        bank = self._bank(batch)
        self._check_against_original(bank, batch)
        # Every slider at the 1e-3 floor: overwrite the bank with a very negative log-scale.
        floors, total = self._check_against_original(torch.full_like(bank, -30.), batch)
        self.assertEqual(floors, total)
        # Wide predictions put real mass on both limits.
        floors, _ = self._check_against_original(torch.full_like(bank, 3.), batch)
        self.assertEqual(floors, 0)

    def test_knot_positions_and_bits(self):
        batch = self._batch(True)
        acc = Census([h.name for h in self.schema.heads], list(self.schema.operations))
        acc.add(self._bank(batch), batch)
        ev = {k: np.concatenate(v) for k, v in acc.events.items()}
        card = ev['kind'] == K_CARD
        sizes = {h.name: h.output_width for h in self.schema.heads}
        names = [h.name for h in self.schema.heads]
        for h, p, b in zip(ev['head'][card], ev['positions'][card], ev['bits_on'][card]):
            self.assertEqual(p, sizes[names[h]])
            self.assertTrue(0 <= b <= p)
        self.assertTrue((ev['positions'][~card] == 1).all())


if __name__ == '__main__':
    unittest.main()
