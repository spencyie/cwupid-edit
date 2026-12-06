import math
import unittest
from unittest.mock import patch
import torch
from . import CensoredNormal, ConditionalCensoredNormal, TraceSession
from action_units_v2 import digest


class ConditionalTests(unittest.TestCase):
    def test_continuous_quantile_rounding_to_a_global_atom_is_refused(self):
        d = ConditionalCensoredNormal(CensoredNormal(100., 101., 100., 0.), 99., 102.)
        # Select the continuous component and smallest positive uniform draw.
        # At this offset its quantile is below one binary64 ulp above the bound.
        with patch('torch.multinomial', return_value=torch.tensor([2])), patch('torch.randint', return_value=torch.tensor(1)):
            with self.assertRaisesRegex(ValueError, 'quantile unresolved'):
                d.sample(torch.Generator())

    def test_strict_conditioned_density_and_atoms_integrate_to_one(self):
        base = CensoredNormal(1., 99., 45., math.log(20.), defaults=(25., 50., 75.), atom_logits=[0., -.3, .2, -.5])
        d = ConditionalCensoredNormal(base, 25., 75.)
        self.assertEqual(d.atoms, (50.,))
        mass = sum((base.atom_log_mass(v)-d.log_normalizer).exp() for v in d.atoms)
        mass = mass+(base.normal_interval_log_mass(d.low, d.high)-d.log_normalizer).exp()
        self.assertAlmostEqual(float(mass), 1., places=14)
        self.assertEqual(float(d.log_prob(25.)), -math.inf); self.assertEqual(float(d.log_prob(75.)), -math.inf)
        step = 50/10000
        integration = sum(float(d.log_prob(25+(i+.5)*step).exp()) for i in range(10000))*step
        self.assertAlmostEqual(integration, float((base.normal_interval_log_mass(25., 75.)-d.log_normalizer).exp()), delta=1e-8)

    def test_global_endpoint_atoms_survive_only_if_neighbours_allow(self):
        base = CensoredNormal(1., 99., 0., math.log(5.))
        free = ConditionalCensoredNormal(base, 0., 100.)
        self.assertEqual(free.atoms, (1., 99.))
        for value in (1., 4., 99.): self.assertAlmostEqual(float(free.log_prob(value)-base.log_prob(value)), 0., places=14)
        strict = ConditionalCensoredNormal(base, 1., 50.)
        self.assertNotIn(1., strict.atoms); self.assertEqual(float(strict.log_prob(1.)), -math.inf)

    def test_inverse_cdf_samples_strict_support_without_candidate_resampling(self):
        base = CensoredNormal(0., 1., .5, math.log(.3))
        d = ConditionalCensoredNormal(base, .2, .8); generator = torch.Generator().manual_seed(9)
        samples = [d.sample(generator) for _ in range(400)]
        self.assertTrue(all(.2 < v < .8 for v in samples))
        self.assertAlmostEqual(sum(samples)/len(samples), .5, delta=.025)
        self.assertTrue(all(torch.isfinite(d.log_prob(v)) for v in samples))

    def test_mixed_conditional_sampler_matches_atom_and_cdf_probabilities(self):
        base = CensoredNormal(0., 1., .5, math.log(.3), defaults=(.5,), atom_logits=[.4, -.2])
        d = ConditionalCensoredNormal(base, .2, .8); rng = torch.Generator().manual_seed(27)
        samples = [d.sample(rng) for _ in range(1000)]
        atom = float((base.atom_log_mass(.5)-d.log_normalizer).exp())
        below = float((base.normal_interval_log_mass(.2, .4)-d.log_normalizer).exp())
        self.assertAlmostEqual(sum(x == .5 for x in samples)/1000, atom, delta=.04)
        self.assertAlmostEqual(sum(x < .4 for x in samples)/1000, below, delta=.04)
        with self.assertRaises(ValueError): d.sample(None)

    def test_far_tail_conditional_sampler_retains_finite_scores(self):
        for mean in (-10., 10.):
            d = ConditionalCensoredNormal(CensoredNormal(0., 1., mean, math.log(.2)), .3, .7)
            rng = torch.Generator().manual_seed(11)
            values = [d.sample(rng) for _ in range(10)]
            self.assertTrue(all(.3 < x < .7 for x in values))
            self.assertTrue(all(torch.isfinite(d.log_prob(v)) for v in values))

    def test_collapsed_original_domain_can_be_a_legal_fixed_atom(self):
        d = ConditionalCensoredNormal(CensoredNormal(25., 25., 0., 0.), 0., 50.)
        self.assertTrue(d.forced); self.assertEqual(d.sample(torch.Generator()), 25.)
        self.assertEqual(float(d.log_prob(25.)), 0.)
        with self.assertRaises(ValueError): ConditionalCensoredNormal(CensoredNormal(25., 25., 0., 0.), 25., 50.)

    def test_conditional_gradcheck_at_atom_and_density(self):
        for value in (.4, .5):
            def objective(mean, scale, logits):
                base = CensoredNormal(0., 1., mean, scale, defaults=(.5,), atom_logits=logits)
                return ConditionalCensoredNormal(base, .2, .8).log_prob(value)
            args = (torch.tensor(.3, dtype=torch.float64, requires_grad=True),
                torch.tensor(-1., dtype=torch.float64, requires_grad=True),
                torch.tensor([.2, -.1], dtype=torch.float64, requires_grad=True))
            self.assertTrue(torch.autograd.gradcheck(objective, args, eps=1e-6, atol=1e-6, rtol=1e-5))

    def test_sft_jacobian_uses_original_field_range_not_neighbour_gap(self):
        d = ConditionalCensoredNormal(CensoredNormal(1., 99., 45., math.log(20.)), 25., 75.)
        self.assertAlmostEqual(float(d.log_prob(40., normalized=True)-d.log_prob(40.)), math.log(98.))

    def test_empty_or_unrepresentable_strict_interval_fails_closed(self):
        base = CensoredNormal(0., 1., 0., 0.)
        for lo, hi in ((.7, .3), (2., 3.), (.5, math.nextafter(.5, 1.))):
            with self.assertRaises(ValueError): ConditionalCensoredNormal(base, lo, hi)

    def test_reference_neighbour_drift_is_refused(self):
        make = lambda lo: ConditionalCensoredNormal(CensoredNormal(0., 1., .5, 0.), lo, .8)
        t = TraceSession(digest('fixture grammar'), digest('fixture actor'), anchor=torch.tensor(0.))
        t.decision('split', 'V', make(.2), observed=.4, teacher_forced=True); receipt=t.finish()
        r = TraceSession(digest('fixture grammar'), digest('fixture reference'), anchor=torch.tensor(0.), replay=receipt)
        with self.assertRaises(ValueError): r.decision('split', 'V', make(.3))
