"""Exact enumeration, quadrature and autograd; no campaign model training."""
import itertools
import math
import unittest
import torch
from . import Bernoulli, Categorical, CardinalityBernoulli, UniformInteger, CensoredNormal


def scalar(x): return torch.tensor(x, dtype=torch.float64, requires_grad=True)
def vector(xs): return torch.tensor(xs, dtype=torch.float64, requires_grad=True)
def gen(seed=7): return torch.Generator().manual_seed(seed)


class DiscreteTests(unittest.TestCase):
    def test_categorical_normalizes_and_retains_json_types(self):
        logits = vector([-.4, .2, .7]); d = Categorical([True, 1, '1'], logits)
        mass = torch.stack([d.log_prob(v).exp() for v in (True, 1, '1')]).sum()
        self.assertAlmostEqual(float(mass.detach()), 1., places=14)
        self.assertNotEqual(float(d.log_prob(True).detach()), float(d.log_prob(1).detach()))
        with self.assertRaises(ValueError): Categorical([1, 1], [0., 0.])

    def test_nonempty_subset_categorical_is_general_not_bernoulli_approximation(self):
        states = [tuple(i for i in range(3) if mask & (1 << i)) for mask in range(1, 8)]
        d = Categorical(states, vector([.2, -.1, .8, .4, -.3, .7, .6]))
        self.assertAlmostEqual(sum(float(d.log_prob(s).detach().exp()) for s in states), 1., places=14)
        self.assertEqual(float(d.log_prob(())), -math.inf)

    def test_categorical_sampling_matches_replay_and_empirical_frequencies(self):
        d = Categorical(['a', 'b', 'c'], [0., 1., -1.]); rng = gen()
        count = dict.fromkeys(d.values, 0)
        for _ in range(5000):
            value = d.sample(rng); count[value] += 1
            self.assertTrue(torch.isfinite(d.log_prob(value)))
        for value in d.values:
            self.assertAlmostEqual(count[value]/5000, float(d.log_prob(value).exp()), delta=.025)

    def test_presence_gradients_and_forced_category(self):
        x = scalar(.7); d = Bernoulli(x)
        d.log_prob(True).backward(); self.assertAlmostEqual(float(x.grad), 1-float(x.detach().sigmoid()))
        with self.assertRaises(ValueError): d.log_prob(1)
        forced = Categorical(['only'], vector([4.])); self.assertTrue(forced.forced)
        self.assertEqual(float(forced.log_prob('only').detach()), 0.)

    def test_cardinality_dp_normalizer_and_gradient_match_enumeration(self):
        logits = vector([-.7, .3, 1.2, -.1, .8])
        d = CardinalityBernoulli(logits, 2, 3)
        raw = []
        for bits in itertools.product((False, True), repeat=5):
            if 2 <= sum(bits) <= 3:
                raw.append(sum(torch.nn.functional.logsigmoid(x if b else -x) for x, b in zip(logits, bits)))
        expected = torch.logsumexp(torch.stack(raw), 0)
        torch.testing.assert_close(d.log_normalizer(), expected, rtol=1e-13, atol=1e-13)
        actual_grad = torch.autograd.grad(d.log_normalizer(), logits, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected, logits)[0]
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-12, atol=1e-12)
        mass = sum(d.log_prob(bits).exp() for bits in itertools.product((False, True), repeat=5))
        self.assertAlmostEqual(float(mass.detach()), 1., places=14)

    def test_cardinality_sample_law_matches_scored_law(self):
        d = CardinalityBernoulli([-.5, .9, -.3], 1, 2); rng = gen(14)
        states = [s for s in itertools.product((False, True), repeat=3) if 1 <= sum(s) <= 2]
        counts = dict.fromkeys(states, 0)
        for _ in range(5000): counts[d.sample(rng)] += 1
        for s in states: self.assertAlmostEqual(counts[s]/5000, float(d.log_prob(s).exp()), delta=.025)

    def test_all_256_knots_have_finite_normalizer_and_gradient(self):
        for level in (-100., 0., 100.):
            logits = torch.full((256,), level, dtype=torch.float64, requires_grad=True)
            d = CardinalityBernoulli(logits, 2, 64); value = d.sample(gen())
            self.assertTrue(2 <= sum(value) <= 64)
            lp = d.log_prob(value); self.assertTrue(torch.isfinite(lp))
            grad = torch.autograd.grad(lp, logits)[0]
            self.assertTrue(torch.isfinite(grad).all())

    def test_cardinality_forced_extremes_and_invalid_support(self):
        for k in (0, 4):
            d = CardinalityBernoulli(vector([0.]*4), k, k); value = d.sample(gen())
            self.assertTrue(d.forced); self.assertEqual(sum(value), k)
            self.assertAlmostEqual(float(d.log_prob(value).detach()), 0., places=14)
        with self.assertRaises(ValueError): CardinalityBernoulli([1., 2.], 3, 4)
        with self.assertRaises(ValueError): CardinalityBernoulli([1., 2.], 0, 2).log_prob([1, 0])

    def test_grain_seed_original_integer_support_is_not_categorical_clipped(self):
        d = UniformInteger(0, 2147483647)
        self.assertEqual(float(d.log_prob(2147483647)), -math.log(2147483648))
        self.assertEqual(float(d.log_prob(0)), float(d.log_prob(2147483647)))
        with self.assertRaises(ValueError): d.log_prob(7.)
        self.assertEqual(UniformInteger(9, 9).sample(gen()), 9)
        self.assertTrue(all(0 <= d.sample(gen(i)) <= 2147483647 for i in range(10)))

    def test_sampling_requires_explicit_generator(self):
        for d in (Categorical([1], [0.]), Bernoulli(0.), CardinalityBernoulli([0., 0.], 1, 2),
                  UniformInteger(0, 2147483647), CensoredNormal(0., 1., 0., 0.)):
            with self.assertRaises(ValueError): d.sample(None)

    def test_nonfinite_head_parameters_are_refused_without_resampling(self):
        for cls, args in ((Categorical, (['x'], [math.nan])), (Bernoulli, (math.inf,)),
                          (CardinalityBernoulli, ([0., math.nan], 0, 2))):
            with self.assertRaises(ValueError): cls(*args)


class MixedMeasureTests(unittest.TestCase):
    def test_atoms_plus_interior_integrate_to_one(self):
        for defaults in ((0.,), (-1.,), (1.,), (-1., 0., 1.), ()):
            logits = [0.]*(len(defaults)+1)
            d = CensoredNormal(-1., 1., .2, math.log(.7), defaults=defaults, atom_logits=logits)
            mass = sum(d.atom_log_mass(x).exp() for x in d.atoms)+d.interior_log_mass().exp()
            self.assertAlmostEqual(float(mass), 1., places=14)
            # Midpoint quadrature avoids the discrete default atom at zero.
            x = torch.linspace(-1., 1., 10001, dtype=torch.float64)
            mid = ((x[:-1]+x[1:])/2).tolist()
            integral = sum(float(d.log_prob(v).exp()) for v in mid)*.0002
            self.assertAlmostEqual(integral, float(d.interior_log_mass().exp()), delta=2e-8)

    def test_default_coincident_with_boundary_merges_tail_mass(self):
        d = CensoredNormal(0., 1., 0., 0., defaults=(0.,), atom_logits=[0., 0.])
        self.assertEqual(len(d.atoms), 2)
        self.assertAlmostEqual(float(d.atom_log_mass(0.).exp()), .75, places=14)
        self.assertEqual(float(d.log_prob(0.)), float(d.atom_log_mass(0.)))

    def test_default_values_are_distinct_and_density_is_not_added_to_atom(self):
        d = CensoredNormal(-1., 1., 0., 0., defaults=(0., 0., -0.), atom_logits=[0., 0.])
        self.assertEqual(len(d.defaults), 1)
        self.assertAlmostEqual(float(d.atom_log_mass(0.).exp()), .5)
        self.assertEqual(float(d.log_prob(0., normalized=True)), float(d.log_prob(0.)))

    def test_density_jacobian_only_applies_to_continuous_sft_events(self):
        d = CensoredNormal(-5., 5., 0., 0., defaults=(0.,), atom_logits=[.3, -.2])
        self.assertAlmostEqual(float(d.log_prob(1., normalized=True)-d.log_prob(1.)), math.log(10.))
        for atom in d.atoms:
            self.assertEqual(float(d.log_prob(atom, normalized=True)), float(d.log_prob(atom)))

    def test_collapsed_interval_is_one_point_mass_with_zero_head_gradients(self):
        mean, scale, logits = scalar(4.), scalar(-30.), vector([0., .2])
        d = CensoredNormal(1., 1., mean, scale, defaults=(1.,), atom_logits=logits)
        self.assertTrue(d.forced); self.assertEqual(d.sample(gen()), 1.)
        lp = d.log_prob(1.); self.assertEqual(float(lp.detach()), 0.)
        for g in torch.autograd.grad(lp, (mean, scale, logits)): self.assertTrue(torch.equal(g, torch.zeros_like(g)))
        self.assertEqual(float(d.log_prob(.9).detach()), -math.inf)

    def test_scale_floor_is_relative_to_original_range(self):
        mean, scale = scalar(0.), scalar(-100.)
        d = CensoredNormal(-50., 50., mean, scale)
        self.assertAlmostEqual(float(d.sigma.detach()), .1)
        grad = torch.autograd.grad(d.log_prob(.1), scale)[0]
        self.assertEqual(float(grad), 0.)
        with self.assertRaises(ValueError): CensoredNormal(0., 1., 0., 1000.)

    def test_extreme_tail_boundary_log_mass_and_gradients_are_finite(self):
        for mu, atom in ((1000., 0.), (-1000., 1.)):
            mean, scale = scalar(mu), scalar(math.log(.1))
            d = CensoredNormal(0., 1., mean, scale)
            lp = d.log_prob(atom); self.assertTrue(torch.isfinite(lp))
            gradients = torch.autograd.grad(lp, (mean, scale))
            self.assertTrue(all(torch.isfinite(g) for g in gradients))

    def test_mixed_measure_gradcheck(self):
        for value in (-1., 0., .37, 1.):
            def objective(mean, scale, gates):
                return CensoredNormal(-1., 1., mean, scale, defaults=(0.,), atom_logits=gates).log_prob(value)
            self.assertTrue(torch.autograd.gradcheck(objective, (scalar(.1), scalar(-.3), vector([.2, -.1])),
                eps=1e-6, atol=1e-6, rtol=1e-5))

    def test_total_mixed_mass_has_zero_parameter_gradient(self):
        mean, scale, gates = scalar(.2), scalar(-.4), vector([.2, -.3, .6])
        d = CensoredNormal(-1., 1., mean, scale, defaults=(-1., .3), atom_logits=gates)
        total = sum(d.atom_log_mass(v).exp() for v in d.atoms)+d.interior_log_mass().exp()
        self.assertAlmostEqual(float(total.detach()), 1., places=14)
        for gradient in torch.autograd.grad(total, (mean, scale, gates)):
            torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-13, rtol=0)

    def test_unresolvable_interval_audit_refuses_nan(self):
        d = CensoredNormal(-1., 1., -1e19, 0.)
        with self.assertRaisesRegex(ValueError, 'float64 precision'): d.interior_log_mass()

    def test_sampling_matches_atoms_and_continuous_mass(self):
        d = CensoredNormal(0., 1., .5, math.log(.7), defaults=(.4,), atom_logits=[.5, -.2]); rng = gen(44)
        counts = {x: 0 for x in d.atoms}; interior = 0
        for _ in range(10000):
            value = d.sample(rng)
            self.assertTrue(torch.isfinite(d.log_prob(value)))
            if value in counts: counts[value] += 1
            else: interior += 1
        for atom, count in counts.items(): self.assertAlmostEqual(count/10000, float(d.atom_log_mass(atom).exp()), delta=.02)
        self.assertAlmostEqual(interior/10000, float(d.interior_log_mass().exp()), delta=.02)

    def test_samples_detach_latent_and_preserve_binary64_transport(self):
        import json
        d = CensoredNormal(0., 1., scalar(.12345678901234567), scalar(-3.))
        value = d.sample(gen(21)); self.assertIs(type(value), float)
        self.assertEqual(value.hex(), json.loads(json.dumps(value)).hex())
        with self.assertRaises(ValueError): d.log_prob(torch.tensor(.3, requires_grad=True))
