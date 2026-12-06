"""All field sets, native default atoms and literal original restoration."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
import torch
from action_units_v2 import digest
from policy_detail_v4 import operators
from policy_decoder_v1 import SharedDecoder, frozen_reference
from policy_decoder_v1.test_core import memory
from policy_decoder_v1 import test_raster as fixtures
from policy_layout_v1 import SchemaLayout
from policy_replace_v1 import DurableReplacementEpisode, EpisodeClosed
from policy_tools_v4 import ToolsSession, payload
from . import grain_config, run_grain
from .controller import FIELDS, defaults


class GrainProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.RasterTests.setUpClass()
        e = Path('/path/to/pt_renderer/research/jarvisevo_successor/overnight_qualification_v1/evidence/20261029_01a18646')
        cls.schema = json.loads((e/'inputs/v9_tool_contract.json').read_bytes())['model_tool']['input_schema']

    def actor(self):
        torch.set_num_threads(1)
        with torch.random.fork_rng():
            torch.manual_seed(2411)
            return SharedDecoder(grain_config(self.schema, memory_width=12, memory_layers=(0, 2), width=16,
                layers=2, attention_heads=4, feedforward_width=64)).double().eval()

    def run_grain(self, actor, *, reference=False, **kwargs):
        return run_grain(actor, memory(role='reference' if reference else 'editor', source=fixtures.RasterTests.source_sha),
            fixtures.RasterTests.renderer, fixtures.RasterTests.source, self.schema, max_fingerprint_bytes=2**22, **kwargs)

    def test_absence_and_all_fifteen_field_sets_have_total_S_probability_one(self):
        actor = self.actor(); domain = SchemaLayout(self.schema).subsets['grain']; masses = []
        programs = [[]]+[[{'op': 'grain', 'params': {f: defaults()[f] for f in domain.decode(i)}}] for i in range(15)]
        for program in programs:
            result = self.run_grain(actor, teacher_calls=program); scores = result['scores']
            masses.append((-scores['stage_nll']['S']*scores['stage_event_counts']['S']).exp())
            self.assertEqual(digest(result['restored_original_calls']), digest(program))
            self.assertEqual(result['neural_passes'], 2 if program else 1)
        total = float(torch.stack(masses).sum().detach()); self.assertAlmostEqual(total, 1., places=13)
        GrainProfileTests.mass_report = {'complete_presence_fieldset_structures': 16, 'nonempty_field_sets': 15,
            'total_S_mass': total, 'absolute_tolerance': 1e-13,
            'scope': 'S joint law; scalar mixed measures separately qualified',
            'logical_flat_fieldset_head_parameters_at_width1024': 15375}

    def test_original_integral_float_seeds_signed_zero_and_all_values_restore(self):
        actor = self.actor(); reference = frozen_reference(actor)
        for seed in (-.0, 2147483647.):
            original = [{'op': 'grain', 'params': {'GrainSize': 25, 'GrainSeed': seed, 'GrainAmount': -.0, 'GrainFrequency': 50.}}]
            before = digest(original); actual = self.run_grain(actor, teacher_calls=original)
            replay = self.run_grain(reference, reference=True, replay=actual)
            self.assertEqual(actual['trace'], replay['trace']); self.assertEqual(actual['plan_receipt'], replay['plan_receipt'])
            torch.testing.assert_close(actual['scores']['whole_log_prob'], replay['scores']['whole_log_prob'], atol=1e-12, rtol=1e-12)
            self.assertIs(type(actual['program'][0]['params']['GrainSeed']), int)
            restored = actual['restored_original_calls'][0]['params']
            self.assertEqual(restored['GrainSeed'].hex(), seed.hex()); self.assertEqual(restored['GrainAmount'].hex(), (-.0).hex())
            self.assertIs(type(restored['GrainSize']), int); self.assertIs(type(restored['GrainFrequency']), float)
            self.assertEqual(digest(actual['restored_original_calls']), before); self.assertEqual(digest(original), before)
            original_rgb, _ = fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(original)
            modeled_rgb, _ = fixtures.RasterTests.renderer.prepare(fixtures.RasterTests.source).render(actual['program'])
            np.testing.assert_array_equal(original_rgb, modeled_rgb)

    def test_selected_defaults_have_one_atom_and_absent_defaults_remain_omitted(self):
        actor = self.actor(); output = []; hook = actor.register_forward_hook(lambda m, args, out: output.append(out[0]) if args[0] == 'V' else None)
        try: result = self.run_grain(actor, teacher_calls=[{'op': 'grain', 'params': defaults()}])
        finally: hook.remove()
        for field, raw in zip(FIELDS, output[0]):
            head = actor.config.heads[actor._heads[field]]
            if field == 'GrainSeed': self.assertEqual(head.output_width, 0); continue
            d = head.distribution(raw); value = defaults()[field]
            self.assertEqual(d.atoms.count(float(value)), 1)
            if field == 'GrainAmount':
                expected = torch.logsumexp(torch.stack((d.log_weights[0]+torch.special.log_ndtr((0-d.mean)/d.sigma), d.log_weights[1])), 0)
                torch.testing.assert_close(d.atom_log_mass(0), expected, atol=1e-13, rtol=1e-13)
            else: torch.testing.assert_close(d.atom_log_mass(value), d.log_weights[1], atol=1e-13, rtol=1e-13)
        omitted = self.run_grain(actor, teacher_calls=[{'op': 'grain', 'params': {'GrainSize': 25}}])
        self.assertEqual(omitted['program'], [{'op': 'grain', 'params': {'GrainSize': 25}}])
        self.assertEqual(omitted['scores']['stage_event_counts'], {'S': 2, 'V': 1})
        GrainProfileTests.defaults_report = {'native_defaults': defaults(), 'selected_default_atoms_once': True,
            'boundary_atom_merged': True, 'absent_fields_remain_omitted_and_unscored': True,
            'seed_law': 'fixed uniform, no learned default atom', 'optimizer_steps': 0}

    def test_seed_only_never_trains_inactive_continuous_output_heads(self):
        actor = self.actor(); result = self.run_grain(actor, teacher_calls=[{'op': 'grain', 'params': {'GrainSeed': 2147483647}}])
        result['scores']['sft_loss'].backward()
        for field in ('GrainAmount', 'GrainFrequency', 'GrainSize'):
            self.assertIsNone(actor.output_heads[actor._heads[field]].weight.grad)
        self.assertGreater(float(actor.output_heads[actor._heads['fields']].weight.grad.abs().sum()), 0.)
        self.assertEqual(sum(p.numel() for p in actor.output_heads[actor._heads['GrainSeed']].parameters()), 0)
        self.assertEqual(result['scores']['stage_event_counts'], {'S': 2, 'V': 1})

    def test_actual_all_field_draw_and_reference_keep_censored_outputs_without_retry(self):
        actor = self.actor()
        with torch.no_grad():
            actor.output_heads[0].weight.zero_(); actor.output_heads[0].bias.fill_(1000)
            actor.output_heads[1].weight.zero_(); actor.output_heads[1].bias.fill_(-1000); actor.output_heads[1].bias[-1] = 1000
        actual = self.run_grain(actor, generator=torch.Generator().manual_seed(2412))
        replay = self.run_grain(frozen_reference(actor), reference=True, replay=actual)
        self.assertEqual(actual['trace'], replay['trace']); self.assertEqual(actual['plan_receipt'], replay['plan_receipt'])
        self.assertEqual(set(actual['program'][0]['params']), set(FIELDS))
        self.assertIs(type(actual['program'][0]['params']['GrainSeed']), int)
        self.assertTrue(all('latent' not in e and 'component' not in e for e in actual['trace']['steps']))
        fixtures.RasterTests.renderer.normalize(actual['program'])

    def test_unsupported_whole_programs_are_refused_before_neural_forward(self):
        actor = self.actor(); forwards = []; hook = actor.register_forward_hook(lambda *args: forwards.append(1))
        try:
            cases = [[{'op': 'exposure', 'params': {'Exposure2012': .2}}],
                [{'op': 'grain', 'params': {'GrainAmount': 10}}, {'op': 'contrast', 'params': {'Contrast2012': 2}}],
                [{'op': 'grain', 'params': {'GrainAmount': 10, 'target': 'missing'}}],
                [{'op': 'grain', 'params': {'GrainSeed': 7.5}}]]
            for original in cases:
                with self.assertRaises(ValueError): self.run_grain(actor, teacher_calls=original)
        finally: hook.remove()
        self.assertEqual(forwards, [])

    def test_native_default_mutation_cannot_change_an_inflight_measure(self):
        actor = self.actor(); old = operators.DEFAULTS['GrainSize']
        def change(m, args, out):
            if args[0] == 'S': operators.DEFAULTS['GrainSize'] = 24
        hook = actor.register_forward_hook(change)
        try:
            with self.assertRaises(ValueError): self.run_grain(actor, teacher_calls=[{'op': 'grain', 'params': {'GrainSize': 25}}])
        finally: hook.remove(); operators.DEFAULTS['GrainSize'] = old

    def test_reserved_initial_grain_and_empty_replacement_clear_the_program(self):
        actor = self.actor(); callbacks = []; policy = digest('global-grain numeric-memory fixture'); assessor = digest('synthetic assessor')
        with tempfile.TemporaryDirectory(prefix='grain-fieldset-replace-') as temp:
            episode = DurableReplacementEpisode.create(Path(temp)/'episode.sqlite', ToolsSession.diagnostic(fixtures.RasterTests.renderer, fixtures.RasterTests.source),
                policy_identity_sha256=policy, request_sha256=digest('mathematical grain request'), requirement_ids=['mechanical'],
                assessor_identity_sha256=assessor, comparison_identity_sha256=digest('unqualified comparison'))
            try:
                def once(calls):
                    def generate(ticket):
                        callbacks.append(episode.snapshot()['attempts_used']); return payload(self.run_grain(actor, teacher_calls=calls)['program'])
                    return generate
                initial = episode.generate_and_execute(once([{'op': 'grain', 'params': {'GrainAmount': 50, 'GrainSeed': 2147483647}}]), policy_identity_sha256=policy)
                trigger = {'episode_id': episode.snapshot()['episode_id'], 'attempt_id': initial['attempt_id'],
                    'output_sha256': initial['output_sha256'], 'assessor_identity_sha256': assessor,
                    'text': 'Synthetic mechanical trigger only.', 'flags': ['partial']}
                trigger['evidence_sha256'] = digest(trigger)
                repair = episode.generate_and_execute(once([]), policy_identity_sha256=policy, repair_trigger=trigger)
                self.assertEqual(initial['status'], 'valid'); self.assertEqual(repair['status'], 'valid'); self.assertEqual(repair['calls'], [])
                self.assertEqual(callbacks, [1, 2])
                with self.assertRaises(EpisodeClosed): episode.generate_and_execute(once([]), policy_identity_sha256=policy, repair_trigger=trigger)
                episode.retain_incumbent('No qualified independent comparison.')
            finally: episode.close()
        GrainProfileTests.replace_report = {'reserved_callbacks': callbacks, 'initial_valid': True, 'empty_replacement_valid': True,
            'third_attempt_refused': True, 'semantic_assessment_qualified': False, 'optimizer_steps': 0}
