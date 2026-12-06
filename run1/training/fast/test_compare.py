"""CPU checks for the frozen/LoRA/full comparison driver (tiny random Qwen3.5)."""
from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

from training.fast.compare_adaptation import PassPlan, full_trainable, retention_nll
from training.fast.optim import MasterAdamW
from training.fast.test_backbone import END, IMAGE, START


def tiny_full():
    config = Qwen3_5Config(
        text_config=dict(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
                         linear_num_value_heads=4, linear_conv_kernel_dim=4,
                         layer_types=['linear_attention'] * 3 + ['full_attention']),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=48, num_heads=2, patch_size=4,
                           spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=64,
                           num_position_embeddings=16),
        image_token_id=IMAGE, video_token_id=291, vision_start_token_id=START, vision_end_token_id=END)
    torch.manual_seed(0)
    return Qwen3_5ForConditionalGeneration(config).eval()


class Compare(unittest.TestCase):
    def test_full_mode_trains_only_language_blocks(self):
        model = tiny_full()
        names = full_trainable(model)
        trained = {n for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(set(names), trained)
        self.assertTrue(any('.linear_attn.' in n for n in trained) and any('.self_attn.' in n for n in trained))
        self.assertIn('model.language_model.norm.weight', trained)
        for n, p in model.named_parameters():
            if n.startswith(('model.visual.', 'model.language_model.embed_tokens.', 'lm_head.')):
                self.assertFalse(p.requires_grad, n)

    def test_pass_plan_keeps_real_tails(self):
        plan = PassPlan(130, passes=2, batch=64, microbatch=16)
        self.assertEqual(plan.denominators, [64, 64, 2, 64, 64, 2])
        updates = sorted({u for u, _ in plan.keys})
        self.assertEqual(updates, list(range(6)))
        per_update = [sum(len(m) for u, m in plan.keys if u == k) for k in updates]
        self.assertEqual(per_update, plan.denominators)
        self.assertEqual(len(PassPlan(130, 2, 64, 16, max_updates=4).denominators), 4)

    def test_group_learning_rates(self):
        a, b = torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(3))
        optimizer = MasterAdamW(groups=[([a], 1e-2), ([b], 1e-4)], weight_decay=0.0, fused=False)
        a.grad, b.grad = torch.ones(3), torch.ones(3)
        optimizer.step()
        self.assertAlmostEqual(float(a[0]), -1e-2, places=6)
        self.assertAlmostEqual(float(b[0]), -1e-4, places=8)

    def test_retention_nll_text_only(self):
        model = tiny_full()
        prompt = torch.tensor([[5, 6, 7, 8]])
        item = {'input_ids': prompt, 'attention_mask': torch.ones_like(prompt),
                'mm_token_type_ids': torch.zeros_like(prompt), 'generated': torch.tensor([9, 10, 11])}
        value = retention_nll(model, [item], 'cpu')
        ids = torch.tensor([[5, 6, 7, 8, 9, 10, 11]])
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0]
        expected = torch.nn.functional.cross_entropy(logits[3:6], ids[0, 4:7])
        self.assertAlmostEqual(value, float(expected), places=5)


class FrozenArm(unittest.TestCase):
    """The frozen control: decoder trains, no backbone tensor changes or receives a gradient,
    and it sees the same plan, start point and evaluations as the full arm."""

    def setUp(self):
        from training.fast import test_train
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.records = self.root / 'records'
        self.records.mkdir()
        test_train.write_records(self.records)
        _, decoder = test_train.models()
        self.warm = self.root / 'warm.pt'
        torch.save(decoder.state_dict(), self.warm)

    def tearDown(self):
        self.tmp.cleanup()

    def _arm(self, name, *extra):
        from training.fast import test_train
        from training.fast.compare_adaptation import parser, run_arm
        from training.fast.train import _records
        args = parser().parse_args(['--train-records', str(self.records), '--eval-records', str(self.records),
                                    '--model-dir', '-', '--pin-dir', '-', '--open-items', '-', '--fla-path', '-',
                                    '--out', str(self.root / name), '--device', 'cpu', '--workers', '0',
                                    '--batch', '3', '--microbatch', '2', '--passes', '1', '--eval-every', '1',
                                    '--retention', '0', '--init-decoder', str(self.warm), *extra])
        model, decoder = test_train.models()
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        decoder_before = {n: p.detach().clone() for n, p in decoder.named_parameters()}
        meta = pickle.loads((self.records / 'META.pkl').read_bytes())
        files = _records(self.records)
        report = run_arm(args, model=model, decoder=decoder, qwen=model.model, train_files=files,
                         eval_files=files[:4], meta=meta, device='cpu', log=lambda *_: None)
        return model, decoder, before, decoder_before, report

    def test_frozen_trains_decoder_only(self):
        model, decoder, before, decoder_before, report = self._arm('frozen', '--adaptation', 'frozen')
        self.assertEqual(report['backbone_trainable_parameters'], 0)
        self.assertFalse(report['backbone_gradients'])
        self.assertEqual(report['planned_updates'], 2)
        self.assertEqual([e['update'] for e in report['evals']], [0, 1, 2])
        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(p, before[n]), n)
            self.assertIsNone(p.grad, n)
            self.assertFalse(p.requires_grad, n)
        changed = [n for n, p in decoder.named_parameters() if not torch.equal(p, decoder_before[n])]
        self.assertTrue(changed)
        first, last = report['evals'][0]['heldout'], report['evals'][-1]['heldout']
        self.assertEqual(len(first['per_record_sft']), 4)
        self.assertNotEqual(first['sft_mean'], last['sft_mean'])

    def test_frozen_with_zero_decoder_lr_changes_nothing(self):
        _, decoder, _, decoder_before, report = self._arm('still', '--adaptation', 'frozen', '--decoder-lr', '0')
        for n, p in decoder.named_parameters():
            self.assertTrue(torch.equal(p, decoder_before[n]), n)
        values = {e['heldout']['sft_mean'] for e in report['evals']}
        self.assertEqual(len(values), 1)

    def test_frozen_and_full_share_plan_start_and_evaluation(self):
        _, _, _, _, frozen = self._arm('frozen', '--adaptation', 'frozen')
        model, _, before, _, full = self._arm('full', '--adaptation', 'full', '--backbone-lr', '1e-3')
        self.assertGreater(full['backbone_trainable_parameters'], 0)
        self.assertTrue(any(not torch.equal(p, before[n]) for n, p in model.named_parameters()))
        self.assertEqual(frozen['planned_updates'], full['planned_updates'])
        self.assertEqual(frozen['evals'][0]['heldout']['per_record_sft'], full['evals'][0]['heldout']['per_record_sft'])
        # Same originals in the same order from the same weights: the first update's loss is equal.
        self.assertAlmostEqual(frozen['updates'][0]['train_loss'], full['updates'][0]['train_loss'], places=5)
        self.assertNotAlmostEqual(frozen['updates'][1]['train_loss'], full['updates'][1]['train_loss'], places=7)

    def test_saved_policy_is_what_rl_reads(self):
        from training.fast.compare_adaptation import full_trainable
        policy = self.root / 'policy'
        model, decoder, before, _, report = self._arm('save', '--adaptation', 'full', '--backbone-lr', '1e-3',
                                                      '--save-policy', str(policy), '--save-moments')
        saved = torch.load(policy / 'backbone.pt')
        moments = torch.load(policy / 'moments.pt')
        self.assertEqual(sorted(moments['backbone']), sorted(saved))            # one per trained tensor, by name
        names = {n for n, _ in decoder.named_parameters()}       # decoder tensors that received a gradient
        self.assertTrue(moments['decoder'] and set(moments['decoder']) <= names)
        self.assertEqual(moments['steps'], report['planned_updates'])
        self.assertEqual(report['saved_moments']['backbone_tensors'], len(saved))
        for n, v in moments['backbone'].items():
            self.assertEqual(tuple(v.shape), tuple(saved[n].shape))
            self.assertTrue(bool((v >= 0).all()))
        self.assertGreater(max(float(v.max()) for v in moments['decoder'].values()), 0.)
        fresh, fresh_decoder = __import__('training.fast.test_train', fromlist=['models']).models()
        names = full_trainable(fresh)
        self.assertEqual(sorted(saved), sorted(names))                 # exactly the trained set, by name
        self.assertEqual(report['saved_policy']['backbone_tensors'], len(names))
        trained = dict(model.named_parameters())
        for n in names:
            self.assertTrue(torch.equal(saved[n], trained[n]), n)
        self.assertTrue(any(not torch.equal(saved[n], before[n]) for n in names))
        fresh_decoder.load_state_dict(torch.load(policy / 'decoder.pt'))
        for (n, a), (_, b) in zip(decoder.named_parameters(), fresh_decoder.named_parameters()):
            self.assertTrue(torch.equal(a, b), n)

    def test_census_files_written(self):
        _, _, _, _, report = self._arm('census', '--adaptation', 'frozen', '--census', '--census-start')
        import json
        self.assertEqual([c['update'] for c in report['census']], [0, 2])
        for c in report['census']:
            result = json.loads((self.root / 'census' / c['file']).read_text())
            self.assertLess(result['max_relative_sft_mismatch_vs_stage_nll'], 1e-5)
            self.assertEqual(result['records'], 4)
        end = json.loads((self.root / 'census' / 'CENSUS_2.json').read_text())
        sliders = end['sliders']['all']
        self.assertIn('abs_z_share_over_5', sliders)
        self.assertGreaterEqual(sliders['abs_z_share_over_3'], sliders['abs_z_share_over_5'])
        self.assertGreaterEqual(sliders['abs_z_share_over_5'], sliders['abs_z_share_over_10'])
        self.assertEqual(sorted(sliders['sigma_units_quantiles']), sorted(sliders['sigma_fraction_quantiles']))
        self.assertTrue(0. <= sliders['p_atom_mean'] <= 1. + 1e-9)
        self.assertAlmostEqual(end['sft_mean'], report['evals'][-1]['heldout']['sft_mean'], places=4)
        # evidence for the experimental centre bound: the loss with the bound and the share of
        # slider decisions it moves, per candidate width; wide bounds change nothing
        from training.fast import laws
        from training.fast.census import CENTRE_BOUND_GRID
        self.assertIsNone(laws.CENTRE_BOUND)
        bound = end['centre_bound']
        rows = [bound['by_k']['%g' % k] for k in CENTRE_BOUND_GRID]
        self.assertAlmostEqual(bound['unbounded_sft_mean'], end['sft_mean'], places=12)
        shares = [r['share_of_slider_decisions_affected'] for r in rows]
        self.assertEqual(shares, sorted(shares, reverse=True))
        self.assertEqual(shares[0], sliders['centre_outside_range_share'])
        for r in rows:
            if r['share_of_slider_decisions_affected'] == 0.:
                self.assertLess(abs(r['relative_change']), 1e-9)
        import subprocess, sys
        script = Path(__file__).parent / 'ops' / 'tail' / 'pick_centre_bound.py'
        out = self.root / 'census' / 'CENTRE_BOUND.json'
        done = subprocess.run([sys.executable, str(script), str(self.root / 'census' / 'CENSUS_2.json'), str(out)],
                              capture_output=True, text=True)
        picked = json.loads(out.read_text())
        if done.returncode == 0:
            k = picked['by_k'][done.stdout.strip()]
            self.assertTrue(k['meets_rule'] and k['share_of_slider_decisions_affected'] < 1e-3
                            and abs(k['relative_change']) < 1e-3)
            self.assertFalse(any(picked['by_k']['%g' % j]['meets_rule'] for j in CENTRE_BOUND_GRID if j < picked['k']))
        else:
            self.assertIsNone(picked['k'])


if __name__ == '__main__':
    unittest.main()
