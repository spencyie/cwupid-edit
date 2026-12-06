"""CPU checks for the trainer: full mode trains, resume equals a straight run,
warmup leaves the backbone untouched; gradient clipping, the learning-rate
ramp and cosine decay (plan sft.lr_schedule_clip) are off by default, follow
their stated laws and resume exactly. Tiny random Qwen3.5 + tiny decoder +
synthetic compiled originals; no photos or weights."""
from __future__ import annotations

import math
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.fast import test_fast
from training.fast.optim import MasterAdamW
from training.fast.test_backbone import item
from training.fast.test_compare import tiny_full
from training.fast.train import PassPlan, _records, lr_scale, parser, pass_order, run

from policy_decoder_v1 import SharedDecoder
from policy_decoder_v1.core import DecoderConfig

TAPS = (0, 2, 4)


def decoder_config():
    base = test_fast.config()
    c = base.to_dict()
    return DecoderConfig(**{**{k: v for k, v in c.items() if k not in ('operations', 'heads')},
                            'memory_width': 64, 'memory_layers': TAPS},
                         operations=base.operations, heads=base.heads).checked()


def write_records(folder):
    torch.manual_seed(5)
    generator = SharedDecoder(decoder_config()).float().eval()
    shapes = [([5, 6, 7], 4, 4, [8, 9]), ([5], 4, 8, [8, 9, 10]), ([5, 6], 4, 4, [9]),
              ([5, 6, 7, 8], 4, 4, [9, 10]), ([5], 4, 4, [8]), ([5, 6], 4, 8, [11, 12])]
    test_fast.DTYPE = torch.float32
    try:
        for i, (prefix, h, w, suffix) in enumerate(shapes):
            x = item(prefix, h, w, suffix, 20 + i)
            result, _ = test_fast.build_record(generator, 200 + i, int(x['input_ids'].shape[0]))
            record = test_fast.compile_result(result, generator.config, pair_id=str(i))
            record['input_ids'] = x['input_ids'].numpy().astype(np.int32)
            record['image_grid_thw'] = x['image_grid_thw'].numpy().astype(np.int32)
            record['pixel_values_bf16'] = x['pixel_values'].to(torch.bfloat16).view(torch.uint16).numpy()
            (folder / ('%06d.pkl' % i)).write_bytes(pickle.dumps(record))
    finally:
        test_fast.DTYPE = torch.float64
    meta = {'taps': TAPS, 'min_pixels': 1, 'max_pixels': 1 << 30}
    (folder / 'META.pkl').write_bytes(pickle.dumps(meta))
    return meta


def models():
    model = tiny_full().float()
    torch.manual_seed(11)
    decoder = SharedDecoder(decoder_config()).float().eval()
    return model, decoder


def train(folder, out, *extra):
    args = parser().parse_args(['--records', str(folder), '--model-dir', '-', '--pin-dir', '-',
                                '--open-items', '-', '--out', str(out), '--device', 'cpu', '--workers', '0',
                                '--batch', '3', '--microbatch', '2', '--passes', '2', '--backbone-lr', '1e-3',
                                *extra])
    model, decoder = models()
    meta = pickle.loads((folder / 'META.pkl').read_bytes())
    report = run(args, model=model, decoder=decoder, qwen=model.model, files=_records(folder), meta=meta,
                 device='cpu', eval_files=_records(folder)[:2], log=lambda *_: None)
    return model, decoder, report


class Trainer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.records = self.root / 'records'
        self.records.mkdir()
        write_records(self.records)

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_mode_trains_language_blocks_only(self):
        before, _ = models()
        model, _, report = train(self.records, self.root / 'a', '--eval-every', '2')
        self.assertEqual(report['planned_updates'], 4)
        self.assertEqual(len(report['evals']), 3)
        state = dict(before.named_parameters())
        changed = {n for n, p in model.named_parameters() if not torch.equal(p, state[n])}
        self.assertTrue(changed)
        self.assertTrue(all(n.startswith(('model.language_model.layers.', 'model.language_model.norm.'))
                            for n in changed))

    def test_resume_equals_straight_run(self):
        straight, straight_decoder, _ = train(self.records, self.root / 'straight')
        ck = self.root / 'ck'
        train(self.records, self.root / 'first', '--max-updates', '2', '--checkpoint-dir', str(ck),
              '--checkpoint-every', '2')
        resumed, resumed_decoder, report = train(self.records, self.root / 'second', '--checkpoint-dir', str(ck),
                                                 '--resume')
        self.assertEqual(report['start_update'], 2)
        for (n, a), (_, b) in zip(straight.named_parameters(), resumed.named_parameters()):
            self.assertTrue(torch.equal(a, b), n)
        for (n, a), (_, b) in zip(straight_decoder.named_parameters(), resumed_decoder.named_parameters()):
            self.assertTrue(torch.equal(a, b), n)

    def test_warmup_leaves_backbone_and_saves_decoder(self):
        before, decoder_before = models()
        saved = self.root / 'warm.pt'
        model, decoder, _ = train(self.records, self.root / 'w', '--stage', 'warmup', '--save-decoder', str(saved))
        for (n, a), (_, b) in zip(before.named_parameters(), model.named_parameters()):
            self.assertTrue(torch.equal(a, b), n)
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(decoder_before.parameters(), decoder.parameters())))
        _, fresh = models()
        _, init_decoder, _ = train(self.records, self.root / 'x', '--init-decoder', str(saved), '--max-updates', '1',
                                   '--decoder-lr', '0')
        loaded = torch.load(saved)
        for name, value in init_decoder.state_dict().items():
            self.assertTrue(torch.allclose(value, loaded[name]), name)

    def assert_same_weights(self, a, b, equal=True):
        (model_a, decoder_a), (model_b, decoder_b) = a, b
        pairs = list(zip(model_a.parameters(), model_b.parameters())) + \
            list(zip(decoder_a.parameters(), decoder_b.parameters()))
        same = all(torch.equal(x, y) for x, y in pairs)
        self.assertEqual(same, equal)

    def test_defaults_log_the_gradient_norm_and_keep_the_old_law(self):
        model, decoder, report = train(self.records, self.root / 'plain')
        for entry in report['updates']:
            self.assertTrue(math.isfinite(entry['grad_norm']) and entry['grad_norm'] > 0)
            self.assertNotIn('lr_scale', entry)
        self.assertFalse({'clip', 'ramp_updates', 'decay_to'} & set(report))
        # A limit no update reaches multiplies every gradient by exactly 1.0.
        loose_model, loose_decoder, loose = train(self.records, self.root / 'loose', '--clip', '1e9')
        self.assert_same_weights((model, decoder), (loose_model, loose_decoder))
        self.assertEqual([u['grad_norm'] for u in report['updates']], [u['grad_norm'] for u in loose['updates']])
        self.assertEqual(loose['clip'], 1e9)

    def test_clip_binds_and_reports_the_norm_before_clipping(self):
        model, decoder, report = train(self.records, self.root / 'plain')
        limit = min(u['grad_norm'] for u in report['updates']) / 4
        clipped_model, clipped_decoder, clipped = train(self.records, self.root / 'clipped', '--clip', repr(limit))
        # Update 0 starts from the same weights, so its norm before clipping is the same number.
        self.assertEqual(clipped['updates'][0]['grad_norm'], report['updates'][0]['grad_norm'])
        self.assertTrue(all(u['grad_norm'] > limit for u in clipped['updates']))
        self.assert_same_weights((model, decoder), (clipped_model, clipped_decoder), equal=False)

    def test_schedule_is_reported_and_resume_equals_straight_run(self):
        flags = ('--clip', '0.5', '--ramp-updates', '2', '--decay-to', '0.1')
        straight, straight_decoder, report = train(self.records, self.root / 'straight', *flags)
        self.assertEqual([u['lr_scale'] for u in report['updates']], [lr_scale(u, 4, 2, 0.1) for u in range(4)])
        self.assertEqual(report['updates'][1]['lr_scale'], 1.0)
        self.assertAlmostEqual(report['updates'][3]['lr_scale'], 0.1, places=12)
        self.assertEqual((report['clip'], report['ramp_updates'], report['decay_to']), (0.5, 2, 0.1))
        plain = train(self.records, self.root / 'plain')
        self.assert_same_weights((straight, straight_decoder), plain[:2], equal=False)
        ck = self.root / 'ck'
        train(self.records, self.root / 'first', '--max-updates', '2', '--checkpoint-dir', str(ck),
              '--checkpoint-every', '2', *flags)
        resumed, resumed_decoder, second = train(self.records, self.root / 'second', '--checkpoint-dir', str(ck),
                                                 '--resume', *flags)
        self.assertEqual(second['start_update'], 2)
        self.assertEqual([u['lr_scale'] for u in second['updates']], [lr_scale(u, 4, 2, 0.1) for u in (2, 3)])
        self.assert_same_weights((straight, straight_decoder), (resumed, resumed_decoder))

    def test_resume_refuses_a_changed_schedule_or_clip(self):
        ck = self.root / 'ck'
        flags = ('--clip', '0.5', '--ramp-updates', '2', '--decay-to', '0.1')
        train(self.records, self.root / 'first', '--max-updates', '2', '--checkpoint-dir', str(ck),
              '--checkpoint-every', '2', *flags)
        for changed in ((), ('--clip', '1.0', '--ramp-updates', '2', '--decay-to', '0.1'),
                        ('--clip', '0.5', '--ramp-updates', '3', '--decay-to', '0.1'),
                        ('--clip', '0.5', '--ramp-updates', '2', '--decay-to', '0.2')):
            with self.assertRaisesRegex(ValueError, 'different run'):
                train(self.records, self.root / 'second', '--checkpoint-dir', str(ck), '--resume', *changed)

    def test_schedule_spans_the_pass_plan_when_max_updates_stops_early(self):
        _, _, report = train(self.records, self.root / 'short', '--max-updates', '1', '--decay-to', '0.5')
        self.assertEqual(report['planned_updates'], 1)
        self.assertEqual(report['updates'][0]['lr_scale'], lr_scale(0, 4, 0, 0.5))
        self.assertGreater(report['updates'][0]['lr_scale'], 0.9)

    def test_shuffled_passes_train_and_resume_equals_straight_run(self):
        plain = train(self.records, self.root / 'plain')
        self.assertNotIn('shuffle_seed', plain[2])
        straight, straight_decoder, report = train(self.records, self.root / 'straight', '--shuffle-seed', '7')
        self.assertEqual((report['shuffle_seed'], report['planned_updates']), (7, 4))
        self.assert_same_weights((straight, straight_decoder), plain[:2], equal=False)
        ck = self.root / 'ck'
        train(self.records, self.root / 'first', '--max-updates', '2', '--checkpoint-dir', str(ck),
              '--checkpoint-every', '2', '--shuffle-seed', '7')
        for changed in ((), ('--shuffle-seed', '8')):
            with self.assertRaisesRegex(ValueError, 'different run'):
                train(self.records, self.root / 'other', '--checkpoint-dir', str(ck), '--resume', *changed)
        resumed, resumed_decoder, second = train(self.records, self.root / 'second', '--checkpoint-dir', str(ck),
                                                 '--resume', '--shuffle-seed', '7')
        self.assertEqual(second['start_update'], 2)
        self.assert_same_weights((straight, straight_decoder), (resumed, resumed_decoder))

    def test_a_weights_copy_is_kept_at_the_end_of_each_pass(self):
        ends = self.root / 'ends'
        final, final_decoder, _ = train(self.records, self.root / 'a', '--save-pass-ends', str(ends))
        self.assertEqual(sorted(p.name for p in ends.iterdir()), ['pass_1', 'pass_2'])
        import json
        for number, updates in ((1, 2), (2, 4)):
            state = json.loads((ends / ('pass_%d' % number) / 'STATE.json').read_text())
            self.assertEqual((state['pass'], state['updates']), (number, updates))
            self.assertFalse((ends / ('pass_%d' % number) / 'optimizer.pt').exists())
        # The pass-2 copy is the final model; the pass-1 copy is the model after exactly one pass.
        saved = torch.load(ends / 'pass_2' / 'backbone.pt')
        names = dict(final.named_parameters())
        self.assertTrue(saved and all(torch.equal(v, names[n]) for n, v in saved.items()))
        decoder_saved = torch.load(ends / 'pass_2' / 'decoder.pt')
        self.assertTrue(all(torch.equal(v, final_decoder.state_dict()[n]) for n, v in decoder_saved.items()))
        one, one_decoder, _ = train(self.records, self.root / 'b', '--max-updates', '2')
        first = torch.load(ends / 'pass_1' / 'backbone.pt')
        names = dict(one.named_parameters())
        self.assertTrue(all(torch.equal(v, names[n]) for n, v in first.items()))
        self.assertFalse(all(torch.equal(v, saved[n]) for n, v in first.items()))
        # A resumed run that crosses a pass end again keeps the copy already written.
        ck = self.root / 'ck'
        ends2 = self.root / 'ends2'
        train(self.records, self.root / 'c', '--max-updates', '3', '--checkpoint-dir', str(ck),
              '--checkpoint-every', '1', '--save-pass-ends', str(ends2))
        stamp = (ends2 / 'pass_1' / 'backbone.pt').stat().st_mtime_ns
        import shutil
        shutil.rmtree(ck / 'update_000003')
        shutil.rmtree(ck / 'update_000002', ignore_errors=True)
        _, _, resumed = train(self.records, self.root / 'd', '--checkpoint-dir', str(ck), '--resume',
                              '--save-pass-ends', str(ends2))
        self.assertEqual((ends2 / 'pass_1' / 'backbone.pt').stat().st_mtime_ns, stamp)
        self.assertTrue((ends2 / 'pass_2').is_dir())

    def test_bad_schedule_values_are_refused(self):
        for flags in (('--clip', '-1'), ('--ramp-updates', '-1'), ('--decay-to', '0'), ('--decay-to', '1.5')):
            with self.assertRaises(ValueError):
                train(self.records, self.root / 'bad', *flags)


class PassOrder(unittest.TestCase):
    def test_without_a_seed_every_pass_is_file_order(self):
        self.assertEqual(pass_order(5, 0), [0, 1, 2, 3, 4])
        self.assertEqual(pass_order(5, 3), [0, 1, 2, 3, 4])
        plan = PassPlan(130, passes=2, batch=64, microbatch=16)
        self.assertEqual(plan.denominators, [64, 64, 2, 64, 64, 2])
        self.assertEqual([k for k in plan.keys if k[0] == 2], [(2, [128, 129])])
        self.assertEqual([k for k in plan.keys if k[0] == 3][0], (3, list(range(16))))

    def test_the_definition_is_pinned(self):
        # SHA-256 of "seed|pass|index": the same on every machine and Python version.
        self.assertEqual(pass_order(8, 0, 7), [6, 3, 7, 1, 4, 2, 5, 0])
        self.assertEqual(pass_order(8, 1, 7), [3, 6, 4, 0, 1, 7, 5, 2])
        self.assertEqual(pass_order(8, 0, 8), [5, 0, 3, 4, 6, 7, 1, 2])

    def test_every_pass_shows_every_record_once_in_its_own_order(self):
        n, passes, batch, microbatch = 1000, 6, 64, 8
        plan = PassPlan(n, passes, batch, microbatch, shuffle_seed=20261124)
        per_pass = (n + batch - 1) // batch
        self.assertEqual(len(plan.denominators), passes * per_pass)
        self.assertEqual(plan.denominators[:per_pass], [64] * 15 + [40])
        orders = []
        for p in range(passes):
            shown = [i for update, members in plan.keys if update // per_pass == p for i in members]
            self.assertEqual(sorted(shown), list(range(n)))
            self.assertEqual(shown, pass_order(n, p, 20261124))
            orders.append(shown)
        self.assertEqual(len({tuple(o) for o in orders}), passes)
        self.assertNotIn(list(range(n)), orders)
        self.assertTrue(all(len(members) <= microbatch for _, members in plan.keys))
        self.assertEqual(plan.keys, PassPlan(n, passes, batch, microbatch, shuffle_seed=20261124).keys)
        self.assertNotEqual(plan.keys, PassPlan(n, passes, batch, microbatch, shuffle_seed=20261125).keys)

    def test_max_updates_is_a_prefix_of_the_full_plan(self):
        full = PassPlan(300, 3, 64, 8, shuffle_seed=3)
        short = PassPlan(300, 3, 64, 8, max_updates=7, shuffle_seed=3)
        self.assertEqual(short.denominators, full.denominators[:7])
        self.assertEqual(short.keys, [k for k in full.keys if k[0] < 7])


class LrScale(unittest.TestCase):
    def test_off_is_constant(self):
        self.assertTrue(all(lr_scale(u, 9324) == 1.0 for u in (0, 1, 199, 200, 5000, 9323)))

    def test_planned_run_shape(self):
        # sft.lr_schedule_clip: 200 ramp updates, cosine to 10% at the last of ~9,324 updates.
        total, ramp, floor = 9324, 200, 0.1
        scales = [lr_scale(u, total, ramp, floor) for u in range(total)]
        self.assertEqual(scales[0], 1 / 200)
        self.assertEqual(scales[99], 0.5)
        self.assertEqual(scales[199], 1.0)
        self.assertTrue(all(b > a for a, b in zip(scales[:199], scales[1:200])))
        self.assertTrue(all(b < a for a, b in zip(scales[199:-1], scales[200:])))
        self.assertGreater(scales[200], 0.9999)
        self.assertAlmostEqual(scales[-1], floor, places=12)
        middle = ramp + (total - ramp) // 2 - 1
        self.assertAlmostEqual(scales[middle], (1 + floor) / 2, places=9)
        self.assertTrue(all(0 < s <= 1.0 for s in scales[:ramp]))
        self.assertTrue(all(floor - 1e-12 <= s <= 1.0 for s in scales[ramp:]))

    def test_ramp_only_and_decay_only(self):
        self.assertEqual([lr_scale(u, 10, 4) for u in range(6)], [0.25, 0.5, 0.75, 1.0, 1.0, 1.0])
        self.assertEqual(lr_scale(0, 10, 0, 0.1), lr_scale(1, 11, 1, 0.1))
        self.assertAlmostEqual(lr_scale(9, 10, 0, 0.1), 0.1, places=12)
        # A ramp as long as the plan never decays; updates past the plan stay at the floor.
        self.assertEqual(lr_scale(9, 10, 10, 0.1), 1.0)
        self.assertAlmostEqual(lr_scale(50, 10, 0, 0.1), 0.1, places=12)


class Optimizer(unittest.TestCase):
    def pair(self, seed=3):
        torch.manual_seed(seed)
        a = torch.nn.Parameter(torch.randn(7, 5))
        b = torch.nn.Parameter(torch.randn(11))
        return a, b

    def grads(self, a, b, scale=1.0):
        torch.manual_seed(17)
        a.grad = torch.randn_like(a) * scale
        b.grad = torch.randn_like(b) * scale

    def test_clip_equals_torch_clip_grad_norm(self):
        for limit in (0.25, 3.0, 1e6):
            a, b = self.pair()
            ours = MasterAdamW(groups=[([a], 1e-2), ([b], 1e-3)], fused=False)
            c, d = self.pair()
            reference = MasterAdamW(groups=[([c], 1e-2), ([d], 1e-3)], fused=False)
            for step in range(3):
                self.grads(a, b, 1 + step)
                self.grads(c, d, 1 + step)
                expected = torch.nn.utils.clip_grad_norm_([c, d], limit)
                ours.step(max_norm=limit)
                reference.step()
                self.assertTrue(torch.equal(ours.last_grad_norm, expected), (limit, step))
                self.assertTrue(torch.equal(a, c) and torch.equal(b, d), (limit, step))
            self.assertIsNone(reference.last_grad_norm)

    def test_measuring_changes_nothing(self):
        a, b = self.pair()
        c, d = self.pair()
        measured = MasterAdamW(groups=[([a], 1e-2), ([b], 1e-3)], fused=False)
        plain = MasterAdamW(groups=[([c], 1e-2), ([d], 1e-3)], fused=False)
        self.grads(a, b)
        self.grads(c, d)
        norm = torch.sqrt(a.grad.pow(2).sum() + b.grad.pow(2).sum())
        measured.step(measure_norm=True)
        plain.step()
        self.assertTrue(torch.allclose(measured.last_grad_norm, norm, rtol=1e-6))
        self.assertTrue(torch.equal(a, c) and torch.equal(b, d))

    def test_lr_scale_multiplies_every_group(self):
        a, b = self.pair()
        optimizer = MasterAdamW(groups=[([a], 1e-2), ([b], 1e-3)], weight_decay=0.0, fused=False)
        optimizer.set_lr_scale(0.25)
        self.assertEqual([g['lr'] for g in optimizer.optimizer.param_groups], [1e-2 * 0.25, 1e-3 * 0.25])
        before_a, before_b = a.detach().clone(), b.detach().clone()
        self.grads(a, b)
        optimizer.step()
        # The first Adam step moves every element by its group's rate.
        self.assertTrue(torch.allclose((a - before_a).abs(), torch.full_like(a, 2.5e-3), rtol=1e-3))
        self.assertTrue(torch.allclose((b - before_b).abs(), torch.full_like(b, 2.5e-4), rtol=1e-3))
        optimizer.set_lr_scale(1.0)
        self.assertEqual([g['lr'] for g in optimizer.optimizer.param_groups], [1e-2, 1e-3])


class CarriedMoments(unittest.TestCase):
    def test_second_moments_carry_over(self):
        """MasterAdamW.load_second_moments: second moments and step count of another run, first
        moments zero; the next step is AdamW's from that state."""
        import torch
        from training.fast.optim import MasterAdamW
        torch.manual_seed(0)
        make = lambda: [torch.nn.Parameter(torch.full((3,), .5)), torch.nn.Parameter(torch.full((2, 2), -1.))]
        first = make()
        a = MasterAdamW(groups=[(first[:1], 1e-2), (first[1:], 1e-3)], fused=False)
        self.assertEqual(a.second_moments(), [None, None])
        for k in range(3):
            for p in first:
                p.grad = torch.randn_like(p)
            a.step()
        moments = a.second_moments()
        second = make()
        b = MasterAdamW(groups=[(second[:1], 1e-2), (second[1:], 1e-3)], fused=False)
        b.load_second_moments([moments[0], None], 3)
        state = b.optimizer.state
        self.assertEqual(float(state[b.masters[0]]['step']), 3.)
        self.assertTrue(torch.equal(state[b.masters[0]]['exp_avg_sq'], moments[0]))
        self.assertEqual(float(state[b.masters[0]]['exp_avg'].abs().max()), 0.)
        self.assertEqual(float(state[b.masters[1]]['exp_avg_sq'].abs().max()), 0.)
        g = torch.tensor([1., -2., .5])
        before = second[0].detach().clone()
        second[0].grad = g.clone()
        second[1].grad = torch.zeros(2, 2)
        b.step()
        m_hat = .1 * g / (1 - .9 ** 4)
        v_hat = (.999 * moments[0] + .001 * g * g) / (1 - .999 ** 4)
        want = before * (1 - 1e-2 * .01) - 1e-2 * m_hat / (v_hat.sqrt() + 1e-8)
        self.assertLess(float((second[0].detach() - want).abs().max()), 1e-6)
        with self.assertRaises(ValueError):
            b.load_second_moments([moments[0]], 3)


if __name__ == '__main__':
    unittest.main()
