"""CPU smoke run of the complete RL update loop (rl_train.run).

Tiny random Qwen3.5 backbone with a fake LoRA parameter, the local frame's
tiny decoder (biased toward realistic programs), synthetic photos and a real
two-worker RenderPool. Checks that updates run end to end (rollouts, rasters,
finals, repairs, learning pass, optimizer step) and that the parity replays
through the original engine agree with the fast scorer.

Run: python -m unittest training.fast.test_rl_train
"""
from __future__ import annotations

from argparse import Namespace
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.fast import test_support as ts

AVAILABLE = ts.available()


class FakeActor(torch.nn.Module):
    def __init__(self, qwen):
        super().__init__()
        self.model = qwen
        self.adapter = torch.nn.Module()
        self.adapter.lora_A = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))

    def get_base_model(self):
        return self

    @property
    def config(self):
        return self.model.config


class FullActor(torch.nn.Module):
    """Plain model as full mode uses it: .model backbone, no adapter."""

    def __init__(self, qwen):
        super().__init__()
        self.model = qwen

    @property
    def config(self):
        return self.model.config


class Photos:
    SUFFIX = {'root': [8, 9], 'stopped': [8, 9, 30, 31], 'invalid': [8, 9, 40]}

    def __init__(self, n):
        from training.fast.test_backbone import item
        self.items = {}
        self.make = item
        self.n = n
        self.built = 0                   # items built (a rebuilt item is counted again)
        self.most_photos = 0             # most photos held at once

    def item(self, index, kind='root'):
        key = (index, kind)
        if key not in self.items:
            self.items[key] = self.make([5, 6 + index % 3], 4, 4, self.SUFFIX[kind], 100 + index)
            self.built += 1
            self.most_photos = max(self.most_photos, len({k[0] for k in list(self.items)}))
        return self.items[key]

    def tokens(self, index, kind='root'):
        return int(self.item(index, kind)['input_ids'].shape[0])

    def forget(self, keep=()):
        keep = set(keep)
        for key in list(self.items):
            if key[0] not in keep:
                self.items.pop(key, None)

    def check_root_context(self, index):
        return True


class Hooks:
    device = 'cpu'

    def __init__(self, work, n, *, full=False, inline=False):
        self.work, self.n, self.full, self.inline = work, n, full, inline
        self.sources = [ts.source_image(48, 64, seed=i) for i in range(n)]
        self.blocks = []

    def block_end(self, block):
        self.blocks.append({k: block[k] for k in ('block', 'first_update', 'last_update', 'final')})
        return {'seen': len(self.blocks)}

    def load(self):
        rows = [{'before_sha256': 'src%d' % i, 'pair_id': str(i)} for i in range(self.n)]
        return {'taps': (0, 2, 4)}, [], [{'pair_id': str(i)} for i in range(self.n)], rows

    def frame(self):
        return ts.frame()

    def model(self, meta):
        from training.fast.test_backbone import tiny_model
        decoder = ts.bias_decoder(ts.tiny_decoder(3, memory_width=64, memory_layers=(0, 2, 4)), 3)
        return (FullActor if self.full else FakeActor)(tiny_model()), decoder

    def photos(self, records, meta, image_token):
        self.photo_inputs = Photos(self.n)
        return self.photo_inputs

    def pool(self, rows, n_records):
        from training.fast.pool import InlinePool, RenderPool
        if self.inline:
            f = ts.frame()
            pool = InlinePool(ts.pool_spec(), renderer=f['renderer'], schema=f['schema'])
        else:
            pool = RenderPool(2, ts.pool_spec())
        for i in range(n_records):
            path = self.work / ('src%d.npy' % i)
            np.save(path, self.sources[i])
            pool.register('p%d' % i, path, replicas=1 if self.inline else 2)
        return pool

    def decode(self, row):
        return self.sources[int(row['before_sha256'][3:])]

    anchor_records = ()

    def anchor(self, meta):
        """SFT anchor microbatches from compiled records over the tiny photo items."""
        records = list(self.anchor_records)

        def items(plan, schema, image_token):
            from training.fast.backbone import pad_inputs
            from training.fast.batch import collate
            from training.fast.decoder import to_torch
            for update, indices in plan.keys:
                photos = [self.photo_inputs.item(i % self.n) for i in indices]
                backbone, _ = pad_inputs(photos, image_token_id=image_token)
                decoder = to_torch(collate([records[i] for i in indices], schema,
                                           loss_denominator=plan.denominators[update],
                                           blocks=list(range(len(indices))),
                                           block_tokens=[int(p['input_ids'].shape[0]) for p in photos]))
                yield {'update': update, 'backbone': backbone, 'decoder': decoder, 'records': len(indices)}
        return len(records), items


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class Smoke(unittest.TestCase):
    def test_updates_run_and_parity_holds(self):
        from training.fast import rl_train
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            args = Namespace(out=work / 'run', fla_path=None, updates=2, groups=3, microbatch_groups=2,
                             backbone_chunk=2, pool_workers=2, warmup_updates=0, warmup_microbatch=16,
                             profile_updates=0, parity=2, repairs=True, beta=.01, rank=4, decoder_max_rows=8,
                             seed=5, waves=2, adaptation='lora', reference='live')
            report = rl_train.run(args, Hooks(work, 4))
        self.assertEqual(len(report['updates']), 2)
        self.assertGreater(sum(u['repairs'] for u in report['updates']), 0)
        for update in report['updates']:
            self.assertEqual(sum(update['terminals'].values()), 12)
            self.assertEqual(update['denominator'], 4 * update['groups_in_loss'] + update['repairs'])
            self.assertIn('overlapped_rollout_and_learning', update['phases'])
            self.assertTrue(np.isfinite(update['loss']))
            self.assertEqual(update['groups_in_loss'], 3)
        summary = report['parity']['summary']
        self.assertEqual(set(summary), {'float64'})
        self.assertLess(summary['float64']['max_rel_diff'], 1e-12)
        self.assertLess(summary['float64']['learning_pass_max_rel_diff'], 1e-12)
        self.assertTrue(summary['float64']['terminals_equal'])


def _full_args(work, **over):
    base = dict(out=work / 'run', fla_path=None, updates=3, groups=3, microbatch_groups=2, backbone_chunk=2,
                pool_workers=2, warmup_updates=0, profile_updates=0, parity=0, repairs=True, beta=.01, rank=None,
                decoder_max_rows=8, seed=5, waves=2, adaptation='full', reference='cached', backbone_lr=1e-3,
                decoder_lr=1e-3, hold_policy='drop_group', return_state=True)
    base.update(over)
    return Namespace(**base)


def rl_train_labels(sharing):
    """Host labels (head, kind per decision) of the shared test records."""
    from training.fast import rl
    prepared = rl.prepare(sharing.records, [i // 4 for i in range(8)], sharing.block_tokens, sharing.schema, 'cpu',
                          labels=True)
    return prepared['census_host']


def _flat(state):
    return torch.cat([p.detach().reshape(-1).double() for _, p in state['backbone']]
                     + [p.detach().reshape(-1).double() for p in state['decoder'].parameters()]
                     + [m.detach().reshape(-1).double() for m in state['optimizer'].masters])


@unittest.skipUnless(AVAILABLE, 'local schema/look/renderer resources unavailable')
class Full(unittest.TestCase):
    def test_full_mode_trains_language_decoder_only(self):
        """Full mode: language blocks + final norm trainable, everything else
        frozen; cached and live reference give the same update."""
        from training.fast import rl_train
        finals = {}
        for mode in ('cached', 'live'):
            with tempfile.TemporaryDirectory() as folder:
                work = Path(folder)
                report = rl_train.run(_full_args(work, updates=2, reference=mode, parity=2 if mode == 'cached' else 0),
                                      Hooks(work, 4, full=True, inline=True))
            state = report['final_state']
            names = [n for n, _ in state['backbone']]
            self.assertTrue(names and all(n.startswith(('model.language_model.layers.', 'model.language_model.norm.'))
                                          for n in names))
            self.assertEqual(report['adaptation'], 'full')
            self.assertEqual(len(report['updates']), 2)
            self.assertGreater(sum(u['repairs'] for u in report['updates']), 0)
            finals[mode] = (_flat(state), [u['loss'] for u in report['updates']])
            if mode == 'cached':
                self.assertEqual(report['reference_memory']['contexts'], 12)
                self.assertLess(report['parity']['summary']['float64']['max_rel_diff'], 1e-12)
            else:
                self.assertGreater(report['reference_live']['copied_parameters'], 0)
        self.assertLess(float((finals['cached'][0] - finals['live'][0]).abs().max()), 1e-9)
        for a, b in zip(finals['cached'][1], finals['live'][1]):
            self.assertAlmostEqual(a, b, places=9)

    def test_kl_diagnostics_and_warmup(self):
        """d = log pi - log pi_ref is ~0 before the first step (actor == reference),
        law-kind sums add up to the trace d, and warmup scales the learning rates."""
        from training.fast import rl_train
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            report = rl_train.run(_full_args(work, updates=3, kl_diagnostics=1, lr_warmup_updates=2),
                                  Hooks(work, 4, full=True, inline=True))
        ups = [u for u in report['updates'] if u.get('kl')]
        self.assertEqual([u['lr_factor'] for u in report['updates']], [0.5, 1.0, 1.0])
        first = ups[0]['kl']
        self.assertEqual(ups[0]['update'], 0)
        self.assertLess(max(abs(first['per_trace']['max']), abs(first['per_trace']['min'])), 1e-8)
        for u in ups:
            kl = u['kl']
            self.assertEqual(kl['traces'], 12)
            total = kl['continuous']['per_trace']['mean'] + kl['discrete']['per_trace']['mean']
            self.assertAlmostEqual(total, kl['per_trace']['mean'], places=8)
            self.assertGreater(kl['decisions_per_trace'], 0)
        self.assertGreater(max(abs(u['kl']['per_trace']['mean']) for u in ups[1:]), 0)

    def test_tail_diagnostics_do_not_change_the_step_and_arms_run(self):
        """Tail diagnostics on the adopted estimator leave the update unchanged (same weights and
        losses); every experimental arm runs end to end, is labelled as an arm and reports the
        per-update tail numbers. Before the first step the actor is the reference: d = 0, KL = 0."""
        from training.fast import rl_train
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            run = lambda name, **over: rl_train.run(_full_args(work, out=work / name, updates=2, **over),
                                                    Hooks(work, 4, full=True, inline=True))
            plain = run('plain')
            self.assertEqual(plain['estimator'], 'adopted')
            self.assertIsNone(plain['updates'][0]['tail'])
            diag = run('diag', tail_diagnostics=1)
            self.assertEqual(diag['estimator'], 'adopted')
            self.assertLess(float((_flat(plain['final_state']) - _flat(diag['final_state'])).abs().max()), 1e-9)
            for a, b in zip(plain['updates'], diag['updates']):
                self.assertAlmostEqual(a['loss'], b['loss'], places=9)
            first, second = (u['tail'] for u in diag['updates'])
            self.assertLess(first['d']['abs_max'], 1e-8)
            self.assertLess(first['exact_kl']['abs_max'], 1e-8)
            self.assertGreater(second['d']['abs_max'], 0.)
            self.assertGreater(second['exact_kl']['mean'], 0.)
            self.assertEqual(first['traces'], 12)
            for tail in (first, second):
                g = tail['gradient']
                self.assertAlmostEqual(g['decoder_parts_sum_norm'], g['decoder_norm'],
                                       delta=1e-6 * max(1., g['decoder_norm']))
                self.assertAlmostEqual(g['total_norm'] ** 2, g['decoder_norm'] ** 2 + g['backbone_norm'] ** 2,
                                       delta=1e-6 * max(1., g['total_norm'] ** 2))
                self.assertTrue(0. <= tail['coefficient']['penalty_share'] <= 1.)
            self.assertLess(first['gradient']['decoder_penalty_part_norm'], 1e-8)       # no penalty before a step
            self.assertTrue(second['by_head'] and second['top_decisions'])
            self.assertAlmostEqual(abs(second['top_decisions'][0]['d']),
                                   max(second['decision_abs_max_by_kind'].values()), places=9)
            self.assertIsNotNone(diag['updates'][1]['kl'])
            for name, over in (('exact', dict(penalty='exact')), ('cross', dict(penalty='exact_cross')),
                               ('latent', dict(penalty='latent')),
                               ('clip', dict(penalty='clip', d_clip=.5)), ('floor', dict(reference_sigma_floor=.2))):
                report = run(name, tail_diagnostics=1, **over)
                self.assertEqual(report['estimator'], 'experimental arm')
                self.assertEqual(len(report['updates']), 2)
                for u in report['updates']:
                    self.assertTrue(np.isfinite(u['loss']))
                    self.assertIsNotNone(u['tail']['gradient'].get('decoder_penalty_share'))
                tail = report['updates'][0]['tail']
                self.assertLess(tail['d']['abs_max'], 1e-8)                 # the true drift measure is shared
                if name == 'floor':
                    self.assertGreater(tail['penalty']['abs_max'], 1e-6)     # the floored reference is not the actor
                    self.assertGreater(tail['exact_kl_against_penalty_reference']['mean'], 0.)
                else:
                    self.assertLess(tail['penalty']['abs_max'], 1e-8)
                if name == 'clip':
                    decisions = report['updates'][1]['decisions_per_rollout']
                    self.assertLessEqual(report['updates'][1]['tail']['penalty']['abs_max'], .5 * 400)
                self.assertGreater(sum(u['repairs'] for u in report['updates']), 0)
                self.assertFalse(torch.equal(_flat(report['final_state']), _flat(plain['final_state']))
                                 if name != 'clip' else False)

    def test_brush_arms_probe_and_anchor_run(self):
        """Brush-mask test paths: centre bound, grouped penalty, the teacher-forced probe and the
        SFT anchor updates run end to end, are labelled experimental and off by default; the probe
        reads zero movement before the first step and the bound never outlives its run."""
        import pickle
        from training.fast import laws, rl_train
        from training.fast.batch import K_CNORM
        from training.fast.test_rl import Sharing
        Sharing.setUpClass()
        labels = rl_train_labels(Sharing)
        head = Sharing.schema.heads[int(np.bincount(np.asarray(labels['head'])[np.asarray(labels['kind']) == K_CNORM]).argmax())].name
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            probe = work / 'probe'
            probe.mkdir()
            for i, record in enumerate(Sharing.records[:5]):
                (probe / ('%06d.pkl' % i)).write_bytes(pickle.dumps(record))

            def run(name, **over):
                hooks = Hooks(work, 4, full=True, inline=True)
                hooks.anchor_records = Sharing.records
                return rl_train.run(_full_args(work, out=work / name, updates=2, tail_diagnostics=1, **over), hooks)
            plain = run('plain', penalty='latent')
            self.assertIsNone(plain['centre_bound'])
            self.assertNotIn('probe', plain)
            self.assertNotIn('sft_anchor', plain['updates'][0])
            report = run('brush', penalty='latent', centre_bound=1.5, penalty_grouping='dab', group_heads=head,
                         probe_records=probe, probe_heads=head, probe_microbatch=2, sft_anchor_records=work,
                         sft_anchor_every=1, sft_anchor_updates=1, sft_anchor_batch=4, sft_anchor_microbatch=2)
            self.assertIsNone(laws.CENTRE_BOUND)
            self.assertEqual(report['estimator'], 'experimental arm')
            self.assertEqual(report['centre_bound'], 1.5)
            self.assertIn(head, report['grouped_heads'])
            self.assertEqual(report['probe']['records'], 5)
            start = report['probe']['start']
            self.assertEqual(start['traces'], 5)
            self.assertGreater(start[head]['decisions'], 0)
            self.assertLess(start[head]['distance_sigma_max'], 1e-9)          # actor == reference before a step
            self.assertLess(abs(start['exact_kl_per_trace']['max']), 1e-9)
            for u in report['updates']:
                self.assertTrue(np.isfinite(u['loss']))
                self.assertGreater(u['probe']['exact_kl_per_trace']['mean'], 0.)
                self.assertGreater(u['probe'][head]['distance_sigma_mean'], 0.)
                self.assertEqual(u['sft_anchor']['sft_updates'], 1)
                self.assertTrue(all(np.isfinite(v) for v in u['sft_anchor']['losses']))
                self.assertGreaterEqual(u['sampled_brush']['root_decisions'], u['sampled_brush']['root_traces'])
            self.assertEqual(report['sft_anchor']['planned_sft_updates'], 2)
            self.assertFalse(torch.equal(_flat(report['final_state']), _flat(plain['final_state'])))
            # each piece alone also runs; the anchor alone changes the weights of the adopted estimator
            for name, over in (('bound', dict(penalty='latent', centre_bound=0.5)),
                               ('grouped', dict(penalty='latent', penalty_grouping='dab', group_heads=head)),
                               ('anchor', dict(penalty='latent', sft_anchor_records=work, sft_anchor_every=2))):
                other = run(name, **over)
                self.assertEqual(other['estimator'], 'experimental arm')
                self.assertTrue(all(np.isfinite(u['loss']) for u in other['updates']))
                self.assertFalse(torch.equal(_flat(other['final_state']), _flat(plain['final_state'])), name)
            with self.assertRaises(ValueError):
                run('bad', penalty_grouping='dab')                             # grouping needs a per-decision penalty

    def test_second_batch_arms_run(self):
        """Second batch of the brush-mask test: carried second moments, the replay penalty, the
        stratified anchor and the first-batch seed scan run end to end and are off by default."""
        import json
        import pickle
        from training.fast import rl_train
        from training.fast.test_rl import Sharing
        Sharing.setUpClass()
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            replay = work / 'replay'
            replay.mkdir()
            for i, record in enumerate(Sharing.records[:3]):
                (replay / ('%06d.pkl' % i)).write_bytes(pickle.dumps(record))

            def run(name, **over):
                hooks = Hooks(work, 4, full=True, inline=True)
                hooks.anchor_records = Sharing.records
                options = dict(out=work / name, updates=2, tail_diagnostics=1, penalty='latent') | over
                return rl_train.run(_full_args(work, **options), hooks)
            plain = run('plain')
            self.assertNotIn('replay', plain)
            self.assertIsNone(plain['updates'][0]['replay'])
            # a policy with moments, as compare_adaptation --save-policy --save-moments writes it
            policy = work / 'policy'
            policy.mkdir()
            start = run('start', updates=0)['final_state']
            torch.save({n: p.detach().clone() for n, p in start['backbone']}, policy / 'backbone.pt')
            torch.save(start['decoder'].state_dict(), policy / 'decoder.pt')
            torch.save({'steps': 7, 'decoder': {n: torch.full_like(p, 1e-2).float()
                                                for n, p in start['decoder'].named_parameters()},
                        'backbone': {n: torch.full_like(p, 1e-2).float() for n, p in start['backbone']}},
                       policy / 'moments.pt')
            base = run('from_policy', init_policy=policy)
            carried = run('moments', init_policy=policy, init_moments=1, lr_warmup_updates=2)
            self.assertEqual(carried['estimator'], 'experimental arm')
            self.assertEqual(carried['init_moments']['steps'], 7)
            self.assertEqual(carried['init_moments']['tensors_with_moments'], carried['init_moments']['tensors'])
            self.assertTrue(all(np.isfinite(u['loss']) for u in carried['updates']))
            # second moments of 1e-2 (root 0.1) against sign-sized fresh steps: the policy moves less
            moved = lambda r: float((_flat(r['final_state']) - _flat(start)).abs().sum())
            self.assertFalse(torch.equal(_flat(carried['final_state']), _flat(base['final_state'])))
            self.assertEqual(carried['updates'][0]['lr_factor'], .5)
            replayed = run('replay', replay_records=replay, replay_microbatch=2)
            self.assertEqual(replayed['replay']['records'], 3)
            first, second = (u['replay'] for u in replayed['updates'])
            self.assertEqual(first['traces'], 3)
            self.assertLess(abs(first['kl_max']), 1e-9)                    # actor == reference before a step
            self.assertGreater(second['kl_mean'], 0.)
            self.assertFalse(torch.equal(_flat(replayed['final_state']), _flat(plain['final_state'])))
            strata = work / 'STRATA.json'
            strata.write_text(json.dumps({'rare_cycle': [5, 6, 7], 'rare_heads': ['x']}))
            anchored = run('strata', sft_anchor_records=work, sft_anchor_every=1, sft_anchor_updates=1,
                           sft_anchor_batch=4, sft_anchor_microbatch=2, sft_anchor_strata=strata, sft_anchor_rare=2)
            self.assertEqual(anchored['sft_anchor']['stratified']['rare_per_batch'], 2)
            self.assertTrue(all(np.isfinite(v) for u in anchored['updates'] for v in u['sft_anchor']['losses']))
            # the seed scan samples first batches and never steps
            scan = run('scan', scan_seeds='5,6,7', updates=9)
            self.assertEqual([u['scan_seed'] for u in scan['updates']], [5, 6, 7])
            self.assertTrue(torch.equal(_flat(scan['final_state']), _flat(start)))
            self.assertTrue(all(u['sampled_brush'] is not None for u in scan['updates']))
            real = run('seed6', seed=6, updates=1)
            self.assertEqual(scan['updates'][1]['terminals'], real['updates'][0]['terminals'])
            self.assertEqual(scan['updates'][1]['sampled_brush'], real['updates'][0]['sampled_brush'])

    def test_stress_test_injection_and_variants_run(self):
        """Stress test of the brush excursion: the injected reward term, gradient-norm clipping, the
        reward cap, the second-moment floor and the slow learning rate on the capped heads' own layers
        run end to end, are labelled experimental and change nothing when off."""
        import pickle
        from training.fast import rl_train
        from training.fast.batch import K_CNORM
        from training.fast.optim import MasterAdamW
        from training.fast.test_rl import Sharing
        Sharing.setUpClass()
        labels = rl_train_labels(Sharing)
        index = int(np.bincount(np.asarray(labels['head'])[np.asarray(labels['kind']) == K_CNORM]).argmax())
        head = Sharing.schema.heads[index].name
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            inject = work / 'inject'
            inject.mkdir()
            with_head = np.bincount(np.asarray(labels['record'])[np.asarray(labels['head']) == index])
            for i, k in enumerate(np.argsort(-with_head)[:2].tolist()):      # the two records using the head most
                (inject / ('%06d.pkl' % i)).write_bytes(pickle.dumps(Sharing.records[k]))

            def run(name, **over):
                hooks = Hooks(work, 4, full=True, inline=True)
                options = dict(out=work / name, updates=3, tail_diagnostics=1, penalty='latent', group_heads=head) | over
                return rl_train.run(_full_args(work, **options), hooks)
            plain = run('plain')
            self.assertTrue(all(u['inject'] is None and u['grad_clip'] is None for u in plain['updates']))
            self.assertNotIn('inject', plain)
            # injection at the second update only; the first update is the plain run's
            injected = run('inject', inject_records=inject, inject_update=2, inject_coefficient=-1.)
            self.assertEqual(injected['estimator'], 'experimental arm')
            self.assertEqual((injected['inject']['records'], injected['inject']['update']), (2, 2))
            self.assertGreater(injected['inject']['dab_decisions'], 0)
            first, second, third = (u['inject'] for u in injected['updates'])
            self.assertIsNone(first)
            self.assertIsNone(third)
            self.assertEqual(second['edits'], 2)
            self.assertEqual(second['reward_weighted_log_prob'], second['log_prob'])      # no cap: the plain sum
            self.assertEqual(injected['updates'][0]['terminals'], plain['updates'][0]['terminals'])
            self.assertFalse(torch.equal(_flat(injected['final_state']), _flat(plain['final_state'])))
            # the opposite coefficient pushes the other way
            opposite = run('opposite', inject_records=inject, inject_update=2, inject_coefficient=1.)
            self.assertFalse(torch.equal(_flat(opposite['final_state']), _flat(injected['final_state'])))
            with self.assertRaises(ValueError):
                run('never', inject_records=inject)                                       # an update is required
            # gradient-norm clipping: a loose limit leaves the run alone, a tight one scales every update
            loose = run('loose', grad_clip_norm=1e9)
            self.assertTrue(all(u['grad_clip']['scale'] == 1. for u in loose['updates']))
            self.assertTrue(torch.equal(_flat(loose['final_state']), _flat(plain['final_state'])))
            tight = run('tight', grad_clip_norm=1e-3)
            for u in tight['updates']:
                self.assertAlmostEqual(u['grad_clip']['scale'] * u['grad_clip']['norm'], 1e-3, places=9)
                self.assertAlmostEqual(u['grad_clip']['norm'], u['tail']['gradient']['total_norm'], places=6)
            self.assertEqual(tight['estimator'], 'experimental arm')
            self.assertEqual(tight['grad_clip_norm'], 1e-3)
            # reward cap: with the injected edits the capped sum differs from the plain one
            capped = run('cap', dab_reward_cap=1., inject_records=inject, inject_update=1)
            self.assertEqual(capped['dab_reward_cap'], 1.)
            at = capped['updates'][0]['inject']
            self.assertNotEqual(at['reward_weighted_log_prob'], at['log_prob'])
            self.assertTrue(all(np.isfinite(u['loss']) for u in capped['updates']))
            # a policy with moments: the capped head's own layers start far below the other heads'
            policy = work / 'policy'
            policy.mkdir()
            start = run('start', updates=0)['final_state']
            own = tuple('%s.%d.' % (m, index) for m in ('output_heads', 'value_projection'))
            torch.save({n: p.detach().clone() for n, p in start['backbone']}, policy / 'backbone.pt')
            torch.save(start['decoder'].state_dict(), policy / 'decoder.pt')
            torch.save({'steps': 7, 'decoder': {n: torch.full_like(p, 1e-8 if n.startswith(own) else 1e-2).float()
                                                for n, p in start['decoder'].named_parameters()},
                        'backbone': {n: torch.full_like(p, 1e-2).float() for n, p in start['backbone']}},
                       policy / 'moments.pt')
            carried = run('carried', init_policy=policy, init_moments=1)
            floored = run('floored', init_policy=policy, init_moments=1, dab_moment_floor=.5)
            info = floored['dab_moment_floor']
            self.assertAlmostEqual(info['floor'], 1e-2, places=6)
            self.assertEqual(info['elements_raised_share'], 1.)
            self.assertGreater(info['tensors'], 0)
            moved = lambda r: float(sum((p.detach().double() - q.detach().double()).abs().sum()
                                        for (n, p), (_, q) in zip(r['final_state']['decoder'].named_parameters(),
                                                                  start['decoder'].named_parameters()) if n.startswith(own)))
            self.assertGreater(moved(carried), 0.)
            self.assertLess(moved(floored), moved(carried))                               # the floor shortens the step
            with self.assertRaises(ValueError):
                run('floor_without_moments', dab_moment_floor=.5)
            # a tenth of the learning rate on those layers: three groups, moments in the optimizer's order
            slow = run('slow', init_policy=policy, init_moments=1, dab_lr_scale=.1, lr_warmup_updates=2)
            self.assertEqual(slow['dab_lr_scale']['tensors'], info['tensors'])
            groups = slow['final_state']['optimizer'].optimizer.param_groups
            self.assertEqual(len(groups), 3)
            self.assertAlmostEqual(groups[1]['lr'], groups[0]['lr'] * .1, places=12)
            self.assertEqual(slow['init_moments']['tensors_with_moments'], slow['init_moments']['tensors'])
            self.assertLess(moved(slow), moved(run('warm', init_policy=policy, init_moments=1, lr_warmup_updates=2)))
            with self.assertRaises(ValueError):
                run('no_such_head', dab_lr_scale=.1, group_heads='no head has this name')
        # the optimizer's floor by itself: a floored tensor's second moment never falls under the floor
        w, v = torch.nn.Parameter(torch.ones(4)), torch.nn.Parameter(torch.ones(4))
        opt = MasterAdamW(groups=[([w], 1e-2), ([v], 1e-2)], fused=False)
        opt.load_second_moments([torch.full((4,), 1e-8), torch.full((4,), 1e-8)], 5)
        opt.floor_second_moments([w], 1e-2)
        w.grad, v.grad = torch.full((4,), 1e-3), torch.full((4,), 1e-3)
        opt.step()
        state = opt.optimizer.state
        self.assertGreaterEqual(float(state[opt.masters[0]]['exp_avg_sq'].min()), 1e-2 * .999)
        self.assertLess(float(state[opt.masters[1]]['exp_avg_sq'].max()), 1e-6)
        self.assertLess(float((1. - w).abs().max()), float((1. - v).abs().max()))
        with self.assertRaises(ValueError):
            opt.floor_second_moments([torch.nn.Parameter(torch.ones(1))], 1.)

    def test_scan_dump_of_sampled_traces_reinjects(self):
        """Stress test with the editor's own edits: a scan saves sampled traces as injectable records
        (no optimizer step), their event count is the trainer's unit, the scan can stop on time, and
        the saved traces inject through --inject-records unchanged."""
        import pickle
        from training.fast import rl, rl_train
        from training.fast.batch import K_CNORM
        from training.fast.test_rl import Sharing
        Sharing.setUpClass()
        labels = rl_train_labels(Sharing)
        index = int(np.bincount(np.asarray(labels['head'])[np.asarray(labels['kind']) == K_CNORM]).argmax())
        head = Sharing.schema.heads[index].name
        # the host count of one record equals the trainer's count on a labelled batch of it
        for k, record in enumerate(Sharing.records):
            prepared = rl.prepare([record], [0], Sharing.block_tokens[:1], Sharing.schema, 'cpu', labels=True)
            self.assertEqual(rl.head_events(record, head), rl.head_decisions(prepared, [index])[0])
        self.assertGreater(sum(rl.head_events(r, head) for r in Sharing.records), 0)
        self.assertEqual(rl.head_events(Sharing.records[0], 'no head has this name'), 0)
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)

            def run(name, **over):
                hooks = Hooks(work, 4, full=True, inline=True)
                options = dict(out=work / name, updates=3, tail_diagnostics=1, penalty='latent', group_heads=head) | over
                return rl_train.run(_full_args(work, **options), hooks)
            start = run('start', updates=0)
            dump = work / 'dump'
            scanned = run('scan', scan_seeds='11,12', dump_traces=dump, dump_heads=head, dump_min_events=0)
            self.assertTrue(torch.equal(_flat(scanned['final_state']), _flat(start['final_state'])))   # no step
            self.assertTrue(all(u['status'] == 'SAMPLED' and 'tail' not in u for u in scanned['updates']))  # no learning pass
            saved = []
            for u in scanned['updates']:
                d = u['dump']
                self.assertEqual(len(d['events']), 12)
                self.assertEqual(d['saved'], [i for i, t in enumerate(d['terminals']) if t != 'held'])
                saved += [(u['update'], i, d['events'][i]) for i in d['saved']]
            files = sorted(dump.glob('[0-9]*.pkl'))
            self.assertEqual([f.name for f in files], ['%03d_%03d.pkl' % (u, i) for u, i, _ in saved])
            records = [pickle.loads(f.read_bytes()) for f in files]
            for record, (u, i, n) in zip(records, saved):
                s = record['sampled']
                self.assertEqual((s['update'], s['group'], s['root'], s['events_of_heads']), (u, i // 4, i % 4, n))
                self.assertEqual(rl.head_events(record, head), n)
                self.assertEqual(s['scan_seed'], (11, 12)[u])
                self.assertEqual(record['pair_id'], str(s['record_index']))
            # a higher threshold saves only the traces at or above it
            top = max(n for _, _, n in saved)
            high = run('scan_high', scan_seeds='11,12', dump_traces=work / 'high', dump_heads=head, dump_min_events=top)
            self.assertEqual(len(list((work / 'high').glob('*.pkl'))),
                             sum(n >= top and t != 'held' for u in high['updates']
                                 for n, t in zip(u['dump']['events'], u['dump']['terminals'])))
            # the time limit stops the scan after the update that passes it
            short = run('short', scan_seeds='11,12,13', scan_minutes=1e-9)
            self.assertEqual(len(short['updates']), 1)
            self.assertEqual(short['scan_stopped']['after_updates'], 1)
            with self.assertRaises(ValueError):
                run('dump_without_scan', dump_traces=work / 'never')
            # the two saved traces with the most events, injected at update 2
            inject = work / 'inject'
            inject.mkdir()
            best = sorted(range(len(records)), key=lambda k: -saved[k][2])[:2]
            for k, j in enumerate(best):
                (inject / ('%06d.pkl' % k)).write_bytes(pickle.dumps(records[j]))
            injected = run('inject', inject_records=inject, inject_update=2, inject_coefficient=-1.)
            self.assertEqual(injected['inject']['dab_decisions'], sum(saved[j][2] for j in best))
            self.assertEqual(injected['updates'][1]['inject']['edits'], 2)
            self.assertIsNone(injected['updates'][0]['inject'])

    def test_no_brush_and_second_probe(self):
        """Third batch of the brush-mask test: with --no-brush no brush mask is ever sampled (roots and
        repairs), the mask-kind law is renormalised where traces and the fixed probes are scored, the
        setting does not outlive the run, and a second probe is reported like the first."""
        import pickle
        from training.fast import batch as batch_module, rl_train
        from training.fast.batch import K_CNORM
        from training.fast.test_rl import Sharing
        Sharing.setUpClass()
        labels = rl_train_labels(Sharing)
        head = Sharing.schema.heads[int(np.bincount(np.asarray(labels['head'])[np.asarray(labels['kind']) == K_CNORM]).argmax())].name
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            probe = work / 'probe'
            probe.mkdir()
            for i, record in enumerate(Sharing.records[:4]):
                (probe / ('%06d.pkl' % i)).write_bytes(pickle.dumps(record))

            def run(name, **over):
                options = dict(out=work / name, updates=3, tail_diagnostics=1, penalty='latent', probe_records=probe,
                               probe_heads=head) | over
                return rl_train.run(_full_args(work, **options), Hooks(work, 4, full=True, inline=True))
            plain = run('plain')
            self.assertIsNone(plain['no_brush'])
            self.assertNotIn('probe2', plain)
            sampled = lambda r: sum(u['sampled_brush']['root_decisions'] + u['sampled_brush']['repair_decisions']
                                    for u in r['updates'])
            self.assertGreater(sampled(plain), 0)                 # the tiny policy does sample brushes
            masked = run('no_brush', no_brush=1, probe2_records=probe, probe2_prefixes=head[:6])
            self.assertEqual(masked['estimator'], 'experimental arm')
            self.assertIn('node_kind', masked['no_brush']['masked'])
            self.assertEqual(sampled(masked), 0)                  # none sampled, in roots or repairs
            self.assertEqual(batch_module.MASKED_CHOICES, {})     # the mask does not outlive the run
            self.assertEqual(masked['probe2']['records'], 4)
            self.assertLess(masked['probe2']['start']['exact_kl_per_trace']['max'], 1e-9)
            for u in masked['updates']:
                self.assertTrue(np.isfinite(u['loss']))
                self.assertEqual(sum(u['terminals'].values()), 12)
                for key in ('probe', 'probe2'):
                    self.assertTrue(np.isfinite(u[key]['exact_kl_per_trace']['mean']))
                    self.assertGreater(u[key]['exact_kl_per_trace']['mean'], 0.)
                self.assertTrue(np.isfinite(u['tail']['d']['abs_max']))
            with self.assertRaises(ValueError):
                run('bad', no_brush=1, sft_anchor_records=work)
            batch_module.MASKED_CHOICES = {}

    def test_pool_recycle_runs(self):
        """Restarting the render pool between updates (small hosts): every update still completes
        with all its roots resolved. (Runs through the process pool are not reproducible update for
        update even without a restart: sampler rounds depend on raster timing.)"""
        from training.fast import rl_train
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            recycled = rl_train.run(_full_args(work, out=work / 'recycled', updates=3, pool_recycle_updates=1),
                                    Hooks(work, 4, full=True))
            self.assertEqual(recycled['pool_recycle_updates'], 1)
            self.assertEqual([u['pool_recycle_seconds'] > 0 for u in recycled['updates']], [False, True, True])
            for u in recycled['updates']:
                self.assertEqual(sum(u['terminals'].values()), 12)
                self.assertTrue(np.isfinite(u['loss']))
                self.assertEqual(u['groups_in_loss'], 3)

    def test_corpus_pass_blocks_repairs_and_resume(self):
        """One ordered pass over the pool (partial last update), a repair for every
        failed root and none otherwise, block boundaries driving the hook and the
        checkpoint, and exact resume across the pass."""
        from training.fast import rl_train
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            common = dict(passes=1, updates=None, groups=3, block_updates=2)
            hooks = Hooks(work, 7, full=True, inline=True)
            straight = rl_train.run(_full_args(work, checkpoint_dir=work / 'ck0', **common), hooks)
            self.assertEqual(straight['plan'], 'pass')
            self.assertEqual(straight['planned_updates'], 3)                 # 7 records / 3 groups
            self.assertEqual(straight['corpus']['last_update_groups'], 1)
            self.assertEqual([sum(u['terminals'].values()) for u in straight['updates']], [12, 12, 4])
            for u in straight['updates']:
                self.assertFalse(u['held'])
                failed = u['terminals'].get('invalid', 0) + u['terminals'].get('stopped', 0)
                self.assertEqual(u['roots_failed'], failed)
                self.assertEqual(u['repairs'], failed)                       # one repair per failed root
                self.assertEqual(u['denominator'], 4 * u['groups_in_loss'] + u['repairs'])
            self.assertGreater(sum(u['repairs'] for u in straight['updates']), 0)
            # blocks of 2 updates: [0, 1] and the final partial block [2]
            self.assertEqual(hooks.blocks, [{'block': 0, 'first_update': 0, 'last_update': 1, 'final': False},
                                            {'block': 1, 'first_update': 2, 'last_update': 2, 'final': True}])
            self.assertEqual([(b['block'], b['updates_with_step'], b['hook']) for b in straight['blocks']],
                             [(0, 2, {'seen': 1}), (1, 1, {'seen': 2})])
            self.assertEqual(sum(b['repairs'] for b in straight['blocks']),
                             sum(u['repairs'] for u in straight['updates']))
            self.assertEqual(sorted(p.name for p in (work / 'ck0').iterdir()), ['update_000002', 'update_000003'])
            # stop after the first block, then resume the same pass
            ck = work / 'ck'
            first = rl_train.run(_full_args(work, out=work / 'a', checkpoint_dir=ck, max_updates=2, **common),
                                 Hooks(work, 7, full=True, inline=True))
            self.assertEqual([u['update'] for u in first['updates']], [0, 1])
            resumed = rl_train.run(_full_args(work, out=work / 'b', checkpoint_dir=ck, resume=True, **common),
                                   Hooks(work, 7, full=True, inline=True))
            self.assertEqual(resumed['resumed_from']['update'], 2)
            self.assertEqual([u['update'] for u in resumed['updates']], [2])
            self.assertEqual(sum(resumed['updates'][0]['terminals'].values()), 4)
            self.assertTrue(torch.equal(_flat(straight['final_state']), _flat(resumed['final_state'])))
            self.assertEqual([u['loss'] for u in straight['updates']],
                             [u['loss'] for u in first['updates'] + resumed['updates']])
            # a cycling (timing) checkpoint is not a corpus-pass checkpoint
            with self.assertRaises(ValueError):
                rl_train.run(_full_args(work, out=work / 'c', checkpoint_dir=ck, resume=True, updates=3),
                             Hooks(work, 7, full=True, inline=True))
            # --no-repairs is the diagnostic: failed roots, no repairs
            plain = rl_train.run(_full_args(work, out=work / 'd', repairs=False, max_updates=1, **common),
                                 Hooks(work, 7, full=True, inline=True))
            self.assertEqual(plain['updates'][0]['repairs'], 0)
            self.assertGreater(plain['updates'][0]['roots_failed'], 0)

    def test_whole_pool_run_streams_and_block_caches_equal_the_pool_cache(self):
        """A corpus pass with the frozen reference cached per block of updates (rebuilt at each
        boundary from the saved SFT weights; in memory or file-backed) and with a live reference
        takes exactly the steps of the same pass with the whole pool cached up front; photo
        inputs are built per update and dropped; a resume in a later block rebuilds that block's
        cache before the checkpoint is loaded."""
        from training.fast import rl_train
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            common = dict(passes=2, updates=None, groups=3, block_updates=2)      # 9 records: 6 updates, 3 blocks
            runs = {}
            for name, over in (('pool', dict(reference_scope='pool')), ('block', {}),
                               ('file', dict(reference_cache_host_gib=0.)), ('live', dict(reference='live'))):
                hooks = Hooks(work, 9, full=True, inline=True)
                runs[name] = (rl_train.run(_full_args(work, out=work / name, **common, **over), hooks), hooks)
            pool, block = runs['pool'][0], runs['block'][0]
            self.assertEqual((pool['reference_scope'], block['reference_scope']), ('pool', 'block'))
            self.assertFalse(pool['streaming'])
            self.assertTrue(block['streaming'])
            self.assertEqual(pool['reference_memory']['contexts'], 27)            # 9 photos x 3 context kinds
            self.assertEqual(block['planned_updates'], 6)
            # three blocks of two updates, six photos each; the later two are built with the SFT weights swapped in
            self.assertEqual([(b['block'], b['before_update'], b['photos'], b['contexts'], b['weights_swapped'])
                              for b in block['reference_blocks']],
                             [(0, 0, 6, 18, False), (1, 2, 6, 18, True), (2, 4, 6, 18, True)])
            self.assertEqual({b['store'] for b in runs['file'][0]['reference_blocks']}, {'file'})
            self.assertTrue((work / 'file' / 'reference_cache').is_dir())
            want = _flat(pool['final_state'])
            for name in ('block', 'file', 'live'):
                report = runs[name][0]
                self.assertLess(float((_flat(report['final_state']) - want).abs().max()), 1e-9, name)
                for a, b in zip(pool['updates'], report['updates']):
                    self.assertAlmostEqual(a['loss'], b['loss'], places=9, msg=name)
                    self.assertEqual(a['terminals'], b['terminals'])
            # streaming: never more than two updates' photos held, against all nine in the pool run
            self.assertEqual(runs['pool'][1].photo_inputs.most_photos, 9)
            self.assertLessEqual(runs['block'][1].photo_inputs.most_photos, 6)
            self.assertLessEqual(runs['live'][1].photo_inputs.most_photos, 6)
            # every update's entry is in RL_UPDATES.jsonl with its interval and loss
            import json
            lines = [json.loads(line) for line in (work / 'block' / 'RL_UPDATES.jsonl').read_text().splitlines()]
            self.assertEqual([e['update'] for e in lines], list(range(6)))
            self.assertTrue(all(e['loss'] is not None and e['interval_seconds'] > 0 for e in lines))
            self.assertGreater(lines[2]['block_setup_seconds'], 0.)
            # a long run keeps only a window of entries in the report
            short = rl_train.run(_full_args(work, out=work / 'window', report_window=2, **common),
                                 Hooks(work, 9, full=True, inline=True))
            self.assertEqual([u['update'] for u in short['updates']], [4, 5])
            self.assertEqual(len((work / 'window' / 'RL_UPDATES.jsonl').read_text().splitlines()), 6)
            self.assertGreater(short['steady_wall_seconds_mean'], 0.)
            # stop in the second block (update 3 of 6), resume: block 1's cache is rebuilt first
            ck = work / 'ck'
            rl_train.run(_full_args(work, out=work / 'a', checkpoint_dir=ck, checkpoint_every=1, max_updates=3,
                                    **common), Hooks(work, 9, full=True, inline=True))
            resumed = rl_train.run(_full_args(work, out=work / 'b', checkpoint_dir=ck, checkpoint_every=1,
                                              resume=True, checkpoint_final=0, **common),
                                   Hooks(work, 9, full=True, inline=True))
            self.assertEqual(resumed['resumed_from']['update'], 3)
            self.assertFalse((ck / 'update_000006').exists())                     # --checkpoint-final 0
            self.assertTrue((ck / 'update_000005').exists())
            self.assertEqual([(b['block'], b['before_update'], b['weights_swapped'])
                              for b in resumed['reference_blocks']], [(1, 3, False), (2, 4, True)])
            self.assertTrue(torch.equal(_flat(resumed['final_state']), _flat(block['final_state'])))
            self.assertEqual([u['loss'] for u in resumed['updates']], [u['loss'] for u in block['updates'][3:]])
            self.assertEqual(resumed['fingerprint'], block['fingerprint'])
            self.assertGreater(block['fingerprint']['backbone_drift_l2'], 0.)
            self.assertGreater(block['fingerprint']['decoder_drift_l2'], 0.)

    def test_record_store_reads_on_demand(self):
        """Records are read when asked for and checked against their manifest row; the manifest
        rows keep only what the trainer reads."""
        import gzip
        import json
        import pickle
        from training.fast.rl_train import RecordStore, align_rows, manifest_rows
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            files = []
            for i in range(6):
                files.append(work / ('%06d.pkl' % i))
                files[-1].write_bytes(pickle.dumps({'pair_id': 'pair%d' % i, 'payload': i}))
            with gzip.open(work / 'm.jsonl.gz', 'wb') as f:
                for i in range(6):
                    f.write((json.dumps({'pair_id': 'pair%d' % i, 'before_sha256': 'sha%d' % i,
                                         'original_program': ['large'] * 50}) + '\n').encode())
            rows = manifest_rows([work / 'm.jsonl.gz'])
            self.assertEqual(rows[4], {'pair_id': 'pair4', 'before_sha256': 'sha4'})
            self.assertIs(align_rows(files, rows), rows)                       # same count: no record is opened
            store = RecordStore(files, rows, keep=2)
            self.assertEqual((len(store), store.loads), (6, 0))
            self.assertEqual([store[i]['payload'] for i in (0, 1, 1, 5)], [0, 1, 1, 5])
            self.assertEqual((store.loads, sorted(store.cache)), (3, [1, 5]))  # read once each, two kept
            with self.assertRaises(ValueError):                                # a record out of manifest order
                RecordStore(files[::-1], rows)[0]
            # fewer records than rows (a capture gap): matched by pair_id
            self.assertEqual([r['pair_id'] for r in align_rows(files[1:4], rows)], ['pair1', 'pair2', 'pair3'])

    def test_checkpoint_resume_is_exact(self):
        """3 straight updates == 1 update, checkpoint, new process objects,
        resume, 2 more: weights, FP32 masters and losses identical."""
        from training.fast import rl_train
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            straight = rl_train.run(_full_args(work), Hooks(work, 4, full=True, inline=True))
            ck = work / 'ck'
            first = rl_train.run(_full_args(work, out=work / 'a', updates=1, checkpoint_dir=ck, checkpoint_every=1),
                                 Hooks(work, 4, full=True, inline=True))
            self.assertTrue((ck / 'update_000001' / 'optimizer.pt').exists())
            self.assertFalse(list(ck.glob('*.tmp')))
            resumed = rl_train.run(_full_args(work, out=work / 'b', checkpoint_dir=ck, checkpoint_every=1, resume=True),
                                   Hooks(work, 4, full=True, inline=True))
            self.assertEqual(resumed['resumed_from']['update'], 1)
            self.assertEqual([u['update'] for u in resumed['updates']], [1, 2])
            self.assertTrue(torch.equal(_flat(straight['final_state']), _flat(resumed['final_state'])))
            self.assertEqual([u['loss'] for u in straight['updates']],
                             [u['loss'] for u in first['updates'] + resumed['updates']])
            moments = lambda r: torch.cat([v.reshape(-1).double() for st in
                                           r['final_state']['optimizer'].optimizer.state_dict()['state'].values()
                                           for v in st.values() if torch.is_tensor(v)])
            self.assertTrue(torch.equal(moments(straight), moments(resumed)))
            # a checkpoint of another run is refused
            with self.assertRaises(ValueError):
                rl_train.run(_full_args(work, out=work / 'c', seed=6, checkpoint_dir=ck, resume=True),
                             Hooks(work, 4, full=True, inline=True))


if __name__ == '__main__':
    unittest.main()
