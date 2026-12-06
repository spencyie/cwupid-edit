"""CPU tests for the compliance-judge data path on synthetic data. No photo, no engine, no GPU.

  python -m unittest training.fast.judge.test_judge_data        (from the repository root; needs numpy)

A small numpy "renderer" stands in for the native one: exposure, white balance, saturation, contrast,
shadows, highlights and black-and-white on a synthetic colour image. Everything else is the real code path:
the labeling session's measurement and request wording (vendored), candidates, grades, groups.
"""
from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from . import build_examples as be
from . import candidates as cand
from . import generate as gen
from . import grade as gr
from . import label as lab
from .vendor import fact_sheet as fs
from .vendor import measured_sheet as ms

import measure  # vendored (vendor/__init__ puts it on the path)


def synthetic_image(seed, shape=(96, 128)):
    """A smooth colourful image with dark and bright areas (float RGB in 0..1)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    base = 0.15 + 0.7 * (xx / w)[..., None] * np.ones(3, np.float32)
    blocks = rng.uniform(0.1, 0.9, size=(4, 4, 3)).astype(np.float32)
    colour = np.kron(blocks, np.ones((h // 4, w // 4, 1), np.float32))
    image = 0.5 * base + 0.5 * colour + 0.05 * np.sin(yy / 5.0)[..., None]
    return np.clip(image, 0.02, 0.98).astype(np.float32)


def fake_render(image, calls):
    out = image.astype(np.float64).copy()
    for call in calls:
        op, p = call['op'], call['params']
        if op == 'exposure':
            out = out * (2.0 ** float(p.get('Exposure2012', 0.0)))
        elif op == 'wb':
            t, g = float(p.get('IncrementalTemperature', 0.0)), float(p.get('IncrementalTint', 0.0))
            out = out * np.array([1 + t / 250.0, 1 - g / 400.0, 1 - t / 250.0])
        elif op == 'vibsat':
            s = (float(p.get('Saturation', 0.0)) + 0.5 * float(p.get('Vibrance', 0.0))) / 100.0
            grey = out.mean(axis=-1, keepdims=True)
            out = grey + (out - grey) * (1.0 + s)
        elif op == 'contrast':
            out = 0.5 + (out - 0.5) * (1.0 + float(p.get('Contrast2012', 0.0)) / 150.0)
        elif op == 'shadows':
            out = out + (float(p.get('Shadows2012', 0.0)) / 100.0) * 0.25 * np.clip(1.0 - 2.5 * out, 0.0, 1.0)
        elif op == 'highlights':
            out = out + (float(p.get('Highlights2012', 0.0)) / 100.0) * 0.25 * np.clip(2.5 * out - 1.5, 0.0, 1.0)
        elif op == 'bw' and str(p.get('ConvertToGrayscale')).lower() == 'true':
            out = np.repeat(out.mean(axis=-1, keepdims=True), 3, axis=-1)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def fake_check(calls):
    for call in calls:
        for name, value in call['params'].items():
            if fs._is_number(value):
                limit = 5.0 if name == 'Exposure2012' else 100.0
                if abs(value) > limit:
                    raise ValueError('%s out of range' % name)


class FakeEnv:
    def __init__(self, image):
        self.image, self.saved, self.check = image, {}, fake_check

    def render(self, calls):
        return fake_render(self.image, calls)

    def source(self):
        return self.image

    def small(self, image):
        return image

    def masks(self, calls, shape):
        return {}

    def save(self, cid, image):
        self.saved[cid] = image
        return 'images/%s.jpg' % cid


def row(pair, photo, family, calls):
    return {'pair_id': pair, 'before_sha256': photo, 'family_id': family, 'split': 'train',
            'original_program': {'pair_id': pair, 'calls': calls, 'program_sha256': cand.canonical(calls)}}


def call(op, **params):
    return {'op': op, 'params': params}


ROWS = [
    row('a:1', 'photoA', 'famA', [call('exposure', Exposure2012=0.8), call('wb', IncrementalTemperature=40.0)]),
    row('a:2', 'photoA', 'famA', [call('exposure', Exposure2012=-0.9), call('vibsat', Saturation=45.0)]),
    row('b:1', 'photoB', 'famB', [call('wb', IncrementalTemperature=-45.0), call('vibsat', Saturation=-40.0),
                                  call('exposure', Exposure2012=0.6)]),
    row('c:1', 'photoC', 'famC', [call('vibsat', Saturation=50.0)]),
    row('d:1', 'photoD', 'famD', []),
    row('e:1', 'photoE', 'famB', [call('exposure', Exposure2012=1.0), call('contrast', Contrast2012=40.0)]),
]
IMAGES = {'photoA': synthetic_image(1), 'photoB': synthetic_image(2), 'photoC': synthetic_image(3),
          'photoD': synthetic_image(4), 'photoE': synthetic_image(5)}


def generate_all():
    near = cand.neighbours(ROWS)
    out = []
    for r in ROWS:
        env = FakeEnv(IMAGES[r['before_sha256']])
        out.append(gen.run_pair(r, None, env, siblings=near[r['pair_id']]['siblings'], donors=near[r['pair_id']]['donors']))
    return out


def net(image, calls):
    return measure.Session(image, fake_render(image, calls), 'srgb').measure()


def item(attribute, direction, *, scope=None, mode='direction', tier=None, critical=True, weight=2, **extra):
    out = {'rid': 'R1', 'scope': scope or {'type': 'whole'}, 'attribute': attribute, 'direction': direction,
           'mode': mode, 'tier': tier, 'critical': critical, 'weight': weight, 'sources': []}
    out.update(extra)
    return out


class OutcomeTest(unittest.TestCase):
    image = synthetic_image(7)

    def judge(self, wanted, calls, **extra):
        return gr.outcome(wanted, net(self.image, calls), possible=gr.witness(wanted, view=gr.program_view(calls)),
                          calls=calls, **extra)['outcome']

    def test_direction_met_absent_reversed(self):
        brighter = [call('exposure', Exposure2012=0.7)]
        self.assertEqual(self.judge(item('lightness', 1), brighter), 'met')
        self.assertEqual(self.judge(item('lightness', -1), brighter), 'reversed')
        self.assertEqual(self.judge(item('lightness', 1), []), 'absent')

    def test_amount_word(self):
        slight, strong = [call('exposure', Exposure2012=0.12)], [call('exposure', Exposure2012=1.3)]
        self.assertEqual(self.judge(item('lightness', 1, mode='word', tier='strong'), slight), 'under')
        self.assertEqual(self.judge(item('lightness', 1, mode='word', tier='slight'), strong), 'over')
        self.assertEqual(self.judge(item('lightness', 1, mode='word', tier='strong'), strong), 'met')

    def test_tier_tolerance_is_a_quarter_width(self):
        low, mid, high = ms.BOUNDS['dL']
        self.assertEqual(gr._amount('dL', mid - 0.2 * (high - mid), 'moderate', ms.BOUNDS), 'met')
        self.assertEqual(gr._amount('dL', mid - 0.3 * (high - mid), 'moderate', ms.BOUNDS), 'under')
        self.assertEqual(gr._amount('dL', high + 0.3 * (high - mid), 'moderate', ms.BOUNDS), 'over')
        self.assertEqual(gr._amount('dL', 10 * high, 'strong', ms.BOUNDS), 'met')

    def test_cross_talk_is_left_unlabelled(self):
        # Exposure alone moves the mean b* of a photo with a colour bias, and the contrast measure. Neither
        # is a change of warmth or contrast: the program has no such setting, so the outcome is unlabelled
        # whenever the render shows one, and "absent" when it shows none.
        calls = [call('exposure', Exposure2012=0.9)]
        measurement = net(self.image, calls)
        for attribute in ('warmth', 'tint', 'contrast', 'chroma'):
            wanted = item(attribute, 1)
            raw = ms.measure_fact({'type': 'whole'}, attribute, measurement)
            result = gr.outcome(wanted, measurement, possible=gr.witness(wanted, view=gr.program_view(calls)), calls=calls)
            if raw['visible']:
                self.assertEqual((result['outcome'], result['reason']), ('unresolved', 'program_and_render_disagree'), attribute)
            else:
                self.assertEqual(result['outcome'], 'absent', attribute)
        self.assertTrue(ms.measure_fact({'type': 'whole'}, 'warmth', measurement)['visible'])     # the case that was found
        self.assertEqual(gr.outcome(item('contrast', 1), measurement)['reason'], 'program_cannot_tell')   # no witness given

    def test_both_witnesses_agree(self):
        for value, expected in ((60.0, 'met'), (-60.0, 'reversed')):
            self.assertEqual(self.judge(item('contrast', 1), [call('contrast', Contrast2012=value)]), expected)
            self.assertEqual(self.judge(item('warmth', 1), [call('wb', IncrementalTemperature=value)]), expected)

    def test_witness_from_what_was_done_to_the_controls(self):
        base = [call('exposure', Exposure2012=0.8), call('wb', IncrementalTemperature=40.0)]
        wanted = item('lightness', 1, sources=[{'op': 'exposure', 'param': 'Exposure2012', 'value': 0.8}], fact_direction=1)
        cases = {'kept': (base, {'right'}), 'overdone': ([call('exposure', Exposure2012=2.0)], {'right'}),
                 'weakened': ([call('exposure', Exposure2012=0.24)], {'right', 'absent'}),
                 'reversed': ([call('exposure', Exposure2012=-0.8)], {'reversed'}),
                 'zeroed': ([call('exposure', Exposure2012=0.0)], {'absent'}), 'removed': ([], {'absent'})}
        for name, (calls, expected) in cases.items():
            self.assertEqual(gr.witness(wanted, base_calls=base, calls=calls), expected, name)
        asked_darker = dict(wanted, direction=-1)                       # a reversed request keeps fact_direction
        self.assertEqual(gr.witness(asked_darker, base_calls=base, calls=base), {'reversed'})
        self.assertEqual(gr.witness(asked_darker, base_calls=base, calls=[call('exposure', Exposure2012=-0.8)]), {'right'})

    def test_weakened_edit_that_no_longer_shows_is_absent(self):
        base = [call('exposure', Exposure2012=0.3)]
        weak = [call('exposure', Exposure2012=0.03)]
        wanted = item('lightness', 1, sources=[{'op': 'exposure', 'param': 'Exposure2012', 'value': 0.3}], fact_direction=1)
        result = gr.outcome(wanted, net(self.image, weak), possible=gr.witness(wanted, base_calls=base, calls=weak))
        self.assertEqual(result['outcome'], 'absent')

    def test_named_colour(self):
        wanted = item('tint_colour', 1, colour='blue', fact_direction=1, fact_colour='blue')
        self.assertEqual(gr._relative(wanted, 1, 'blue'), 'right')
        self.assertEqual(gr._relative(wanted, 1, 'yellow'), 'reversed')
        self.assertEqual(gr._relative(wanted, 1, 'purple'), 'absent')
        self.assertEqual(gr._relative(wanted, 0, None), 'absent')

    def test_exact_number_is_checked_on_the_program(self):
        exact = item('lightness', 1, mode='exact', exact={'op': 'exposure', 'param': 'Exposure2012', 'value': 0.4, 'name': 'Exposure'})
        outcomes = {v: gr.outcome(exact, None, calls=[call('exposure', Exposure2012=v)])['outcome']
                    for v in (0.4, 0.45, 0.2, 1.0, -0.4)}
        self.assertEqual(outcomes, {0.4: 'met', 0.45: 'met', 0.2: 'under', 1.0: 'over', -0.4: 'reversed'})
        self.assertEqual(gr.outcome(exact, None, calls=[])['outcome'], 'absent')
        self.assertEqual(gr.outcome(exact, None)['outcome'], 'unresolved')

    def test_black_and_white_is_read_from_the_render(self):
        mono = net(self.image, [call('bw', ConvertToGrayscale='True')])
        self.assertEqual(gr.outcome(item('monochrome', 1), mono)['outcome'], 'met')
        self.assertEqual(gr.outcome(item('monochrome', 1), net(self.image, []))['outcome'], 'absent')


class GradeTest(unittest.TestCase):
    def grade(self, pattern, role='general'):
        items = [item('lightness', 1, critical=c, weight=w) for _, c, w in pattern]
        return gr.grade(items, [{'outcome': o} for o, _, _ in pattern], role=role)

    def test_steps_and_caps(self):
        self.assertEqual(self.grade([('met', True, 2), ('met', False, 1)])['grade'], 5)
        self.assertEqual(self.grade([('met', True, 3), ('absent', False, 1)])['grade'], 4)       # S = 0.75
        self.assertEqual(self.grade([('met', True, 2), ('under', True, 2)])['grade'], 4)         # S = 0.75
        self.assertEqual(self.grade([('under', True, 2)])['grade'], 3)                           # S = 0.5
        self.assertEqual(self.grade([('met', True, 3), ('absent', True, 2)])['grade'], 3)        # cap: critical absent
        self.assertEqual(self.grade([('met', True, 3), ('met', True, 3), ('met', True, 3), ('reversed', True, 2)])['grade'], 2)
        self.assertEqual(self.grade([('absent', True, 2)])['grade'], 1)
        self.assertEqual(self.grade([('reversed', True, 2), ('reversed', True, 2)])['grade'], 1)
        self.assertEqual(self.grade([('met', True, 3), ('reversed', False, 1)])['grade'], 4)     # a slight one reversed

    def test_no_grade_cases(self):
        self.assertIsNone(self.grade([('met', True, 2), ('unresolved', True, 2)])['grade'])
        self.assertEqual(self.grade([('met', True, 2), ('unresolved', True, 2)])['reason'], 'critical_unresolved')
        self.assertIsNone(self.grade([('met', False, 1), ('unresolved', False, 3)])['grade'])    # under half resolved
        self.assertEqual(self.grade([('met', True, 3), ('unresolved', False, 1)])['grade'], 5)
        self.assertIsNone(gr.grade([], [], role='open')['grade'])

    def test_bounds_when_something_is_unresolved(self):
        full = self.grade([('met', True, 3), ('under', False, 1)])
        self.assertEqual((full['grade'], full['lo'], full['hi']), (4, 4, 4))
        low = self.grade([('reversed', True, 3), ('unresolved', True, 2)])          # already clearly low
        self.assertEqual((low['grade'], low['lo'], low['hi']), (None, 1, 2))
        open_ = self.grade([('met', True, 2), ('unresolved', True, 2)])             # could be anything from 2 to 5
        self.assertEqual((open_['grade'], open_['lo'], open_['hi']), (None, 2, 5))
        slight = self.grade([('met', True, 3), ('unresolved', False, 1)])           # a slight one unread: 4 or 5
        self.assertEqual((slight['grade'], slight['lo'], slight['hi']), (5, 4, 5))

    def test_rule_variants_only_move_what_they_name(self):
        items = [item('lightness', 1, critical=True, weight=3), item('warmth', 1, critical=False, weight=1)]
        outcomes = [{'outcome': 'met'}, {'outcome': 'under'}]
        base = gr.grade(items, outcomes, role='general')['grade']                    # S = 3.5/4 = 0.875 -> 4
        self.assertEqual(base, 4)
        self.assertEqual(gr.grade(items, outcomes, role='general', rule=gr.RULE_VARIANTS['equal_weights'])['grade'], 4)
        self.assertEqual(gr.grade(items, outcomes, role='general', rule=gr.RULE_VARIANTS['steps_stricter_0.35_0.60_0.85'])['grade'], 4)
        self.assertEqual(gr.grade(items, outcomes, role='general', rule={'top': 0.85})['grade'], 5)
        reversed_ = [{'outcome': 'met'}, {'outcome': 'met'}]
        items[1]['critical'] = True
        capped = [{'outcome': 'met'}, {'outcome': 'reversed'}]
        self.assertEqual(gr.grade(items, capped, role='general')['grade'], 2)
        self.assertEqual(gr.grade(items, capped, role='general', rule=gr.RULE_VARIANTS['no_caps'])['grade'], 4)
        self.assertEqual(gr.grade(items, capped, role='general', rule=gr.RULE_VARIANTS['caps_stricter_1_and_2'])['grade'], 1)
        self.assertEqual(gr.grade(items, reversed_, role='general', rule=gr.RULE_VARIANTS['no_caps'])['grade'], 5)

    def test_leave_it_as_it_is(self):
        self.assertEqual(gr.grade([], [], role='none', measurement={'whole': {'delta_e': 0.3}})['grade'], 5)
        self.assertEqual(gr.grade([], [], role='none', measurement={'whole': {'delta_e': 2.0}})['grade'], 3)
        self.assertEqual(gr.grade([], [], role='none', measurement={'whole': {'delta_e': 9.0}})['grade'], 1)

    def test_selective_outside_change_caps(self):
        items = [item('lightness', 1, scope={'type': 'region', 'ref': 'm'})]
        result = gr.grade(items, [{'outcome': 'met'}], role='selective', measurement={'outside_regions': {'delta_e': 2.0}})
        self.assertEqual(result['grade'], 3)
        result = gr.grade(items, [{'outcome': 'met'}], role='selective', measurement={'outside_regions': {'delta_e': 0.4}})
        self.assertEqual(result['grade'], 5)

    def test_specific_unclaimed_change_caps(self):
        image = synthetic_image(9)
        measurement = net(image, [call('exposure', Exposure2012=0.5), call('wb', IncrementalTemperature=60.0)])
        items = [item('lightness', 1)]
        self.assertTrue(any(a == 'warmth' for a, _ in gr.unclaimed_changes(items, measurement)))
        result = gr.grade(items, [{'outcome': 'met'}], role='specific', measurement=measurement)
        self.assertLess(result['grade'], 5)
        self.assertEqual(gr.grade(items, [{'outcome': 'met'}], role='general', measurement=measurement)['grade'], 5)


class CandidateTest(unittest.TestCase):
    calls = [call('exposure', Exposure2012=0.8), call('wb', IncrementalTemperature=40.0, IncrementalTint=5.0),
             call('curves', curves={'ToneCurvePV2012': [[0, 10], [128, 150], [255, 250]]}),
             call('bw', ConvertToGrayscale='True')]

    def test_actions(self):
        control = ('exposure', 'Exposure2012', None)
        get = lambda action: cand.apply(self.calls, [control], action, fake_check)[0][0]['params']['Exposure2012']
        self.assertAlmostEqual(get('reverse'), -0.8)
        self.assertAlmostEqual(get('drop'), 0.0)
        self.assertAlmostEqual(get('weaken'), 0.24)
        self.assertAlmostEqual(get('overdo'), 2.0)
        self.assertAlmostEqual(get(0.5), 0.4)

    def test_overdo_falls_back_when_invalid(self):
        calls = [call('wb', IncrementalTemperature=50.0)]
        out, log = cand.apply(calls, [('wb', 'IncrementalTemperature', None)], 'overdo', fake_check)
        self.assertAlmostEqual(out[0]['params']['IncrementalTemperature'], 87.5)        # 2.5x is out of range, 1.75x fits
        self.assertEqual(log[0]['method'], 'scaled 1.75')

    def test_curve_and_boolean(self):
        out, _ = cand.apply(self.calls, [('curves', 'ToneCurvePV2012', None)], 'reverse', fake_check)
        self.assertEqual(out[2]['params']['curves']['ToneCurvePV2012'], [[0, 0], [128, 106], [255, 255]])
        out, _ = cand.apply(self.calls, [('bw', 'ConvertToGrayscale', None)], 'reverse', fake_check)
        self.assertEqual(out[3]['params']['ConvertToGrayscale'], 'False')
        out, log = cand.apply(self.calls, [('bw', 'ConvertToGrayscale', None)], 'weaken', fake_check)
        self.assertIsNone(log[0]['method'])
        self.assertEqual(out, self.calls)

    def test_original_untouched_and_missing_control(self):
        before = copy.deepcopy(self.calls)
        _, log = cand.apply(self.calls, [('contrast', 'Contrast2012', None)], 'reverse', fake_check)
        self.assertIsNone(log[0]['method'])
        self.assertEqual(self.calls, before)

    def test_neighbours_and_components(self):
        near = cand.neighbours(ROWS)
        self.assertEqual([s['pair_id'] for s in near['a:1']['siblings']], ['a:2'])
        self.assertEqual(near['c:1']['siblings'], [])
        component = cand.components(ROWS)
        self.assertEqual(component['a:1'], component['a:2'])
        self.assertEqual(component['b:1'], component['e:1'])          # same family, different photo
        for pair, entry in near.items():
            for donor in entry['donors']:
                self.assertNotEqual(component[donor['pair_id']], component[pair])
                self.assertTrue(cand.is_global(donor['original_program']['calls']))


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generated = generate_all()
        builder = be.Builder('train', ROWS)
        for g in cls.generated:
            builder.add_label(g['pair_id'], g['record'])
        cls.builder = builder
        pool = builder.lendable()
        cls.examples = [e for g in cls.generated for e in builder.build(json.loads(json.dumps(g)), pool)]
        cls.by_id = {e['id']: e for e in cls.examples}

    def test_v2_amounts_rebuild(self):
        # fs-meas-v2 requests on the same renders: the human edit is never under or over its own amount
        # words, every request-side variant differs from the own request, and 2x2 groups stay well formed.
        builder = be.Builder('train', ROWS, amounts='net')
        for g in self.generated:
            builder.add_label(g['pair_id'], g['record'])
        pool = builder.lendable()
        examples = [e for g in self.generated for e in builder.build(json.loads(json.dumps(g)), pool)]
        by_id = {e['id']: e for e in examples}
        graded = [p for p, own in builder.own.items() if own['items'] and own['role'] in lab.GRADED_ROLES]
        self.assertGreaterEqual(len(graded), 4)
        for pair in graded:
            own = by_id['%s|human|own' % pair]
            self.assertEqual(own['request_of'], pair)
            self.assertFalse(set(own['clause_outcomes']) & {'under', 'over'}, own)
            self.assertEqual(by_id['%s|source|own' % pair]['grade'], 1, pair)
        for example in examples:
            if example['req_kind'] in ('sibling', 'unrelated'):
                self.assertEqual(example['request'], builder.own[example['request_of']]['text'])
            elif example['req_kind'] != 'own':
                self.assertIsNone(example['request_of'])
        groups = {}
        for example in examples:
            for group in example['groups']:
                if group.startswith('G3|'):
                    groups.setdefault(group, []).append(example)
        self.assertTrue(groups)
        for group, members in groups.items():
            self.assertEqual(len(members), 4, group)
            self.assertEqual(len({m['request'] for m in members}), 2, group)
        tally = builder.stats['two_by_two']
        self.assertGreaterEqual(tally['single_fits_rendered'], 1)

    def test_natural_wording_join(self):
        from . import reword as rw
        texts = rw.own_texts(self.examples)
        pairs = sorted(texts)
        wordings = {p: {'template': rw.squash(texts[p]), 'natural': ['please do it like so %d' % i, 'another way %d' % i]}
                    for i, p in enumerate(pairs)}
        wordings[pairs[0]]['template'] = 'some other request'           # a stale template is refused
        wordings['nobody:1'] = {'template': 'x', 'natural': ['whatever it takes']}
        ok, refused = rw.accepted(wordings, texts)
        self.assertNotIn(pairs[0], ok)
        self.assertEqual(refused['template_differs_from_this_build'], 1)
        self.assertEqual(refused['pair_has_no_request_here'], 1)
        mixed, tally = rw.run('mix', self.examples, ok, 0.5)
        self.assertEqual(len(mixed), len(self.examples))
        for before, after in zip(self.examples, mixed):
            self.assertEqual(after['id'], before['id'])
            for name in ('grade', 'lo', 'hi', 'clause_outcomes', 'groups', 'image', 'original'):
                self.assertEqual(after.get(name), before.get(name))
            if after.get('wording') == 'natural':
                self.assertTrue(after['no_items'])
                self.assertIn(after['request'], ok[before['request_of']])
                self.assertEqual(after['template_request'], before['request'])
                self.assertIn(before['req_kind'], ('own', 'sibling', 'unrelated'))
            else:
                self.assertEqual(after['request'], before['request'])
        natural = [e for e in mixed if e.get('wording') == 'natural']
        self.assertTrue(natural)
        self.assertLess(len(natural), sum(e.get('request_of') in ok for e in self.examples))
        everything, _ = rw.run('all', self.examples, ok, 1.0)
        self.assertEqual(len(everything), sum(e.get('request_of') in ok and not e.get('e4_kind') for e in self.examples))
        by_request = {}
        for example in everything:                                      # one wording per request in the test set
            by_request.setdefault(example['request_of'], set()).add(example['request'])
        self.assertTrue(all(len(v) == 1 for v in by_request.values()))
        from . import data
        self.assertEqual(data.tail_text(natural[0], True)[0].count('Items:'), 1 if natural[0].get('clauses') else 0)

    def test_every_pair_generated(self):
        self.assertTrue(all(g['ok'] for g in self.generated))
        for g in self.generated:
            self.assertEqual({c['status'] for c in g['candidates']}, {'rendered'})
            json.dumps(g)                                             # numbers and text only

    def test_own_text_is_reproduced(self):
        for g in self.generated:
            if g['label']['role'] in lab.GRADED_ROLES:
                self.assertTrue(g['label']['reproduces_text'], g['label'])

    def test_human_follows_and_unchanged_does_not(self):
        graded = [g['pair_id'] for g in self.generated if g['label']['role'] in lab.GRADED_ROLES]
        self.assertGreaterEqual(len(graded), 4)
        for pair in graded:
            self.assertGreaterEqual(self.by_id['%s|human|own' % pair]['grade'], 4, pair)
            self.assertEqual(self.by_id['%s|source|own' % pair]['grade'], 1, pair)
            flipped = self.by_id.get('%s|flipped|own' % pair)
            self.assertIsNotNone(flipped, pair)
            self.assertLessEqual(flipped['grade'], 2, pair)

    def test_opposite_request_is_not_followed(self):
        seen = 0
        for example in self.examples:
            if example['req_kind'] == 'opposite' and example['cid'] == 'human':
                self.assertLessEqual(example['grade'], 2, example['id'])
                self.assertNotEqual(example['request'], self.by_id['%s|human|own' % example['pair_id']]['request'])
                seen += 1
        self.assertGreaterEqual(seen, 4)

    def test_two_by_two_groups(self):
        groups = {}
        for example in self.examples:
            for group in example['groups']:
                if group.startswith('G3|'):
                    groups.setdefault(group, []).append(example)
        self.assertTrue(groups)
        valid = 0
        for group, members in groups.items():
            self.assertEqual(len(members), 4, group)
            self.assertEqual(len({m['cid'] for m in members}), 2, group)
            self.assertEqual(len({m['request'] for m in members}), 2, group)
            interactions = {m.get('interaction', {}).get(group) for m in members}
            self.assertEqual(len(interactions), 1)
            valid += (interactions.pop() or 0) >= be.INTERACTION_MIN
        self.assertGreaterEqual(valid, 3)

    def test_blind_scorers_are_at_chance_on_two_by_two(self):
        # The construction's point: nothing that depends on the image alone, or on the request alone,
        # can order a counterbalanced group.
        valid = [e for e in self.examples if any(v >= be.INTERACTION_MIN for v in e.get('interaction', {}).values())]
        groups = {}
        for example in valid:
            for group, value in example['interaction'].items():
                if value >= be.INTERACTION_MIN:
                    groups.setdefault(group, []).append(example)
        for scorer in (lambda e: lab.h('image', e['cid'], e['pair_id']), lambda e: lab.h('text', e['request'])):
            right = 0.0
            for members in groups.values():
                score = {(m['cid'], m['request']): scorer(m) for m in members}
                (a, b), (ra, rb) = sorted({m['cid'] for m in members}), sorted({m['request'] for m in members})
                diagonal = score[(a, ra)] + score[(b, rb)] - score[(a, rb)] - score[(b, ra)]
                self.assertEqual(diagonal, 0)
                right += 0.5
            self.assertEqual(right / len(groups), 0.5)

    def test_sibling_requests_and_candidates(self):
        self.assertIn('a:1|sibling_0|own', self.by_id)
        sibling = [e for e in self.examples if e['pair_id'] == 'a:1' and e['req_kind'] == 'sibling']
        self.assertTrue(sibling)
        # a:2 darkens; a:1 brightens: a:1's edit does not follow a:2's request.
        self.assertLessEqual(self.by_id['a:1|human|sibling0']['grade'], 2)
        self.assertGreaterEqual(self.by_id['a:1|sibling_0|sibling0']['grade'], 4)

    def test_empty_program_pair(self):
        self.assertEqual(self.by_id['d:1|human|own']['role'], 'none')
        self.assertEqual(self.by_id['d:1|human|own']['grade'], 5)

    def test_no_example_crosses_components(self):
        component = self.builder.component
        for example in self.examples:
            self.assertEqual(example['component'], component[example['pair_id']])
        for g in self.generated:
            for c in g['candidates']:
                if c['kind'] == 'transplant':
                    self.assertNotEqual(component[c['meta']['pair_id']], component[g['pair_id']])

    def test_deterministic(self):
        again = generate_all()
        strip = lambda g: json.dumps({k: v for k, v in g.items() if k != 'seconds'}, sort_keys=True)
        self.assertEqual([strip(g) for g in again], [strip(g) for g in self.generated])

    def test_similarity_target(self):
        for pair in ('a:1', 'b:1'):
            self.assertAlmostEqual(self.by_id['%s|human|own' % pair]['sim'], 0.0, places=4)
            self.assertGreater(self.by_id['%s|source|own' % pair]['sim'], 1.0)

    def test_sensitivity_counts(self):
        builder = be.Builder('train', ROWS, sensitivity=True)
        for g in self.generated:
            builder.add_label(g['pair_id'], g['record'])
        pool = builder.lendable()
        for g in self.generated:
            builder.build(json.loads(json.dumps(g)), pool)
        table = builder.stats['sensitivity']
        self.assertEqual(set(table), set(gr.RULE_VARIANTS) | set(gr.TOLERANCE_VARIANTS))
        for name, tally in table.items():
            self.assertGreater(tally['graded'], 0)
            moved = sum(v for k, v in tally.items() if k.startswith('delta_') and k != 'delta_+0')
            self.assertEqual(moved, tally['changed'], name)

    def test_shortcut_checks_run(self):
        report = be.shortcut_checks(self.examples, self.examples)
        self.assertEqual(set(report), {'request_words_only', 'size_of_change_only', 'how_it_was_made_only'})
        self.assertEqual(report['size_of_change_only']['two_by_two']['pairs'] > 0, True)

    def test_change_vector(self):
        vector = self.by_id['a:1|human|own']['change']
        self.assertEqual(len(vector), len(gr.CHANGE_KEYS) + len(gr.CHANGE_ZONES))
        self.assertGreater(vector[0], 4.0)                            # +0.8 EV is a clear L* rise


class RequestVariantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        image = IMAGES['photoB']
        cls.row = ROWS[2]
        env = FakeEnv(image)
        cls.generated = gen.run_pair(cls.row, None, env)
        label = ms.build_label_v1(cls.row, cls.generated['record'], seed=0)
        cls.own, cls.ctx = lab.own_request(label, cls.row['original_program']['calls'])
        cls.human = next(c for c in cls.generated['candidates'] if c['cid'] == 'human')
        cls.variants = {v['kind']: v for v in lab.variants(cls.own, cls.ctx, cls.human['main'])}

    def test_opposite_reverses_every_item(self):
        self.assertIn('opposite', self.variants)
        own = {i['rid']: i for i in self.own['items']}
        for reversed_item in self.variants['opposite']['items']:
            self.assertEqual(reversed_item['direction'], -own[reversed_item['rid']]['direction'])

    def test_single_reversal_matches_the_candidate(self):
        if len(self.own['clauses']) < 2:
            self.skipTest('one clause')
        index = lab.single_group(self.ctx, self.own['clauses'])
        self.assertEqual(self.generated['single_clause'], index)
        variant = self.variants['single_rev']
        self.assertEqual(variant['meta']['clause'], index)
        changed = [i['rid'] for i, o in zip(variant['items'], self.own['items']) if i['direction'] != o['direction']]
        self.assertEqual(sorted(changed), sorted(self.own['clauses'][index]['rids']))
        single = next(c for c in self.generated['candidates'] if c['cid'] == self.generated['aliases']['single'])
        result = gr.evaluate(variant['items'], single['main'], role=variant['role'], calls=single['calls'],
                             base_calls=self.row['original_program']['calls'])
        self.assertGreaterEqual(result['grade'], 4)

    def test_variants_change_the_words(self):
        texts = {v['text'] for v in self.variants.values()} | {self.own['text']}
        self.assertEqual(len(texts), len(self.variants) + 1)

    def test_no_edit_and_borrowed(self):
        request = lab.no_edit_request('x')
        self.assertIn(request['text'], fs.NO_EDIT_BANK)
        borrowed = lab.borrowed(self.own, 'unrelated', 'q')
        borrowed['items'][0]['direction'] = 99
        self.assertNotEqual(self.own['items'][0]['direction'], 99)


if __name__ == '__main__':
    unittest.main()
