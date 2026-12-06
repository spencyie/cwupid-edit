import unittest

from training.fast import retokenize as rt


class Retokenize(unittest.TestCase):
    def test_canonical_body_matches_capture_form(self):
        text = rt.canonical(rt.body({'mechanical': 'timing'}))
        self.assertEqual(text, '{"execution_semantics":"complete program from immutable original; no inherited '
                               'controls or masks","request":{"mechanical":"timing"}}')
        self.assertEqual(rt.canonical(rt.body({'text': 'café'})).count('é'), 1)

    def test_splice_and_count(self):
        ids = rt.splice([1, 2, 9, 3], 9, 4)
        self.assertEqual(ids, [1, 2, 9, 9, 9, 9, 3])
        self.assertEqual(rt.image_count(ids, 9), 4)
        with self.assertRaises(ValueError):
            rt.splice([1, 9, 9, 2], 9, 3)
        with self.assertRaises(ValueError):
            rt.image_count([9, 1, 9], 9)

    def test_messages_shape(self):
        m = rt.messages('sys', {'text': 'warmer'})
        self.assertEqual(m[0], {'role': 'system', 'content': 'sys'})
        self.assertEqual([c['type'] for c in m[1]['content']], ['image', 'text'])


if __name__ == '__main__':
    unittest.main()
