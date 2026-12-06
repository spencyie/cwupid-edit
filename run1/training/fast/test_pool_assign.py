"""How an update's photos are dealt out over the render workers (RenderPool.assign, --pool-balance).
No worker process is started: only the bookkeeping is exercised.

Run: python -B -m unittest training.fast.test_pool_assign
"""
from __future__ import annotations

import collections
import random
import unittest

from training.fast.pool import InlinePool, RenderPool


def pool(workers, sources):
    """A RenderPool's bookkeeping without its processes."""
    made = RenderPool.__new__(RenderPool)
    made.n, made.sources, made.replicas = workers, {}, {}
    made._dealt, made._deal_from = [], 0
    made.outstanding = [0] * workers
    for i in range(sources):
        made.register('p%d' % i, '/nowhere/%d.jpg' % i, 'sha%d' % i)
    return made


def load(made, keys):
    return collections.Counter(made.sources[key][2][0] for key in keys)


class Assign(unittest.TestCase):
    def test_registering_alone_is_uneven_in_a_shuffled_order(self):
        """What --pool-balance is for: 32 photos drawn anywhere from the pool fall on 20 workers by their
        record number, and one worker gets several."""
        made = pool(20, 8000)
        worst = []
        for seed in range(50):
            keys = ['p%d' % i for i in random.Random(seed).sample(range(8000), 32)]
            worst.append(max(load(made, keys).values()))
        self.assertGreaterEqual(sum(worst) / len(worst), 3.5)        # typically four or five on the fullest worker
        neighbours = ['p%d' % i for i in range(3200, 3232)]           # the pilots: file order
        self.assertEqual(max(load(made, neighbours).values()), 2)

    def test_dealt_in_order_no_worker_holds_more_than_its_share(self):
        made = pool(20, 8000)
        for seed in range(50):
            keys = ['p%d' % i for i in random.Random(seed).sample(range(8000), 32)]
            self.assertTrue(made.assign(keys, tag=seed))
            counts = load(made, keys)
            self.assertEqual((len(counts), max(counts.values()), min(counts.values())), (20, 2, 1))
            # photos that share a worker are a whole worker count apart in the update: other rollout waves
            where = collections.defaultdict(list)
            for position, key in enumerate(keys):
                where[made.sources[key][2][0]].append(position)
            self.assertTrue(all(b - a == 20 for a, b in (v for v in where.values() if len(v) == 2)))

    def test_as_many_workers_as_photos_is_one_each(self):
        made = pool(32, 500)
        keys = ['p%d' % i for i in random.Random(1).sample(range(500), 32)]
        made.assign(keys, tag=0)
        self.assertEqual(set(load(made, keys).values()), {1})

    def test_a_deal_under_the_same_tag_is_left_alone(self):
        """The update before prepares a photo ahead; the update itself must find it on the same worker."""
        made = pool(20, 200)
        keys = ['p%d' % i for i in range(100, 132)]
        made.assign(keys, tag=7)
        before = {key: made.sources[key][2] for key in keys}
        made.assign(['p%d' % i for i in range(32)], tag=8)            # the next update moves the starting worker
        self.assertFalse(made.assign(keys, tag=7))
        self.assertEqual({key: made.sources[key][2] for key in keys}, before)
        self.assertEqual(made.sources['p100'][:2], ('/nowhere/100.jpg', 'sha100'))      # the file is untouched

    def test_the_next_deal_continues_where_the_last_stopped(self):
        made = pool(20, 200)
        made.assign(['p%d' % i for i in range(32)], tag=0)
        made.assign(['p%d' % i for i in range(32, 64)], tag=1)
        self.assertEqual(made.sources['p32'][2], [12])                 # 32 photos on from worker 0
        both = load(made, ['p%d' % i for i in range(64)])
        self.assertEqual(max(both.values()) - min(both.values()), 1)   # 64 over 20: three or four each

    def test_replicas_keep_their_spread(self):
        made = pool(8, 4)
        made.register('q', '/nowhere/q.jpg', 'shaq', replicas=4)
        made.assign(['q'], tag=0)
        self.assertEqual(made.sources['q'][2], [0, 2, 4, 6])

    def test_the_one_process_pool_has_nothing_to_deal(self):
        inline = InlinePool.__new__(InlinePool)
        self.assertFalse(inline.assign(['p0'], tag=0))


class Looks(unittest.TestCase):
    def test_looks_at_the_queue_in_a_burst_share_one(self):
        import queue
        import time
        from training.fast import pool as module

        class Results:
            def __init__(self):
                self.looks = 0

            def get(self, block=False, timeout=None):
                self.looks += 1
                raise queue.Empty
        made = pool(2, 4)
        made.results, made.done, made.stats, made.worker_of, made.procs = Results(), {}, [], {}, []
        for _ in range(200):
            made.poll()
        self.assertLess(made.results.looks, 50)            # 200 asks, a handful of looks
        self.assertGreaterEqual(made.results.looks, 1)
        time.sleep(module.POLL_GAP_SECONDS * 3)
        before = made.results.looks
        made.poll()
        self.assertEqual(made.results.looks, before + 1)   # a later ask looks again


class Dropped(unittest.TestCase):
    """A worker keeps a few photos; the one it drops must give its memory back at once."""

    def drop(self, free):
        import gc
        import tempfile
        import types
        import weakref
        from pathlib import Path

        import numpy as np

        from training.fast import pool as module

        class Context:
            pass
        kept = dict(module._W)
        try:
            with tempfile.TemporaryDirectory() as folder:
                paths = []
                for name in 'ab':
                    paths.append(Path(folder) / (name + '.npy'))
                    np.save(paths[-1], np.zeros((4, 4, 3), np.float32))
                module._W.clear()
                module._W.update(sources={}, contexts={}, spec={'cache_sources': 1, 'free_dropped': free})
                module._source('a', paths[0], None)
                context = Context()
                # the cycle the budget wrapper makes: the context holds a render that holds the context
                context.render = types.MethodType(lambda self: self, context)
                alive = weakref.ref(context)
                module._W['contexts']['a'] = context
                del context
                gc.collect()
                gc.disable()                                # nothing but the pool's own code may collect
                try:
                    module._source('b', paths[1], None)     # one photo kept: 'a' is dropped
                    self.assertEqual(list(module._W['sources']), ['b'])
                    self.assertNotIn('a', module._W['contexts'])
                    return alive() is not None
                finally:
                    gc.enable()
        finally:
            module._W.clear()
            module._W.update(kept)

    def test_a_dropped_context_is_freed_at_once(self):
        self.assertFalse(self.drop(free=True))

    def test_without_the_collection_it_stays(self):
        """What a worker did before 26 Nov 2026: the dropped context waits for a collection that rarely comes."""
        self.assertTrue(self.drop(free=False))


if __name__ == '__main__':
    unittest.main()
