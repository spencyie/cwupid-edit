"""Judge inputs: the prompt, its read-out positions, and microbatches of whole pairs (DESIGN.md section 6).

Input order: a fixed system line; "Original photo:" + image; "Edited photo:" + image; the request; and,
when a clause list is supplied, numbered clauses. Both images are the renderer's 512-pixel outputs.

Controls (DESIGN section 5, leak L4/L5), chosen by ``blind``:
  request   the request text is replaced by a constant and no clause list is shown
  images    both images are replaced by a flat grey of the same size
  original  the original is replaced by grey (the judge sees only the edited photo)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .label import h, unit
from .model import ITEM_CLASSES, N_CHANGE

SYSTEM = ('You judge photo edits. You are shown an original photo, an edited version of it, and a request. '
          'Decide how far the edit carries out the request.')
WITHHELD = '(request withheld)'
MAX_PIXELS = 512 * 512           # the renderer's output is 512 px on the long edge: no rescale beyond patch rounding
MIN_PIXELS = 64 * 64
MAX_ITEMS = 16                   # clause lists longer than this are cut (p99 of clauses per request is below it)
GRADE_WEIGHT_CAP = 3.0           # class balancing: no grade counts more than three times the commonest one


def tail_text(example, with_items, blind=None):
    """The text after the two images, and the character offset of the end of each clause line."""
    if blind == 'request':
        return 'Request: ' + WITHHELD, []
    text, ends = 'Request: ' + example['request'], []
    clauses = (example.get('clauses') or [])[:MAX_ITEMS]
    if with_items and clauses:
        text += '\nItems:'
        for index, clause in enumerate(clauses):
            text += '\n%d. %s' % (index + 1, clause)
            ends.append(len(text))
    return text, ends


def messages(tail):
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'Original photo:'}, {'type': 'image'},
                                         {'type': 'text', 'text': 'Edited photo:'}, {'type': 'image'},
                                         {'type': 'text', 'text': tail}]}]


def splice(ids, image_id, counts):
    """Expand each single image placeholder to its token count. Returns (ids, old index -> new index)."""
    out, shift, where = [], [], 0
    for token in ids:
        shift.append(len(out))
        if token == image_id:
            out += [image_id] * counts[where]
            where += 1
        else:
            out.append(token)
    if where != len(counts):
        raise ValueError('expected %d image placeholders, found %d' % (len(counts), where))
    return out, shift


class Prompt:
    """Token ids and read-out positions for one example (workers build one per process)."""

    def __init__(self, pin_dir, max_pixels=MAX_PIXELS):
        from transformers import AutoProcessor
        self.max_pixels = max_pixels
        self.processor = AutoProcessor.from_pretrained(pin_dir, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.image_id = self.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        self.vision_end = self.tokenizer.convert_tokens_to_ids('<|vision_end|>')
        self.merge = self.processor.image_processor.merge_size

    def build(self, example, with_items, blind, counts):
        tail, ends = tail_text(example, with_items, blind)
        text = self.processor.apply_chat_template(messages(tail), tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        start = text.rindex(tail)
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, shift = splice(encoded['input_ids'], self.image_id, counts)
        item_positions = [shift[encoded.char_to_token(start + end - 1)] for end in ends]
        ends_of_images = [shift[i] for i, token in enumerate(encoded['input_ids']) if token == self.vision_end]
        if len(ends_of_images) != 2:
            raise ValueError('expected two image end markers')
        return ids, ends_of_images[1], item_positions

    def images(self, example, root, blind, mirror=False):
        from PIL import Image, ImageOps
        original = Image.open(Path(root) / example['original']).convert('RGB')
        candidate = Image.open(Path(root) / example['image']).convert('RGB')
        if mirror:                # H1 scoring option: both photos flipped left to right, the request unchanged
            original, candidate = ImageOps.mirror(original), ImageOps.mirror(candidate)
        if candidate.size != original.size:
            candidate = candidate.resize(original.size, Image.LANCZOS)
        grey = Image.new('RGB', original.size, (128, 128, 128))
        if blind == 'images':
            original, candidate = grey, grey
        elif blind == 'original':
            original = grey
        out = self.processor.image_processor(images=[original, candidate], min_pixels=MIN_PIXELS,
                                             max_pixels=self.max_pixels, return_tensors='pt')
        grid = out['image_grid_thw'].long()
        counts = [int(t * hh * ww) // (self.merge ** 2) for t, hh, ww in grid.tolist()]
        return out['pixel_values'], grid, counts


# ------------------------------------------------------------------------------------------- examples
def read_examples(path, *, training):
    """Examples of one split. Training keeps what carries supervision; the frozen-judge test's packets
    (group E4) are evaluation only."""
    out = []
    for line in open(path):
        example = json.loads(line)
        if training:
            if any(g.startswith('E4|') for g in example['groups']):
                continue
            informative = example.get('lo') is not None and not (example['lo'] == 1 and example['hi'] == 5)
            labelled_items = any(o in ITEM_CLASSES for o in example.get('clause_outcomes') or [])
            if not (informative or labelled_items):
                continue
        out.append(example)
    return out


def ordinal_bounds(example):
    """(lo, hi) the ordinal loss is trained on, or None. An `order_only` example (an open request's edits,
    DESIGN_V3 5.2) keeps its bounds for the ranking pairs but has no absolute grade target."""
    if example.get('lo') is None or example.get('order_only'):
        return None
    return example['lo'], example['hi']


def ranked(ea, eb):
    """True when ea should outscore eb: both have bounds, ea's lower bound is above eb's upper bound, and they
    share a group (the same request on two edits, or one edit under two rungs)."""
    if ea.get('lo') is None or eb.get('lo') is None or ea['lo'] <= eb['hi']:
        return False
    return bool(set(ea['groups']) & set(eb['groups']))


def bundles(examples, limit):
    """Whole pairs, cut into bundles of at most ``limit`` examples that keep each group together where it fits.

    A pair's examples that belong to a request ladder (DESIGN_V3 section 4; field ``ladder_id``) are cut apart
    from its other examples and ladder by ladder, so the rungs of one ladder meet in one microbatch, where the
    ranking loss pairs them. Neighbouring pieces are joined again while they fit. A pair with no ladder example is
    cut exactly as before."""
    by_pair = {}
    for index, example in enumerate(examples):
        by_pair.setdefault(example['pair_id'], []).append(index)
    out = []
    for pair in sorted(by_pair):
        segments, last = [], object()
        for index in by_pair[pair]:
            tag = examples[index].get('ladder_id') or ''
            if tag != last:
                segments.append([])
                last = tag
            segments[-1].append(index)
        pieces = [segment[start:start + limit] for segment in segments for start in range(0, len(segment), limit)]
        merged = []
        for piece in pieces:
            if merged and len(merged[-1]) + len(piece) <= limit:
                merged[-1] = merged[-1] + piece
            else:
                merged.append(piece)
        out += merged
    return out


def change_statistics(examples):
    """Mean and standard deviation of each 'what changed' number over the training examples."""
    sums, squares, counts = [0.0] * N_CHANGE, [0.0] * N_CHANGE, [0] * N_CHANGE
    for example in examples:
        for i, value in enumerate(example['change']):
            if value is not None:
                sums[i] += value
                squares[i] += value * value
                counts[i] += 1
    mean = [s / max(c, 1) for s, c in zip(sums, counts)]
    std = [max(math.sqrt(max(q / max(c, 1) - m * m, 0.0)), 1e-3) for q, c, m in zip(squares, counts, mean)]
    return {'mean': mean, 'std': std}


def grade_weights(examples):
    counts = {}
    for example in examples:
        if example.get('grade') is not None:
            counts[example['grade']] = counts.get(example['grade'], 0) + 1
    top = max(counts.values()) if counts else 1
    return {grade: min(top / count, GRADE_WEIGHT_CAP) for grade, count in counts.items()}


class Collate:
    """Picklable worker-side collation of one microbatch (a list of example indices)."""

    def __init__(self, examples, root, pin_dir, image_token_id, vision, *, stats, weights, item_rate=0.5,
                 blind=None, training=True, with_items=None, rank_pairs=True, max_pixels=MAX_PIXELS, mirror=False):
        self.max_pixels, self.mirror = max_pixels, mirror
        self.examples, self.root, self.pin_dir = examples, str(root), str(pin_dir)
        self.image_token_id, self.vision = image_token_id, vision
        self.stats, self.weights, self.item_rate, self.blind = stats, weights, item_rate, blind
        self.training, self.with_items, self.rank_pairs = training, with_items, rank_pairs
        self.prompt = None

    def __call__(self, key):
        import torch
        from ..backbone import pad_inputs
        if self.prompt is None:
            self.prompt = Prompt(self.pin_dir, self.max_pixels)
        update, indices = key
        items, rows = [], []
        for index in indices:
            example = self.examples[index]
            show = self.with_items if self.with_items is not None else unit(example['id'], 'items', update) < self.item_rate
            # 'no_items': a request in natural wording has no clause list of its own (the template clauses
            # would give the requirement list away), so it is always shown bare.
            show = bool(show) and self.blind != 'request' and not example.get('no_items')
            pixels, grid, counts = self.prompt.images(example, self.root, self.blind, self.mirror)
            ids, change_at, item_at = self.prompt.build(example, show, self.blind, counts)
            items.append({'input_ids': torch.tensor(ids, dtype=torch.long), 'pixel_values': pixels, 'image_grid_thw': grid})
            rows.append((example, len(ids), change_at, item_at))
        backbone, lengths = pad_inputs(items, image_token_id=self.image_token_id, vision=self.vision)
        offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]])
        n = len(rows)
        batch = {'last': offsets + lengths - 1,
                 'change_at': offsets + torch.tensor([r[2] for r in rows]),
                 'lo': torch.zeros(n), 'hi': torch.zeros(n), 'weight': torch.ones(n),
                 'change_target': torch.zeros(n, N_CHANGE), 'change_mask': torch.zeros(n, N_CHANGE),
                 'similar_target': torch.zeros(n), 'similar_mask': torch.zeros(n)}
        item_at, item_target, item_owner = [], [], []
        for row, (example, _, _, positions) in enumerate(rows):
            if example.get('lo') is not None:
                bounds = ordinal_bounds(example)             # None for an order-only example: no ordinal target
                if bounds is not None:
                    batch['lo'][row], batch['hi'][row] = bounds
                batch['weight'][row] = self.weights.get(example.get('grade'), 1.0) if example.get('grade') is not None else 0.5
            for i, value in enumerate(example['change']):
                if value is not None:
                    batch['change_target'][row, i] = (value - self.stats['mean'][i]) / self.stats['std'][i]
                    batch['change_mask'][row, i] = 1.0
            # The similarity target is trained where the request is the edit's own: the pair's own request, or
            # the base rung of its ladder (DESIGN_V3 6.3).
            if example.get('sim') is not None and example['req_kind'] in ('own', 'L:exact'):
                batch['similar_target'][row] = math.log1p(example['sim'])
                batch['similar_mask'][row] = 1.0
            outcomes = example.get('clause_outcomes') or []
            for i, position in enumerate(positions):
                item_at.append(int(offsets[row]) + position)
                item_owner.append(row)
                outcome = outcomes[i] if i < len(outcomes) else None
                item_target.append(ITEM_CLASSES.index(outcome) if outcome in ITEM_CLASSES else -100)
        batch['item_at'] = torch.tensor(item_at, dtype=torch.long)
        batch['item_target'] = torch.tensor(item_target, dtype=torch.long)
        batch['item_owner'] = torch.tensor(item_owner, dtype=torch.long)
        pairs = []
        if self.rank_pairs:
            for a in range(n):
                for b in range(n):
                    if ranked(rows[a][0], rows[b][0]):
                        pairs.append((a, b))
        batch['pairs'] = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
        return {'update': update, 'backbone': backbone, 'targets': batch, 'ids': [r[0]['id'] for r in rows],
                'tokens': int(lengths.sum())}


def plan(n_bundles, bundle_sizes, *, passes, micro_examples, accumulate, seed, max_updates=None):
    """Ordered microbatch keys (update, [bundle indices]): every pass visits every bundle once, in a hashed
    order; a microbatch packs bundles up to micro_examples examples; an update is ``accumulate`` microbatches."""
    keys, update, micro = [], 0, 0
    for p in range(passes):
        order = sorted(range(n_bundles), key=lambda i: h(seed, 'order', p, i))
        current, size = [], 0
        packed = []
        for index in order:
            if current and size + bundle_sizes[index] > micro_examples:
                packed.append(current)
                current, size = [], 0
            current.append(index)
            size += bundle_sizes[index]
        if current:
            packed.append(current)
        for members in packed:
            if max_updates is not None and update >= max_updates:
                return keys
            keys.append((update, members))
            micro += 1
            if micro % accumulate == 0:
                update += 1
    return keys
