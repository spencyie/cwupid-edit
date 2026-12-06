"""Batch tool: the compliance judge H1b's graded level for (untouched photo, result, request) triples.

Register items judge.model, judge.topup_adopted ("lets keep h1b.", 21 Nov 2026), reward.judge_score; plan of
record sections 8.6 and 9. H1b is Qwen3.5-4B (the editor's base model files, a separate copy in memory) with a
rank-64 adapter on its 248 language linear layers and small numerical heads. Nothing is generated: one forward
pass, and the overall head reads the last token.

This file repeats the scoring that qualified H1b on 21 Nov, ``python -m training.fast.judge.predict --topup-score
--image-edge 256 --batch 32`` (branches codex/topup-*-20261120: judge/predict.py, judge/train.py load_backbone,
forward and predict, judge/topup/qualification.py), without that package, which is not on this branch:

    the base model in bf16 with attn_implementation 'sdpa'; the adapter built on the same 248 layers and loaded
    with every tensor name and shape checked; JUDGE.pt checked against H1b's SHA-256 before it is used;
    triples sorted by request length and scored 32 at a time; z kept at full precision.

    python -B -m training.fast.scorers.judge_score --triples TRIPLES.jsonl --root DIR --out LEVELS.jsonl \
        --judge JUDGE.pt --model-dir assets/qwen3.5-4b --pin-dir assets/qwen3.5-4b

A line of --triples: {"id"?, "untouched": path, "result": path, "request": text}. The judge's own packet names
("original", "image") are read too. One JSON line is written per triple:

    {"id", "ok": true, "level": 1.0 to 5.0, "z": the raw score, "p_above": [P(level > 1), ..., P(level > 4)]}

``level`` is the head's graded level, 1 + the sum of p_above. The levels were never calibrated
(judge.level_numbers): H1b was qualified on which of two results it ranks higher, which is z's order.
A restart skips triples already scored. ``OUT.meta.json`` records the judge file, speed and peak GPU memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from . import judge_inputs

# judge/topup/qualification.py H1B_SHA256 and judge/topup/launch.py H1B_BYTES: /data/cjudge/runs4/H1b/JUDGE.pt.
H1B_SHA256 = '723633e757a83bd6e710898f3d91509c00d9d85591ec565da24fe8f7c18c5427'
H1B_BYTES = 291_504_705
LORA_RANK = 64                    # judge/predict.py load_judge: "H1b and its top-up use the same complete rank-64 adapter"
LANGUAGE_LINEARS = 248            # judge/train.py load_backbone: "expected the 248 language linear layers"
# open_items/policy_backend_v1/router.py line 21 (_LANGUAGE), the editor's own list of language linear layers.
LANGUAGE = re.compile(r'^model(?:\.language_model)?\.layers\.\d+\.(?:self_attn|linear_attn|mlp)\.[a-z0-9_]+$')
QUALIFYING_BATCH = 32             # judge/topup/gpu_stage.py and launch.py: --batch 32


# --------------------------------------------------------------------------- loading

def load_state(path: Path, expect_sha256: Optional[str] = H1B_SHA256) -> tuple:
    """(saved judge, its SHA-256), hashed and read from the same open file (qualification.load_scoring_state).
    Refuses a file that is not H1b unless ``expect_sha256`` is None."""
    import torch
    with Path(path).open('rb') as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
        digest = digest.hexdigest()
        if expect_sha256 is not None and digest != expect_sha256:
            raise ValueError('%s hashes to %s..., not H1b (%s...)' % (path, digest[:12], expect_sha256[:12]))
        handle.seek(0)
        return torch.load(handle, map_location='cpu', weights_only=True), digest


def load_backbone(model_dir: Path, *, device: str, fla_path: Optional[Path] = None, rank: int = LORA_RANK):
    """(model with the judge's adapter, the inner Qwen3_5Model that backbone_taps runs, FLA layers bound).
    judge/train.py load_backbone with adaptation 'lora'."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Qwen3_5ForConditionalGeneration
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map=device, local_files_only=True,
        attn_implementation='sdpa').eval().requires_grad_(False)
    targets = sorted(name for name, module in model.named_modules()
                     if isinstance(module, torch.nn.Linear) and LANGUAGE.fullmatch(name))
    if len(targets) != LANGUAGE_LINEARS:
        raise RuntimeError('expected the %d language linear layers, found %d' % (LANGUAGE_LINEARS, len(targets)))
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=targets,
                                             task_type=TaskType.CAUSAL_LM), adapter_name='judge')
    model.to(dtype=torch.bfloat16).eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_('.lora_' in name)
    qwen = model.get_base_model().model
    bound = 0
    if fla_path:
        sys.path.append(str(fla_path))                       # only now: nothing above may see FLA
        from ..backbone import bind_fla
        bound = bind_fla(qwen)
    return model, qwen, bound


def verify_tensors(model, heads, state) -> dict:
    """Every adapter tensor and every head tensor is in the saved judge under the same name and shape, and
    nothing else is (qualification.verify_tensors). Raises otherwise."""
    def match(wanted, saved, name):
        if not wanted or wanted.keys() != saved.keys():
            raise ValueError('%s tensor names differ: missing=%s, unexpected=%s' % (
                name, sorted(wanted.keys() - saved.keys())[:3], sorted(saved.keys() - wanted.keys())[:3]))
        for key, parameter in wanted.items():
            if parameter.shape != saved[key].shape:
                raise ValueError('%s shape mismatch for %s: %s vs %s' % (name, key, parameter.shape, saved[key].shape))
    wanted = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    match(wanted, state['backbone'], 'backbone')
    head_state = heads.state_dict()
    match(head_state, state['heads'], 'heads')
    return {'backbone_tensors': len(wanted), 'head_tensors': len(head_state), 'verified_load': True}


def to_device(value, device):
    """judge/train.py to_device: '_host' entries stay on the host (training/fast/backbone.py)."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: v if k.endswith('_host') else to_device(v, device) for k, v in value.items()}
    return value


def last_positions(lengths):
    """Where each row's last token sits among the valid tokens of a padded batch, rows in order
    (judge/data.py Collate: ``offsets + lengths - 1``)."""
    import torch
    lengths = torch.as_tensor(lengths, dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]])
    return offsets + lengths - 1


class LastHidden:
    """The base model's last-layer hidden state at each row's last token. judge/train.py forward."""

    def __init__(self, qwen, device: str, *, backbone_taps: Optional[Callable] = None):
        if backbone_taps is None:
            from ..backbone import backbone_taps
        self.qwen, self.device, self._taps = qwen, device, backbone_taps

    def __call__(self, batch: Mapping, lengths):
        import torch
        last = last_positions(lengths)
        batch = to_device(dict(batch), self.device)
        batch['pixel_values'] = batch['pixel_values'].to(torch.bfloat16)
        with torch.no_grad():
            hidden = self._taps(self.qwen, batch, [-1])[0]
            return hidden.index_select(0, last.to(hidden.device))


class Collate:
    """Builds one padded batch from rows of (untouched, result, request). Picklable, so loader workers can run
    it: each worker opens its own processor, as judge/data.py Collate does.

    A row is paths under ``root`` or already opened PIL images. A row that cannot be built (a file missing, an
    image that does not open) is reported in ``errors`` and left out; the others are scored.
    """

    def __init__(self, rows: Sequence[Mapping], *, pin_dir=None, root=None, image_token_id=None, vision=None,
                 max_pixels: int = judge_inputs.IMAGE_EDGE ** 2, prompt: Optional[judge_inputs.Prompt] = None,
                 pad_inputs: Optional[Callable] = None):
        self.rows, self.pin_dir, self.root = rows, (str(pin_dir) if pin_dir else None), (str(root) if root else None)
        self.image_token_id, self.vision, self.max_pixels = image_token_id, vision, max_pixels
        self.prompt, self._pad = prompt, pad_inputs

    def _image(self, value):
        if isinstance(value, (str, Path)):
            return judge_inputs.open_unmanaged(Path(self.root) / value if self.root else value)
        return value

    def __call__(self, indices: Sequence[int]) -> dict:
        if self.prompt is None:
            self.prompt = judge_inputs.Prompt.from_pin(self.pin_dir, self.max_pixels)
        if self._pad is None:
            from ..backbone import pad_inputs
            self._pad = pad_inputs
        items, kept, errors = [], [], {}
        for index in indices:
            row = self.rows[index]
            try:
                items.append(self.prompt.item(self._image(row['untouched']), self._image(row['result']), row['request']))
                kept.append(index)
            except Exception as error:      # noqa: BLE001  reported for this row; the rest of the batch is scored
                errors[index] = (type(error).__name__ + ': ' + str(error))[:300]
        out = {'indices': kept, 'errors': errors, 'backbone': None, 'lengths': None, 'tokens': 0}
        if items:
            out['backbone'], out['lengths'] = self._pad(items, image_token_id=self.image_token_id, vision=self.vision)
            out['tokens'] = int(out['lengths'].sum())
        return out


# --------------------------------------------------------------------------- the scorer

class JudgeScorer:
    """H1b behind one call. ``hidden(batch, lengths)`` gives the last-token hidden states: the real LastHidden,
    or a stand-in in the CPU tests. ``collate`` builds a batch from rows: a Collate, or a stand-in."""

    def __init__(self, hidden: Callable, heads: Any, make_collate: Callable, *, info: Optional[Mapping] = None,
                 collate_prepared: Optional[Callable] = None):
        # make_collate(rows, root, in_process) -> a callable that turns a list of row indices into a batch.
        # collate_prepared(rows) -> (batch, lengths) for rows whose photos went through the image processor
        # already ({'pixel_values', 'grid', 'request'}; start_prepared).
        self._hidden, self.heads, self._make_collate = hidden, heads, make_collate
        self._collate_prepared = collate_prepared
        self.info = dict(info or {})

    @classmethod
    def load(cls, *, judge: Path, model_dir: Path, pin_dir: Path, device: str = 'cuda:0',
             fla_path: Optional[Path] = None, image_edge: int = judge_inputs.IMAGE_EDGE,
             expect_sha256: Optional[str] = H1B_SHA256) -> 'JudgeScorer':
        import torch
        from .judge_model import Heads
        state, digest = load_state(judge, expect_sha256)
        model, qwen, bound = load_backbone(model_dir, device=device, fla_path=fla_path)
        config = model.get_base_model().config
        heads = Heads(hidden=config.text_config.hidden_size).to(device)
        loaded = verify_tensors(model, heads, state)
        named = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in state['backbone'].items():
                named[name].copy_(value.to(named[name].device, named[name].dtype))
        heads.load_state_dict(state['heads'])
        heads.eval()
        vision = {'spatial_merge_size': config.vision_config.spatial_merge_size,
                  'num_grid_per_side': int(config.vision_config.num_position_embeddings ** .5)}
        image_token_id, max_pixels = config.image_token_id, image_edge ** 2

        own = {}

        def make_collate(rows, root, in_process):
            # In this process one processor is opened once and kept; a loader worker opens its own.
            if in_process and 'prompt' not in own:
                own['prompt'] = judge_inputs.Prompt.from_pin(pin_dir, max_pixels)
            return Collate(rows, pin_dir=pin_dir, root=root, image_token_id=image_token_id, vision=vision,
                           max_pixels=max_pixels, prompt=own['prompt'] if in_process else None)
        def collate_prepared(rows):
            # The lines of Collate.__call__ after the photos have been through the image processor.
            if 'prompt' not in own:
                own['prompt'] = judge_inputs.Prompt.from_pin(pin_dir, max_pixels)
            from ..backbone import pad_inputs
            items = [own['prompt'].item_prepared(row['pixel_values'], row['grid'], row['request']) for row in rows]
            return pad_inputs(items, image_token_id=image_token_id, vision=vision)
        info = dict(loaded, judge=str(judge), judge_sha256=digest, is_h1b=digest == H1B_SHA256,
                    image_edge=image_edge, model_dir=str(model_dir), pin_dir=str(pin_dir), device=device,
                    dtype='bfloat16', attention='sdpa', fla_layers_bound=bound, torch=torch.__version__,
                    cuts=[float(v) for v in heads.cuts().detach().cpu().tolist()])
        if device.startswith('cuda'):
            info['gpu'] = torch.cuda.get_device_name(device)
        return cls(LastHidden(qwen, device), heads, make_collate, info=info, collate_prepared=collate_prepared)

    def _score_batch(self, packed: Mapping) -> dict:
        """{row index: record} for one collated batch: scored rows and rows that could not be built."""
        import torch
        from .judge_model import records
        out = {index: {'ok': False, 'error': reason} for index, reason in packed['errors'].items()}
        if packed['indices']:
            with torch.no_grad():
                scored = records(self.heads(self._hidden(packed['backbone'], packed['lengths'])))
            for index, record in zip(packed['indices'], scored):
                out[index] = dict(record, ok=True)
        return out

    def score_rows(self, rows: Sequence[Mapping], *, root=None, batch: int = QUALIFYING_BATCH, workers: int = 0):
        """Yields (row index, record) for every row: {'ok': True, 'level', 'z', 'p_above'} or {'ok': False,
        'error'}. Rows are scored in order of request length, ``batch`` at a time (judge/predict.py)."""
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]['request']))
        chunks = [order[i:i + batch] for i in range(0, len(order), batch)]
        collate = self._make_collate(rows, root, not workers)
        if workers:
            from torch.utils.data import DataLoader
            batches = DataLoader(chunks, batch_size=None, num_workers=workers, prefetch_factor=4, collate_fn=collate,
                                 pin_memory=str(self.info.get('device', '')).startswith('cuda'))
        else:
            batches = (collate(chunk) for chunk in chunks)
        for packed in batches:
            scored = self._score_batch(packed)
            for index in sorted(scored):
                yield index, scored[index]

    def start_prepared(self, rows: Sequence[Mapping], *, batch: int = QUALIFYING_BATCH):
        """Queue the judge on rows whose photos went through the image processor already (prepared.py, in the
        render workers): {'pixel_values', 'grid', 'request'}. Returns a pending.Ticket: ``result()`` is the
        graded level of each row, in the order given.

        The batches are the ones ``grade_many`` makes when the trainer hands it the same rows: ``batch``
        consecutive rows at a time, each batch in order of request length. The card's work is that of
        ``_score_batch``, minus its wait for the answer."""
        import torch
        from .pending import Done, Pending, Ticket
        if self._collate_prepared is None:
            raise RuntimeError('this judge was not loaded with a collate for prepared rows')
        if not len(rows):
            return Done([])
        orders, parts = [], []
        for start in range(0, len(rows), batch):
            order = sorted(range(start, min(len(rows), start + batch)), key=lambda i: len(rows[i]['request']))
            packed, lengths = self._collate_prepared([rows[i] for i in order])
            with torch.no_grad():
                out = self.heads(self._hidden(packed, lengths))
            orders.append(order)
            parts.append(Pending(out['grade'].float()))
        count = len(rows)

        def finish(arrays):
            levels = [None] * count
            for order, grades in zip(orders, arrays):
                for index, level in zip(order, grades.tolist()):
                    levels[index] = level
            return levels
        return Ticket(parts, finish)

    def grade(self, untouched, result, request: str) -> Optional[float]:
        """The graded level, 1 to 5, of one result. Photos are PIL images (or paths), in the encoding the
        judge was trained on: the render as rendered, not converted to sRGB."""
        (_, record), = self.score_rows([{'untouched': untouched, 'result': result, 'request': request}], batch=1)
        if not record['ok']:
            raise RuntimeError('the judge could not score this result: ' + record['error'])
        return record['level']

    def grade_many(self, triples: Sequence[tuple], *, batch: int = QUALIFYING_BATCH) -> list:
        """Levels for many (untouched, result, request) in one or a few forward passes, in the order given."""
        rows = [{'untouched': u, 'result': r, 'request': q} for u, r, q in triples]
        levels = [None] * len(rows)
        for index, record in self.score_rows(rows, batch=batch):
            if not record['ok']:
                raise RuntimeError('the judge could not score result %d: %s' % (index, record['error']))
            levels[index] = record['level']
        return levels


# --------------------------------------------------------------------------- the batch tool

def read_triples(path: Path) -> list:
    """[{id, untouched, result, request}] from a JSON-lines file. Ids default to the line's place in the file."""
    out = []
    for number, line in enumerate(open(path)):
        if not line.strip():
            continue
        row = json.loads(line)
        untouched, result = row.get('untouched', row.get('original')), row.get('result', row.get('image'))
        if untouched is None or result is None or not isinstance(row.get('request'), str):
            raise ValueError('%s line %d needs "untouched", "result" and a "request" text' % (path, number + 1))
        out.append({'id': str(row.get('id', len(out))), 'untouched': untouched, 'result': result,
                    'request': row['request']})
    if len({row['id'] for row in out}) != len(out):
        raise ValueError('%s has two triples with the same id' % path)
    return out


def already_scored(path: Path) -> set:
    done = set()
    if Path(path).exists():
        for line in open(path):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('ok'):
                done.add(row['id'])
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--triples', type=Path, required=True)
    ap.add_argument('--root', type=Path, default=None, help='folder that relative image paths are under '
                    '(default: the folder of --triples)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--judge', type=Path, required=True, help="H1b's JUDGE.pt (291,504,705 bytes)")
    ap.add_argument('--model-dir', type=Path, required=True, help='the Qwen3.5-4B base model')
    ap.add_argument('--pin-dir', type=Path, required=True, help="the base model's processor files")
    ap.add_argument('--fla-path', type=Path, default=None, help='flash-linear-attention, as the qualifying run '
                    'used (/opt/fla on the image); without it Transformers\' own kernel runs')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch', type=int, default=QUALIFYING_BATCH)
    ap.add_argument('--workers', type=int, default=7, help='loader processes that read and prepare the photos')
    ap.add_argument('--image-edge', type=int, default=judge_inputs.IMAGE_EDGE)
    ap.add_argument('--unqualified', action='store_true',
                    help='allow a judge file that is not H1b, or a photo size H1b was not qualified at')
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args(argv)
    if a.image_edge != judge_inputs.IMAGE_EDGE and not a.unqualified:
        ap.error('H1b was trained and qualified at --image-edge %d (pass --unqualified to override)' % judge_inputs.IMAGE_EDGE)
    rows = read_triples(a.triples)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = already_scored(a.out)
    todo = [row for row in rows if row['id'] not in done]
    if a.limit:
        todo = todo[:a.limit]
    scorer = JudgeScorer.load(judge=a.judge, model_dir=a.model_dir, pin_dir=a.pin_dir, device=a.device,
                              fla_path=a.fla_path, image_edge=a.image_edge,
                              expect_sha256=None if a.unqualified else H1B_SHA256)
    meta = dict(scorer.info, schema='judge-score/1', triples=len(rows), already_done=len(done), todo=len(todo),
                batch=a.batch, workers=a.workers,
                qualified_conditions=bool(scorer.info['is_h1b'] and a.image_edge == judge_inputs.IMAGE_EDGE))
    print(json.dumps(meta), flush=True)
    import torch
    cuda = a.device.startswith('cuda')
    if cuda:
        torch.cuda.reset_peak_memory_stats(a.device)
    started, counts = time.perf_counter(), {'ok': 0, 'failed': 0}
    root = a.root or a.triples.resolve().parent
    with open(a.out, 'a') as handle:
        for number, (index, record) in enumerate(scorer.score_rows(todo, root=root, batch=a.batch, workers=a.workers), 1):
            counts['ok' if record['ok'] else 'failed'] += 1
            handle.write(json.dumps(dict({'id': todo[index]['id']}, **record), allow_nan=False) + '\n')
            if number % 1024 == 0:
                handle.flush()
                print(json.dumps({'done': number, 'failed': counts['failed'],
                                  'seconds': round(time.perf_counter() - started, 1)}), flush=True)
    if cuda:
        torch.cuda.synchronize(a.device)
        meta['peak_gib'] = round(torch.cuda.max_memory_allocated(a.device) / 2 ** 30, 2)
        meta['reserved_gib'] = round(torch.cuda.max_memory_reserved(a.device) / 2 ** 30, 2)
    seconds = time.perf_counter() - started
    meta.update(scored=counts['ok'], failed=counts['failed'], seconds=round(seconds, 1),
                triples_per_second=round(len(todo) / max(seconds, 1e-9), 2))
    Path(str(a.out) + '.meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(json.dumps({k: meta.get(k) for k in ('scored', 'failed', 'seconds', 'triples_per_second', 'peak_gib',
                                               'reserved_gib')}), flush=True)
    return 1 if counts['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
