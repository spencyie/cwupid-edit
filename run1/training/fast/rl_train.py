"""Fast G4 RL updates on the GPU box: batched rollouts, render pool, learning pass.

One update = 32 photo groups x 4 sampled roots (+ one repair per failed root):

  rollout   actor backbone once per photo (no grad); lean engine rounds over
            all rollouts, one decoder pass + one host copy per round; rasters
            and final render/validation in the RenderPool
  learning  frozen-reference whole log-probs (no grad), then actor passes with
            grad per microbatch of groups (one backbone pass per photo, shared
            sibling S rows), G4 LOO root loss + repair semigradient, one step

Reports wall time per update, its phases, and GPU-busy fraction from a
CUDA-only profiler window (as train.py). ``--parity N`` replays N sampled
traces through the ORIGINAL run_joint_editor on the same taps (bf16 decoder
and a float64 copy) and compares whole-trace log-probs with the fast path.

  python -m training.fast.rl_train --records DIR --manifest M.jsonl.gz \
      --sources DIR --config prepared/SFT.json --model-dir model --pin-dir pin \
      --open-items OPEN_ITEMS --fla-path /opt/fla --out run

The adopted RL pilot (proposal of 25 Nov 2026) adds, all off by default (README, "RL pilot
preparation"): --request-visits / --visit-kinds (each record's own request from the RL visit
files), --shuffle-seed (seeded visit order), --init-policy on a narrowed copy written by
training.fast.narrow with --beta-by-width, --fixed-requests, --width-monitor / --width-alarm,
and per-update edit statistics. The reward is the placeholder; search REWARD HOOK POINT.
"""
from __future__ import annotations

import argparse
import collections
import copy
import gzip
import json
import math
import pickle
import sys
import threading
import time
from pathlib import Path

INITIAL_SEMANTICS = 'complete program from immutable original; no inherited controls or masks'


def placeholder_request_text(request):
    """The text of RL's placeholder request (config['request']) for the editor's initial turn.

    Owner, 22 Nov 2026 Pacific: the editor sees the photo and the request text only, and RL builds
    exactly the input SFT trains on (plan of record CURRENT_PLAN_LABELS_AND_REWARD.md, version
    2026-11-23.52, section A8; register editor.input_request_only, editor.rl_input_matches_sft).
    Only {'text': <non-empty str>} is accepted, the per-pair shape retokenize stores. The mechanical
    diagnostic placeholder ({'mechanical': 'timing ...'}) has no request text, and which text RL
    sends while it runs on a placeholder has no owner decision behind it, so it is refused rather
    than converted.
    """
    if not (isinstance(request, dict) and set(request) == {'text'} and isinstance(request['text'], str)
            and request['text'].strip()):
        keys = sorted(request) if isinstance(request, dict) else type(request).__name__
        raise ValueError('the request-only editor input needs config["request"] = {"text": <request text>}; '
                         'found %s. The RL placeholder text is the owner\'s decision (editor.input_request_only)'
                         % (keys,))
    return request['text']


def _resolve(value, base):
    path = Path(value)
    return path if path.is_absolute() else base / path


def pool_spec(config_path, open_items, repo):
    config = json.loads(Path(config_path).read_text())
    base = Path(config_path).parent
    resources_path = _resolve(config['resource_controls'], base)
    resources = json.loads(resources_path.read_text())
    return {'open_items': str(open_items), 'repo': str(repo), 'tool_contract': str(_resolve(config['tool_contract'], base)),
            'look_directory': str(_resolve(resources['look_directory'], resources_path.parent)),
            'census_paths': [str(_resolve(p, resources_path.parent)) for p in resources['census_paths']],
            'native_config': str(_resolve(config['native_config'], base)),
            'native_models': str(_resolve(config['native_models'], base)),
            'native_colour_models': str(_resolve(config['native_colour_models'], base))}


class RecordStore:
    """The pool's compiled records, read from disk on demand.

    A corpus pass visits every pair once, so the trainer never holds the pool:
    a record is unpickled when a photo's backbone inputs are built and the most
    recent ``keep`` stay cached. ``rows[i]`` (the manifest row of record i) is
    checked against the record's pair_id when it is first read.
    """

    def __init__(self, files, rows=None, *, keep=512):
        self.files, self.rows, self.keep = list(files), rows, keep
        self.cache = collections.OrderedDict()
        self.lock = threading.Lock()
        self.loads = 0

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with self.lock:
            record = self.cache.get(index)
            if record is not None:
                self.cache.move_to_end(index)
                return record
        record = pickle.loads(Path(self.files[index]).read_bytes())
        if self.rows is not None and record.get('pair_id') != self.rows[index]['pair_id']:
            raise ValueError('record %s is not manifest row %d (pair %r != %r): records and manifest rows must be '
                             'in the same order' % (self.files[index], index, record.get('pair_id'),
                                                    self.rows[index]['pair_id']))
        with self.lock:
            self.loads += 1
            self.cache[index] = record
            while len(self.cache) > self.keep:
                self.cache.popitem(last=False)
        return record


def manifest_rows(manifests, *, identity=False):
    """The manifests' rows in order, reduced to what the trainer reads (a
    252,876-row manifest with its programs and labels would not fit in memory).
    identity=True (--request-visits) also keeps the other identity fields a row has, so a
    record is bound to its visit on every field both sides carry (visits.bind_rows)."""
    extra = ('family_id', 'final_sha256', 'source_record_sha256') if identity else ()
    rows = []
    for m in manifests:
        with gzip.open(m, 'rb') as lines:
            for line in lines:
                row = json.loads(line)
                kept = {'pair_id': row['pair_id'], 'before_sha256': row['before_sha256']}
                kept.update({k: row[k] for k in extra if row.get(k) is not None})
                rows.append(kept)
    return rows


def align_rows(files, rows):
    """Manifest row of every record file. Record files in manifest order (the
    capture's numbering) need no read; otherwise each record is opened once for
    its pair_id (small pools only)."""
    if len(files) == len(rows):
        return rows
    by_pair = {row['pair_id']: row for row in rows}
    return [by_pair[pickle.loads(Path(f).read_bytes())['pair_id']] for f in files]


class Photos:
    """Backbone inputs per photo: root context and the two repair contexts.

    The root (the editor's initial turn) is the photo and the request text only, built by SFT's own
    retokenize.rewrite_request(..., request_only=True) from the record's image run and the request
    text. The record's captured ids give only the image-token count. Repair contexts are unchanged:
    the compact context's system turn and JSON body (their input is an open owner question, plan of
    record section A8).

    Where the request text comes from, in this order:
      visits       (``use_visits``; rl_train --request-visits) each record's own visit from the RL
                   visit files, in the format of the SFT visit files (visits.bind_rows). This is what
                   a learning run uses (adopted proposal of 25 Nov 2026, section 3).
      request_map  {pair_id: text}: the preview's per-pair requests (--request-map), and the requests
                   of the fixed record sets, whose pairs are not RL visits (--fixed-requests)
      config       the one placeholder request of config['request'] (placeholder_request_text)
    """

    ROOT_CACHE = 8192            # per-pair request texts: token arrays kept for this many (count, text) keys

    def __init__(self, records, meta, pin_dir, image_token_id, *, config_path=None, repairs=None, request_map=None):
        self.records, self.meta, self.pin_dir, self.image_token_id = records, meta, pin_dir, image_token_id
        self.items = {}
        self.processor = None
        self.context = None
        self.config_path = config_path
        self.repairs = repairs or {}     # pair_id -> repair_contexts row (REPAIRS.pkl)
        self.prompt = None               # retokenize.Prompt (pinned processor) of the request-only root
        self._request_text = None
        # pair_id -> that pair's own request text, instead of the one config request for every photo
        # (the preview's --request-map; --fixed-requests for replay and probe edits)
        self.request_map = request_map
        self.visits = None               # visits.bind_rows binding (use_visits)
        self._roots = collections.OrderedDict()      # (image tokens, dtypes, text) -> request-only root token arrays
        self._roots_lock = threading.Lock()

    def use_visits(self, binding):
        """Take every record's request from its RL visit (visits.bind_rows). Every request text of
        the run is checked now for chat-marker strings, which the tokenizer would read as markup
        (SFT checks its visits the same way before training starts)."""
        if self.request_map is not None:
            raise ValueError('the pool\'s requests come from the visit files or from a request map, not both')
        prompt = self.root_prompt()
        for entry in binding['by_pair'].values():
            prompt.check_plain(entry['request'])
        self.visits = binding

    def visit(self, record):
        """The visit entry of a record of the run ({'request', 'role', 'wording_style', ...}). A
        record whose own source identity (records captured with it) disagrees with its visit on any
        field both carry is refused; so is a record left out of the run."""
        from .visits import RL_IDENTITY
        pid = record.get('pair_id')
        entry = self.visits['by_pair'].get(pid)
        if entry is None:
            if pid in self.visits['left_out']:
                raise ValueError('pair %r was left out of this run by --visit-kinds; it has no request here' % (pid,))
            raise ValueError('no accepted visit for pair %r' % (pid,))
        own, bound = record.get('source_identity'), self.visits['pairs'][pid]
        if isinstance(own, dict):
            bad = [k for k in RL_IDENTITY if k in own and k in bound and own[k] != bound[k]]
            if bad:
                raise ValueError('record for %r disagrees with its visit on %s' % (pid, ', '.join(bad)))
        return entry

    def request_text(self, record=None):
        """The request text of the editor's initial turn: the record's visit, or its entry in the
        request map (a pair missing from the map is an error), or config['request']
        (placeholder_request_text)."""
        if self.visits is not None:
            return None if record is None else self.visit(record)['request']
        if self.request_map is not None and record is not None:
            text = self.request_map.get(record.get('pair_id'))
            if not (isinstance(text, str) and text.strip()):
                raise ValueError('the request map has no request for pair %r' % record.get('pair_id'))
            return text
        if self.request_map is not None:
            return None
        if self.config_path is None:
            raise ValueError('no request source: these records need --request-visits, a request map '
                             '(--request-map; --fixed-requests for replay, probe and injected edits) or a '
                             'config["request"] = {"text": ...} (the request-only editor input)')
        if self._request_text is None:
            self._request_text = placeholder_request_text(json.loads(Path(self.config_path).read_text())['request'])
        return self._request_text

    def editor_input(self):
        """What the editor's initial turn contains, for the run report."""
        from .retokenize import REQUEST_ONLY
        if self.visits is not None:
            text = 'per visit, from --request-visits (%d visits)' % len(self.visits['by_pair'])
        elif self.request_map is not None:
            text = 'per pair, from a request map (%d pairs)' % len(self.request_map)
        else:
            text = self.request_text()
        return {'prompt_format': REQUEST_ONLY, 'request_text': text,
                'repair_contexts': 'policy_context_compact_v1 system turn + JSON body (unchanged; owner question)'}

    def root_prompt(self):
        if self.prompt is None:
            from .retokenize import Prompt
            prompt = Prompt(self.pin_dir)
            if self.image_token_id is not None and prompt.image_id != self.image_token_id:
                raise ValueError('pinned tokenizer image token %d != model image token %d'
                                 % (prompt.image_id, self.image_token_id))
            self.prompt = prompt
            if self.processor is None:
                self.processor = prompt.processor
        return self.prompt

    def root_tokens(self, record):
        """The record's editor initial-turn token arrays (input_ids and, if the record has them,
        mm_token_type_ids) in the record's dtypes: byte-identical to SFT's request-only rewrite of
        the same record with the same request text."""
        from .retokenize import image_count, rewrite_request
        prompt = self.root_prompt()
        text = self.request_text(record)
        stored = record['input_ids']
        has_mm = 'mm_token_type_ids' in record
        per_pair = self.request_map is not None or self.visits is not None
        key = (image_count(stored.tolist(), prompt.image_id), stored.dtype.str,
               record['mm_token_type_ids'].dtype.str if has_mm else None, text if per_pair else None)
        with self._roots_lock:
            out = self._roots.get(key)
            if out is None:
                fields = {'input_ids': stored}
                if has_mm:
                    fields['mm_token_type_ids'] = record['mm_token_type_ids']
                rewrite_request(fields, prompt, None, text, None, request_only=True)
                out = self._roots[key] = {k: fields[k] for k in ('input_ids', 'mm_token_type_ids') if k in fields}
                while per_pair and len(self._roots) > self.ROOT_CACHE:
                    self._roots.popitem(last=False)          # a whole-pool run never holds every pair's tokens
        return out

    def _view(self, record):
        import cv2
        import numpy as np
        from PIL import Image
        bgr = cv2.imdecode(np.frombuffer(record['view_png'], np.uint8), cv2.IMREAD_COLOR)
        return Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))

    def item(self, index, kind='root'):
        key = (index, kind)
        if key in self.items:
            return self.items[key]
        import torch
        record = self.records[index]
        if kind == 'root':
            root = self.root_tokens(record)      # photo + request text only (owner, 22 Nov; section A8)
            if self.processor is None:
                from transformers import AutoProcessor
                self.processor = AutoProcessor.from_pretrained(self.pin_dir, local_files_only=True)
            out = self.processor.image_processor(images=[self._view(record)], min_pixels=self.meta['min_pixels'],
                                                 max_pixels=self.meta['max_pixels'], return_tensors='pt')
            item = {'input_ids': torch.from_numpy(root['input_ids'].astype('int64')),
                    'pixel_values': out['pixel_values'], 'image_grid_thw': out['image_grid_thw'].long()}
            if 'mm_token_type_ids' in root:
                item['mm_token_type_ids'] = torch.from_numpy(root['mm_token_type_ids'].astype('int32'))
        elif record.get('pair_id') in self.repairs:
            # precomputed repair context: same pixel tensor as the root, own tokens
            row = self.repairs[record['pair_id']]
            tokens = row['repairs'][kind]
            if not (row['root_tokens_equal'] and row['root_pixels_equal'] and tokens['pixels_equal_root']):
                raise ValueError('precomputed repair context does not match the captured root context')
            root = self.item(index)
            item = {'input_ids': torch.from_numpy(tokens['input_ids'].astype('int64')),
                    'pixel_values': root['pixel_values'],
                    'image_grid_thw': torch.from_numpy(tokens['image_grid_thw'].astype('int64')).reshape(-1, 3)}
            if 'mm_token_type_ids' in tokens:
                item['mm_token_type_ids'] = torch.from_numpy(tokens['mm_token_type_ids'].astype('int32'))
        else:
            item = self._repair_item(record, kind)
        self.items[key] = item
        return item

    def tokens(self, index, kind='root'):
        """Token count of a context without building its pixel tensor when the
        record (and the precomputed repair contexts) already say it."""
        if (index, kind) in self.items:
            return int(self.items[(index, kind)]['input_ids'].shape[0])
        record = self.records[index]
        if kind == 'root':
            return int(len(self.root_tokens(record)['input_ids']))
        if record.get('pair_id') in self.repairs:
            return int(len(self.repairs[record['pair_id']]['repairs'][kind]['input_ids']))
        return int(self._repair_item(record, kind)['input_ids'].shape[0])

    def forget(self, keep=()):
        """Drop cached backbone inputs of every photo not in ``keep``."""
        keep = set(keep)
        for key in list(self.items):          # a prefetch thread may be adding items meanwhile
            if key[0] not in keep:
                self.items.pop(key, None)

    def _context_owner(self):
        if self.context is None:
            from policy_context_compact_v1 import CompactQwen35Context
            config = json.loads(Path(self.config_path).read_text())
            base = Path(self.config_path).parent
            cc = json.loads(_resolve(config['context_config'], base).read_text())
            self.context = CompactQwen35Context(
                _resolve(config['pin_dir'], base), config['pin_receipt_sha256'], state_limits=cc['context_state_limits'],
                role_prompts=dict(config['role_prompts']), context_limit=4096, min_pixels=config['min_pixels'],
                max_pixels=config['max_pixels'], assessor_generation_tokens=4)
            self.request = dict(config['request'])
        return self.context

    def context_tokens(self, record, body):
        import numpy as np
        context = self._context_owner()
        view = np.asarray(self._view(record))
        _, batch, *_ = context._actual_view(body, [view], [{'role': 'immutable_original'}], 'editor')
        return batch

    def _repair_item(self, record, reason):
        import torch
        self._context_owner()
        body = {'request': copy.deepcopy(self.request), 'execution_semantics': INITIAL_SEMANTICS,
                'policy_invalid_initial': {'stage': 'sampled_trace', 'reason': reason}}
        batch = self.context_tokens(record, body)
        item = {'input_ids': batch['input_ids'][0].long(), 'pixel_values': batch['pixel_values'],
                'image_grid_thw': batch['image_grid_thw'].long()}
        if 'mm_token_type_ids' in batch:
            item['mm_token_type_ids'] = batch['mm_token_type_ids'][0].int()
        return item

    def check_root_context(self, index):
        """The initial body through the context's own view builder reproduces
        the captured record tokens (validates the repair-context route).

        This compares against the record's CAPTURED ids (system turn + JSON body), which the
        repair contexts still use; the root the editor now sees is the request-only rewrite
        (root_tokens), which this does not check."""
        import numpy as np
        self._context_owner()
        record = self.records[index]
        batch = self.context_tokens(record, {'request': copy.deepcopy(self.request),
                                             'execution_semantics': INITIAL_SEMANTICS})
        return bool(np.array_equal(batch['input_ids'][0].numpy(), record['input_ids']))


def cpu_times():
    """(busy, total) jiffies over all cores from /proc/stat; None off Linux."""
    try:
        fields = [int(v) for v in Path('/proc/stat').read_text().split('\n', 1)[0].split()[1:]]
    except (OSError, ValueError):
        return None
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
    return sum(fields) - idle, sum(fields)


def cpu_fraction(a, b):
    if a is None or b is None or b[1] == a[1]:
        return None
    return (b[0] - a[0]) / (b[1] - a[1])


def taps_for(model, items, taps, *, device, chunk, image_token_id):
    """Backbone taps for backbone items, chunked; returns list per tap [sum T, W]."""
    import torch
    from .backbone import backbone_taps, pad_inputs
    from .decoder import to_device
    parts = [[] for _ in taps]
    for start in range(0, len(items), chunk):
        batch, _ = pad_inputs(items[start:start + chunk], image_token_id=image_token_id)
        hidden = backbone_taps(model, to_device(batch, device), taps)
        for i, h in enumerate(hidden):
            parts[i].append(h)
    return [torch.cat(p) for p in parts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, action='append', required=True,
                    help='manifests in record order (record i <- row i of the concatenation)')
    ap.add_argument('--sources', type=Path, required=True)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--pin-dir', type=Path, required=True)
    ap.add_argument('--open-items', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--fla-path', type=Path, default=None)
    ap.add_argument('--updates', type=int, default=6)
    ap.add_argument('--groups', type=int, default=32)
    ap.add_argument('--microbatch-groups', type=int, default=4)
    ap.add_argument('--backbone-chunk', type=int, default=8)
    ap.add_argument('--pool-workers', type=int, default=0, help='0 = cpu_count - 2')
    ap.add_argument('--warmup-updates', type=int, default=0)
    ap.add_argument('--warmup-microbatch', type=int, default=None, help='default 8 full, 16 lora')
    ap.add_argument('--policy-cache', type=Path, default=None,
                    help='load the warmed LoRA+decoder from here if present, else warm up and save (box disk only)')
    ap.add_argument('--profile-updates', type=int, default=2)
    ap.add_argument('--parity', type=int, default=8)
    ap.add_argument('--repairs', action=argparse.BooleanOptionalAction, default=True,
                    help='one training repair for every failed root, none for a root that passed '
                         '(rl.root_failed; adopted design, late amendment of 10 November 2026). '
                         '--no-repairs is a timing diagnostic')
    ap.add_argument('--passes', type=int, default=None,
                    help='corpus run: ordered passes over the records, each visited once per pass, the last '
                         'update partial (rl.PassPlan). Without it --updates cycles the records (timing runs)')
    ap.add_argument('--max-updates', type=int, default=None, help='with --passes: stop after this many updates')
    ap.add_argument('--block-updates', type=int, default=250,
                    help='RL updates per block (adopted design: 250). A block boundary runs the block hook '
                         '(Hooks.block_end) and, with --checkpoint-dir, writes a checkpoint')
    ap.add_argument('--repair-microbatch', type=int, default=8)
    ap.add_argument('--beta', type=float, default=.01)
    ap.add_argument('--rank', type=int, default=128)
    ap.add_argument('--decoder-max-rows', type=int, default=128,
                    help='rows per rollout decoder bucket (32 = legacy)')
    ap.add_argument('--hold-policy', choices=('discard_update', 'drop_group'), default='discard_update',
                    help='a held rollout (the original engine raises) discards the update as G4 does; '
                         'drop_group is a timing diagnostic that excludes only its group')
    ap.add_argument('--no-prepare-ahead', dest='prepare_ahead', action='store_false')
    ap.add_argument('--reward-needs-render', action='store_true',
                    help='utility waits for the full native render (semantic reward); default: engineering status')
    # ---- the reward (training/fast/reward/). Off by default: without --reward similarity a run pays
    # the placeholder, 1 for a valid edit and 0 otherwise, exactly as before
    ap.add_argument('--reward', choices=('valid', 'similarity', 'full'), default='valid',
                    help='valid (default): 1 for a valid edit, 0 otherwise. similarity: the similarity-only '
                         'reward of the pilot\'s first rung (proposal section 4.11), measured in the render '
                         'pool against each pair\'s comparison image; an invalid or stopped edit still scores 0. '
                         'full: the reward of plan section 8.3 (similarity, measured checks, judge, Cwupid); '
                         'needs --reward-labels and --reward-scorers')
    ap.add_argument('--reward-finals', type=Path, default=None,
                    help='with --reward similarity: folder of comparison images (Lightroom\'s exported finals), '
                         'one per pair, named <final_sha256>.jpg (the stored file) or <final_sha256>.png')
    ap.add_argument('--reward-settings', type=Path, default=None,
                    help='reward settings file (default: training/fast/reward/settings.json)')
    ap.add_argument('--reward-overrides', type=Path, default=None,
                    help='JSON of setting name -> value laid over the settings file, for measured numbers, '
                         'e.g. {"similarity.metric_scale": {"ciede2000": 3.6, "flip": 0.11, "lpips": 0.14}}')
    ap.add_argument('--reward-log', type=Path, default=None,
                    help='folder for the per-update reward logs, every raw part of every result '
                         '(default: <out>/reward_log); re-score them with training.fast.reward.rescore')
    ap.add_argument('--reward-labels', type=Path, default=None,
                    help='with --reward full: the per-pair label file, one JSON line per pair: pair_id, edit_facts, '
                         'notes (optional), visit (training/fast/reward/README.md, "Labels for the full reward")')
    ap.add_argument('--reward-scorers', default=None,
                    help='with --reward full: "module:function", a factory called with {"device", "settings"} that '
                         'returns an object with quality(images) and/or judge(untouched, results, requests); '
                         'the run refuses to start without one the settings give weight to')
    ap.add_argument('--reward-scorer-config', type=Path, default=None,
                    help='JSON model file paths and devices for the full reward scorer factory')
    ap.add_argument('--reward-image-dir', type=Path, default=None,
                    help='with --reward full: where pool workers write each render for the model scorers '
                         '(default: a folder under /dev/shm where it exists, else <out>/reward_images)')
    ap.add_argument('--reward-keep-images', action='store_true',
                    help='with --reward full: keep the renders after each update (default: deleted)')
    ap.add_argument('--reward-worker-inputs', type=int, default=0,
                    help='with --reward full, 1: the render workers prepare the judge\'s and Cwupid\'s inputs '
                         '(the same functions on the same values as the trainer ran on its main thread; '
                         'training/fast/scorers/prepared.py). 0 = as both pilot rungs ran')
    ap.add_argument('--reward-stream', type=int, default=0,
                    help='with --reward-worker-inputs 1, 1: the judge and Cwupid passes are queued on the card as '
                         'results come in and read when it has answered; the trainer\'s main thread is not held. '
                         '0 = each batch is waited for, as both pilot rungs ran')
    ap.add_argument('--reward-stream-batch', type=int, default=0,
                    help='with --reward-stream 1: hold a batch of model passes back until this many results are '
                         'in, or every result still unscored is in (0 = queue it as soon as a learning unit '
                         'asks). Changes which results share a judge batch, as the arrival order already does')
    ap.add_argument('--reward-stream-eager', type=int, default=0,
                    help='with --reward-stream 1: also queue a batch of model passes once this many results are '
                         'in, before any learning unit is complete (0 = only when a unit asks). The queueing '
                         'then falls in the time the trainer waits for final renders')
    ap.add_argument('--replay-early', type=int, default=0,
                    help='with --replay-records, 1: the replay passes of an update are queued the first time the '
                         'trainer has nothing to do but wait for final renders (the card is idle then), instead '
                         'of after the last learning pass. The same passes on the same weights; only the order '
                         'in which the update\'s gradients are summed changes')
    ap.add_argument('--reward-control-seed', type=int, default=None,
                    help='CONTROL RUN: with this seed each photo of an update is paid another photo\'s four '
                         'rewards (a seeded shuffle between the update\'s photos). Needs --no-repairs. '
                         'Default: off, every edit is paid its own reward')
    ap.add_argument('--cache-sources', type=int, default=24)
    ap.add_argument('--pool-recycle-updates', type=int, default=0,
                    help='restart the render pool every N updates (0 = never). For hosts too small to keep '
                         'every pool photo prepared: a worker that re-prepares evicted photos grows until the '
                         'kernel kills it (12 Nov 2026, 62 GB box). Changes nothing the policy sees')
    ap.add_argument('--pool-balance', type=int, default=0,
                    help='1: before each update its photos are dealt out over the render workers in visit order, '
                         'so no worker holds more than its share (0 = a photo\'s worker is its record number '
                         'modulo the worker count, which a shuffled visit order makes uneven). Changes nothing '
                         'the policy sees: a render does not depend on which worker made it')
    ap.add_argument('--timeline', type=int, default=0,
                    help='DIAGNOSTIC, 1: each update\'s entry carries when every rollout ended, every final render '
                         'came back, every model batch was queued and read and every learning pass was queued '
                         '(seconds from the update\'s start), and every pool task\'s own start and end')
    ap.add_argument('--timing-every', type=int, default=1,
                    help='rewrite RL_TIMING.json every N updates (1 = every update, as before). Every entry is '
                         'appended to RL_UPDATES.jsonl as it ends whatever this is')
    ap.add_argument('--auto-stop', type=int, default=0,
                    help='1: after every update the automatic stops of the full run are checked (handoff of '
                         '26 Nov 2026, A3 settings 7 and 8; training/fast/rl_stops.py). A limit that is passed '
                         'stops the run at that update boundary: a checkpoint (with --checkpoint-dir), '
                         'STOPPED.json in --out, exit code 3. At half of a limit a warning line is printed')
    ap.add_argument('--auto-stop-limits', type=Path, default=None,
                    help='JSON of limit name -> value laid over the limits of rl_stops.LIMITS (to force a stop in '
                         'a test of the stops, or after a later decision)')
    ap.add_argument('--waves', type=int, default=4,
                    help='rollout waves per update (overlap rasters with GPU rounds)')
    ap.add_argument('--seed', type=int, default=20261108)
    ap.add_argument('--adaptation', choices=('full', 'lora'), default='full',
                    help='full: language decoder blocks + final norm trainable, no adapter (as train.py)')
    ap.add_argument('--backbone-lr', type=float, default=None, help='default 1e-5 full, 1e-4 lora')
    ap.add_argument('--decoder-lr', type=float, default=1e-4)
    ap.add_argument('--reference', choices=('cached', 'live'), default='cached',
                    help='cached: frozen-reference decoder memory computed once per photo context before the '
                         'first update (no reference backbone on the GPU); live: a frozen copy sharing every '
                         'untrained tensor with the actor runs inside each update')
    ap.add_argument('--reference-cache-gpu-gib', type=float, default=0.,
                    help='keep the reference memory on the GPU up to this size; else pinned host memory')
    ap.add_argument('--reference-cache-file', type=Path, default=None)
    ap.add_argument('--reference-scope', choices=('auto', 'pool', 'block'), default='auto',
                    help='what the cached frozen reference covers: pool = every photo, computed once before '
                         'update 0 (cycling timing runs); block = the photos of the current block of updates, '
                         'rebuilt at every block boundary from the saved SFT weights, with records and photo '
                         'inputs streamed (a corpus pass). auto = block with --passes, else pool')
    ap.add_argument('--report-window', type=int, default=0,
                    help='update entries kept in RL_TIMING.json (0 = all for runs up to 1,000 updates, the last '
                         '200 beyond that); every entry is always appended to RL_UPDATES.jsonl')
    ap.add_argument('--reference-cache-host-gib', type=float, default=16.,
                    help='block scope: a block cache larger than this goes to a file under --out instead of '
                         'pinned host memory')
    ap.add_argument('--init-policy', type=Path, default=None,
                    help='SFT export (checkpoint.save_final): the actor start and the frozen reference')
    ap.add_argument('--checkpoint-dir', type=Path, default=None)
    ap.add_argument('--checkpoint-every', type=int, default=0,
                    help='extra checkpoints every N updates inside a block (0: block boundaries only)')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--resume-changed', default=None,
                    help='with --resume: comma-separated settings this run changes on purpose from the checkpoint '
                         '(only "beta", the pull strength; rl_checkpoint.CHANGEABLE). Without it a checkpoint written '
                         'under another value is refused. The change is recorded in the report (resumed_from.changed)')
    ap.add_argument('--checkpoint-final', type=int, default=1,
                    help='0 = no checkpoint after the last update of this invocation (short check runs)')
    ap.add_argument('--attribute', action='store_true',
                    help='CPU+CUDA trace of the profiled updates; idle GPU time by driver phase')
    ap.add_argument('--sync-free', type=int, default=1)
    ap.add_argument('--shared-kv', type=int, default=1,
                    help='1: decoder cross-attention keys projected once per layer and shared by a block\'s rows '
                         '(0 = legacy per-row gathered memory)')
    ap.add_argument('--kl-diagnostics', type=int, default=0,
                    help='1: per-update d = log pi - log pi_ref statistics of the root traces (by law kind) in '
                         'RL_TIMING.json (repeats the law pass without autograd)')
    ap.add_argument('--penalty', choices=('sampled', 'exact', 'exact_cross', 'clip', 'latent'), default='sampled',
                    help='EXPERIMENTAL ARMS (measurement only; the adopted estimator is "sampled", the default): '
                         'exact = exact per-decision KL as a differentiable penalty in place of the sampled '
                         'log-ratio inside q; exact_cross = the same with the detached exact KL also inside q; '
                         'clip = per-decision log-ratio clipped to +-d-clip; latent = as exact with the KL of '
                         'the uncensored normal and its component weights (an upper bound that still pulls '
                         'when a slider is pinned on a range limit)')
    ap.add_argument('--reference-sigma-floor', type=float, default=0.,
                    help='EXPERIMENTAL ARM: floor on the frozen reference law\'s sigma, as a fraction of the '
                         'slider range (0 = off, the adopted behaviour)')
    ap.add_argument('--d-clip', type=float, default=5., help='nats per decision for --penalty clip')
    ap.add_argument('--tail-diagnostics', type=int, default=0,
                    help='1 = per-update mean/median/p99/max of d and of the penalty the loss uses, exact KL, '
                         'penalty share of the coefficients and of the decoder gradient, gradient norm')
    ap.add_argument('--grad-parts', type=int, default=1,
                    help='with --tail-diagnostics: measure the decoder gradient of the reward part and of the '
                         'penalty part separately (two extra decoder backward passes per microbatch)')
    ap.add_argument('--centre-bound', type=float, default=None,
                    help='EXPERIMENTAL ARM (brush-mask test): bound every censored-normal centre at '
                         '[low - K sigma, high + K sigma], in the actor and the frozen reference alike, where the '
                         'law is sampled and where it is scored (laws.CENTRE_BOUND). Default: no bound')
    ap.add_argument('--penalty-grouping', choices=('none', 'dab'), default='none',
                    help='EXPERIMENTAL ARM: dab = in the exact/latent penalty the repeated decisions of a brush '
                         'mask (heads with "dab" in their name) are averaged per head within the mask, not summed')
    ap.add_argument('--sft-anchor-records', type=Path, default=None,
                    help='EXPERIMENTAL ARM: compiled SFT training originals for supervised anchor updates '
                         'interleaved with the RL updates (a stand-in for the design\'s continuing updates)')
    ap.add_argument('--sft-anchor-every', type=int, default=3, help='anchor updates follow every Nth RL update')
    ap.add_argument('--sft-anchor-updates', type=int, default=2, help='SFT updates per anchor slot')
    ap.add_argument('--sft-anchor-batch', type=int, default=64)
    ap.add_argument('--sft-anchor-microbatch', type=int, default=4)
    ap.add_argument('--sft-anchor-workers', type=int, default=4)
    ap.add_argument('--sft-anchor-strata', type=Path, default=None,
                    help='EXPERIMENTAL: STRATA.json (ops/tail/make_strata.py); with it --sft-anchor-rare of every '
                         'anchor batch are drawn round-robin from the originals that hold rarely used heads')
    ap.add_argument('--sft-anchor-rare', type=int, default=16)
    ap.add_argument('--init-moments', type=int, default=0,
                    help='EXPERIMENTAL: 1 = start the RL optimizer from the SFT run\'s second moments '
                         '(<init-policy>/moments.pt), first moments zero, step count continued')
    ap.add_argument('--replay-records', type=Path, default=None,
                    help='EXPERIMENTAL replay penalty: compiled human edits; every update the latent KL of the '
                         'actor from the frozen reference on these fixed, teacher-forced edits is added to the loss')
    ap.add_argument('--replay-beta', type=float, default=None, help='weight of a replay trace (default: --beta)')
    ap.add_argument('--replay-microbatch', type=int, default=4)
    ap.add_argument('--scan-seeds', default=None,
                    help='DIAGNOSTIC: comma-separated seeds; update i samples (and scores) the FIRST batch of seed i '
                         'from the unchanged starting policy and takes no optimizer step. Says which seeds put a '
                         'brush trace in their first batch')
    ap.add_argument('--dump-traces', type=Path, default=None,
                    help='DIAGNOSTIC (stress test with the editor\'s own edits): with --scan-seeds, every sampled root '
                         'trace with at least --dump-min-events decision events of the --dump-heads heads is saved '
                         'here as an injectable record (the compiled trace plus its photo\'s root context)')
    ap.add_argument('--request-map', type=Path, default=None,
                    help='PREVIEW: JSON {pair_id: request text}; each photo gets its own request instead of '
                         'config["request"]')
    # ---- the adopted RL pilot (proposal of 25 Nov 2026; plan of record rl.start_narrowed, rl.pilot). All off
    # by default: without them a run is what it was
    ap.add_argument('--request-visits', type=Path, default=None,
                    help='RL visit generation (production_visits.py --pool rl: mix.json + rl-<n>.jsonl.gz, the '
                         'format of the SFT visit files). Every record\'s initial turn carries its own visit\'s '
                         'request (photo + request text only, as SFT trained). Records are bound to visits by '
                         'pair and photo; needs --passes 1 (RL has one visit per pair) or a scan')
    ap.add_argument('--visit-kinds', default=None,
                    help='with --request-visits: keep only visits of these kinds, comma-separated roles or '
                         'role/wording_style pairs. The pilot (proposal sections 4.8, 4.11: specific and plain '
                         'general requests) is "specific,general/plain". Default: every visit')
    ap.add_argument('--shuffle-seed', type=int, default=None,
                    help='with --passes: visit the records of each pass in a shuffled order fixed by this seed '
                         '(SFT\'s shuffle law, rl.visit_order); a resumed run continues it exactly. Default: '
                         'file order, in which sibling pairs of one photo share a batch')
    ap.add_argument('--no-repeat-photo', type=int, default=0,
                    help='with --passes 1 and --shuffle-seed, 1: a pair whose photo is already in the update being '
                         'filled is postponed to the next update (rl.NoRepeatPlan; handoff of 26 Nov 2026, A3 '
                         'setting 1: no photo twice in one update, the pilot\'s rule on the whole pool). A resumed '
                         'run continues the same order; a checkpoint of the plain shuffle is refused')
    ap.add_argument('--fixed-requests', type=Path, default=None,
                    help='JSON {pair_id: request text} for the fixed record sets (--replay-records, '
                         '--probe-records, --probe2-records, --inject-records): they are SFT pairs, not RL '
                         'visits (python -m training.fast.visits requests writes one from SFT visit files)')
    ap.add_argument('--beta-by-width', type=int, default=0,
                    help='1 (needs --penalty latent and an --init-policy written by training.fast.narrow): every '
                         'decision carries beta x (its head group\'s width)^2 in the penalty, sampled edits and '
                         'replay edits alike, so the pull is the same in slider units as against the unnarrowed '
                         'editor (proposal section 4.3). Default 0: one beta for every decision')
    ap.add_argument('--width-monitor', type=int, default=0,
                    help='1 = per update, the actor\'s width against the frozen reference\'s by head group '
                         '(narrow.WidthStats) on the sampled edits and on the replay edits. Needs the head '
                         'outputs, so a run on the default estimator then takes the penalty-arm code path '
                         '(the same update to ~1e-9). On by itself when the start policy is a narrowed copy')
    ap.add_argument('--width-alarm', type=float, default=None,
                    help='with the width monitor (turns it on): flag an update whose width ratio of any head '
                         'group is below this, e.g. 0.8. The update still runs; the flag is in its entry '
                         '(alarms), printed, and counted in the report. Default: no alarm')
    ap.add_argument('--sample-noise', type=float, default=1.0,
                    help='PREVIEW (scan mode only): scale of the sampling noise (sampler.NOISE). 1.0 = the policy\'s '
                         'own distribution; near 0 = its most likely edit')
    ap.add_argument('--dump-programs', type=Path, default=None,
                    help='PREVIEW (with --scan-seeds and --dump-traces): write every sampled rollout\'s program, '
                         'terminal and pair to DIR/programs_<update>.json')
    ap.add_argument('--dump-heads', default='dab', help='substring of the head names counted for --dump-traces')
    ap.add_argument('--dump-min-events', type=int, default=1000)
    ap.add_argument('--scan-minutes', type=float, default=0.,
                    help='DIAGNOSTIC: with --scan-seeds, start no new scan update after this many minutes (0 = none)')
    ap.add_argument('--no-brush', type=int, default=0,
                    help='EXPERIMENTAL ARM: 1 = the mask-kind heads (node_kind, leaf_kind) may not choose "brush" '
                         'in RL: the choice is removed where rollouts are sampled and where traces are scored, so '
                         'the actor and the frozen reference are both renormalised over the other kinds. The '
                         'weights of the brush heads are untouched and still move with the shared decoder')
    ap.add_argument('--probe2-records', type=Path, default=None,
                    help='DIAGNOSTIC: a second fixed probe (other rare tools), reported like the first')
    ap.add_argument('--probe2-prefixes', default='mask_linear_,mask_radial_,local_toning__',
                    help='slider heads the second probe reports: comma-separated head-name beginnings')
    ap.add_argument('--probe-records', type=Path, default=None,
                    help='DIAGNOSTIC: compiled held-out originals with a brush mask; after every update their '
                         'dab decisions are scored teacher-forced by the actor against the frozen reference')
    ap.add_argument('--probe-microbatch', type=int, default=8)
    ap.add_argument('--probe-heads', default='dab_point,dab_radius',
                    help='slider heads the probe reports: comma-separated head-name endings')
    ap.add_argument('--group-heads', default='dab',
                    help='heads of the repeated brush decisions (grouped penalty, sampled-brush counts): '
                         'every head whose name contains this text')
    ap.add_argument('--lr-warmup-updates', type=int, default=0,
                    help='linear learning-rate warmup: both groups scaled by min(1, (update+1)/N); 0 = none')
    # ---- EXPERIMENTAL stress test of the brush excursion (results_20261113_rl_stress/RULE.md); all off by default
    ap.add_argument('--inject-records', type=Path, default=None,
                    help='EXPERIMENTAL: compiled human edits; at update --inject-update the reward part of each, as '
                         'if it had been sampled with reward coefficient --inject-coefficient, is added to the loss')
    ap.add_argument('--inject-update', type=int, default=0, help='update of the injection, counted from 1 (0 = never)')
    ap.add_argument('--inject-coefficient', type=float, default=-1.,
                    help='reward coefficient of each injected edit (utility minus the leave-one-out mean of siblings)')
    ap.add_argument('--inject-microbatch', type=int, default=1)
    ap.add_argument('--grad-clip-norm', type=float, default=None,
                    help='EXPERIMENTAL: scale the update\'s gradient so that its norm over all trained tensors is at most this')
    ap.add_argument('--dab-reward-cap', type=float, default=None,
                    help='EXPERIMENTAL: the brush-dab decisions (--group-heads) of one edit count together as at most '
                         'this many decisions in the reward part of the loss')
    ap.add_argument('--dab-moment-floor', type=float, default=None,
                    help='EXPERIMENTAL: Adam second moments of the brush-dab heads\' own layers are floored at this '
                         'quantile (0.5 = median) of the other heads\' own-layer second moments at the start; needs --init-moments')
    ap.add_argument('--dab-lr-scale', type=float, default=None,
                    help='EXPERIMENTAL: the brush-dab heads\' own layers train at this multiple of the decoder learning rate')
    ap.add_argument('--card-chunked', type=int, default=1,
                    help='1: knot-vector count DP in ~sqrt(P) chunks (batch.CARD_CHUNKED); 0 = one step per position')
    ap.add_argument('--banked-sampling', type=int, default=1,
                    help='1: sampler rounds compute head outputs and draw once per law class (0 = once per head)')
    ap.add_argument('--reuse-batch', type=int, default=1,
                    help='1: collate and upload a scoring batch once for the reference and the actor pass')
    ap.add_argument('--wait-min', type=int, default=1,
                    help='with --wait-any: ready rasters to wait for before a blocked V round (1 = any)')
    ap.add_argument('--wait-any', type=int, default=1,
                    help='1: a blocked rollout step waits for the next raster, not all of them (0 = legacy)')
    ap.add_argument('--packed-upload', type=int, default=1,
                    help='1: one host-to-device copy per dtype per batch (0 = one per array, legacy)')
    ap.add_argument('--raster-replicas', type=int, default=1,
                    help='workers each photo is prepared on; tasks go to the least-loaded replica. Measured '
                         '2026-11-11: 4 gave no gain on g7e.8xlarge and 4x the prepare work, so 1')
    ap.add_argument('--bucket-ratio', type=float, default=4.,
                    help='decoder query-length bucket ratio for RL batches (1.5 = legacy)')
    ap.add_argument('--decoder-checkpoint', type=int, default=1,
                    help='1: recompute decoder blocks in backward (no per-row K/V stored); 0 = store activations')
    ap.add_argument('--sampler-stream', type=int, default=1,
                    help='1: sampler rounds on a side CUDA stream (0 = legacy: default stream)')
    ap.add_argument('--boundary-sync', type=int, default=0,
                    help='1 = legacy: host sync at every update start and after the optimizer step')
    args = ap.parse_args()
    if not args.pool_workers:
        import os
        args.pool_workers = max(1, (os.cpu_count() or 4) - 2)
    if args.backbone_lr is None:
        args.backbone_lr = 1e-5 if args.adaptation == 'full' else 1e-4
    sys.path.insert(0, str(args.open_items))
    if args.fla_path is not None:
        sys.path.append(str(args.fla_path))
    report = run(args, Hooks(args))
    if report.get('stopped'):
        from .rl_stops import EXIT_CODE
        sys.exit(EXIT_CODE)               # an automatic stop: STOPPED.json in --out says why
    return report


class Hooks:
    """Real box factories; tests substitute tiny/local ones."""
    device = 'cuda:0'

    def __init__(self, args):
        self.args = args

    def block_end(self, block):
        """BLOCK-BOUNDARY HOOK POINT. Called after the last RL update of every
        block, before the block checkpoint is written, with ``block`` =
        {'block', 'first_update', 'last_update', 'final', 'actor', 'decoder',
        'optimizer', 'report'}. Whatever it returns is stored in the block's
        entry of RL_TIMING.json.

        The adopted design (late amendment of 10 November 2026) puts here, per
        block: the block's independent checks and assessor freeze, and the
        continuing updates (rl.CONTINUING_UPDATES_PER_BLOCK = 170, shared
        between their editor and assessment functions); and after the final
        block (block['final']) the reflection stage (rl.REFLECTION_UPDATES =
        375). NONE OF THESE IS IMPLEMENTED in the fast path: they are mainly
        assessor training, which the fast path does not have. A hook that
        trains must keep its own optimizer state (RL / program SFT /
        assessment are separate) and checkpoint it itself.
        """
        return {'continuing_updates': 'not implemented', 'block_checks': 'not implemented',
                'reflection': 'not implemented' if block['final'] else None}

    def load(self):
        a = self.args
        meta = pickle.loads((a.records / 'META.pkl').read_bytes())
        files = sorted(p for p in a.records.glob('[0-9]*.pkl'))
        rows = align_rows(files, manifest_rows(a.manifest, identity=getattr(a, 'request_visits', None) is not None
                                               or getattr(a, 'reward', 'valid') != 'valid'))
        # records are read on demand (RecordStore); nothing here scales with the pool but the row list
        return meta, files, RecordStore(files, rows), rows

    def frame(self):
        from .cpu_capture import _STATE, _init_worker
        _init_worker(str(self.args.config), 64, str(self.args.open_items))
        return dict(_STATE)

    def model(self, meta):
        from .train import build_model
        return build_model(self.args.model_dir, self.args.open_items, meta, device=self.device, rank=self.args.rank,
                           adapter=getattr(self.args, 'adaptation', 'full') == 'lora')

    def photos(self, records, meta, image_token):
        path = self.args.records / 'REPAIRS.pkl'
        repairs = pickle.loads(path.read_bytes()) if path.exists() else None
        request_map = getattr(self.args, 'request_map', None)
        if request_map is not None:
            request_map = json.loads(Path(request_map).read_text())
        return Photos(records, meta, self.args.pin_dir, image_token, config_path=self.args.config, repairs=repairs,
                      request_map=request_map)

    def fixed_photos(self, records, meta, image_token):
        """Photo inputs of a fixed record set (replay, probes, injected edits). Their pairs are not
        RL visits: with --fixed-requests each takes its request from that file, else as ``photos``.
        A run on per-visit requests must name the fixed sets' requests too: falling back to the
        config's one placeholder text would be an input nobody chose."""
        fixed = getattr(self.args, 'fixed_requests', None)
        if fixed is None:
            if getattr(self.args, 'request_visits', None) is not None:
                raise ValueError('with --request-visits the fixed record sets (--replay-records, --probe-records, '
                                 '--probe2-records, --inject-records) need --fixed-requests: a {pair_id: request '
                                 'text} file (python -m training.fast.visits requests writes one)')
            return self.photos(records, meta, image_token)
        return Photos(records, meta, self.args.pin_dir, image_token, config_path=self.args.config,
                      request_map=json.loads(Path(fixed).read_text()))

    def pool(self, rows, n_records):
        from .pool import RenderPool
        repo = Path(__file__).resolve().parents[2]
        spec = pool_spec(self.args.config, self.args.open_items, repo)
        spec['cache_sources'] = getattr(self.args, 'cache_sources', 24)
        if getattr(self.args, 'reward_spec', None):
            spec['reward'] = self.args.reward_spec        # --reward similarity: workers measure the finals
        pool = RenderPool(self.args.pool_workers, spec)
        for i, row in enumerate(rows[:n_records]):
            pool.register('p%d' % i, self.args.sources / (row['before_sha256'] + '.jpg'), row['before_sha256'],
                          replicas=getattr(self.args, 'raster_replicas', 1))
        return pool

    def decode(self, row):
        from .cpu_capture import _decode
        return _decode(self.args.sources / (row['before_sha256'] + '.jpg'), row['before_sha256'])

    def anchor(self, meta):
        """EXPERIMENTAL SFT anchor: (number of training originals, items(plan, schema, image_token)).
        items yields the plan's microbatches in order, as train.RecordLoader builds them."""
        a = self.args
        files = sorted(Path(a.sft_anchor_records).glob('[0-9]*.pkl'))
        meta_path = Path(a.sft_anchor_records) / 'META.pkl'
        anchor_meta = pickle.loads(meta_path.read_bytes()) if meta_path.exists() else meta

        def items(plan, schema, image_token):
            from torch.utils.data import DataLoader
            from .train import RecordLoader
            workers = int(getattr(a, 'sft_anchor_workers', 4) or 0)
            return DataLoader(plan.keys, batch_size=None, num_workers=workers,
                              prefetch_factor=2 if workers else None,
                              collate_fn=RecordLoader(files, anchor_meta, schema, a.pin_dir, plan.denominators,
                                                      image_token, shared_kv=bool(getattr(a, 'shared_kv', 1)),
                                                      card_chunked=bool(getattr(a, 'card_chunked', 1))))
        return len(files), items


def run(args, hooks):
    args.out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    torch.backends.mha.set_fastpath_enabled(False)
    import contextlib
    import gc
    from . import backbone as backbone_module, decoder as decoder_module, engine, rl, rl_checkpoint
    from .backbone import bind_fla
    from .batch import DecoderSchema
    from .optim import MasterAdamW
    from .sampler import RolloutRunner, Sampler
    from .train import RecordLoader, Plan, full_trainable, gpu_busy_union

    device = hooks.device
    cuda = str(device).startswith('cuda')
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    adaptation = getattr(args, 'adaptation', 'full')
    reference_mode = getattr(args, 'reference', 'cached')
    backbone_lr = getattr(args, 'backbone_lr', None)
    if backbone_lr is None:
        backbone_lr = 1e-5 if adaptation == 'full' else 1e-4
    decoder_lr = getattr(args, 'decoder_lr', 1e-4)
    attribute = bool(getattr(args, 'attribute', False))
    backbone_module.SYNC_FREE = decoder_module.SYNC_FREE = bool(getattr(args, 'sync_free', 1))
    from . import batch as batch_module
    batch_module.SHARED_KV = bool(getattr(args, 'shared_kv', 1))
    batch_module.CARD_CHUNKED = bool(getattr(args, 'card_chunked', 1))
    decoder_module.CHECKPOINT_BLOCKS = bool(getattr(args, 'decoder_checkpoint', 1))
    rl.BUCKET_RATIO = float(getattr(args, 'bucket_ratio', 1.5))
    decoder_module.PACKED_UPLOAD = bool(getattr(args, 'packed_upload', 1))
    from . import laws as laws_module, sampler as sampler_module
    centre_bound = getattr(args, 'centre_bound', None)
    laws_module.CENTRE_BOUND = None if centre_bound is None else float(centre_bound)
    sampler_module.WAIT_ANY = bool(getattr(args, 'wait_any', 1))
    sampler_module.WAIT_MIN = int(getattr(args, 'wait_min', 1))
    sampler_module.BANKED_SAMPLING = bool(getattr(args, 'banked_sampling', 1))
    reuse_batch = bool(getattr(args, 'reuse_batch', 1))
    span = (lambda name: torch.profiler.record_function('ph_' + name)) if attribute else \
        (lambda name: contextlib.nullcontext())
    report = {'schema': 'fast-rl-timing/1', 'args': {k: str(v) for k, v in vars(args).items()}, 'updates': []}
    save = lambda: (args.out / 'RL_TIMING.json').write_text(json.dumps(report, indent=1, default=str))
    t_setup = time.monotonic()
    meta, files, records, rows = hooks.load()
    scan_seeds = [int(x) for x in str(getattr(args, 'scan_seeds', None) or '').split(',') if x.strip()]
    if scan_seeds:
        if getattr(args, 'passes', None) or getattr(args, 'resume', False):
            raise ValueError('--scan-seeds is a diagnostic of cycling runs without resume')
        args.updates = len(scan_seeds)
    sample_noise = float(getattr(args, 'sample_noise', 1.0) or 1.0)
    if sample_noise != 1.0:
        if not scan_seeds or getattr(args, 'dump_traces', None) is None:
            raise ValueError('--sample-noise changes what is sampled without changing the log-probabilities: it is '
                             'allowed only in a scan with --dump-traces (no learning pass)')
        if not 0 < sample_noise <= 1:
            raise ValueError('--sample-noise must be in (0, 1]')
        from . import sampler as sampler_module
        sampler_module.NOISE = sample_noise
        report['sample_noise'] = sample_noise
    dump_dir = getattr(args, 'dump_traces', None)
    if dump_dir is not None:
        if not scan_seeds:
            raise ValueError('--dump-traces samples from the unchanged policy: it needs --scan-seeds')
        Path(dump_dir).mkdir(parents=True, exist_ok=True)
    dump_match = getattr(args, 'dump_heads', 'dab') or 'dab'
    dump_min = int(getattr(args, 'dump_min_events', 1000))
    scan_minutes = float(getattr(args, 'scan_minutes', 0.) or 0.)
    t_scan = time.monotonic()
    passes = getattr(args, 'passes', None)
    # ---- requests from RL visit files (proposal section 3; plan of record editor.rl_input_matches_sft)
    visit_dir = getattr(args, 'request_visits', None)
    visit_kinds = getattr(args, 'visit_kinds', None)
    shuffle_seed = getattr(args, 'shuffle_seed', None)
    # Records compiled for a planned subset (rl_subset -> rl_capture) are already in visit order:
    # file order IS the plan, and a seed would shuffle the same pairs into another order.
    visit_plan = Path(args.records) / 'VISIT_PLAN.json' if getattr(args, 'records', None) is not None else None
    if visit_plan is not None and visit_plan.exists():
        visit_plan = json.loads(visit_plan.read_text())
        if shuffle_seed is not None:
            raise ValueError('these records are already in visit order (VISIT_PLAN.json, written by '
                             'training.fast.rl_subset with seed %r): run without --shuffle-seed'
                             % (visit_plan.get('shuffle_seed'),))
        if visit_plan.get('pairs') != len(records):
            raise ValueError('VISIT_PLAN.json plans %r pairs; the records folder holds %d'
                             % (visit_plan.get('pairs'), len(records)))
        report['visit_plan'] = {k: visit_plan.get(k) for k in ('pairs', 'updates', 'groups', 'visit_kinds',
                                                               'shuffle_seed', 'no_repeat_photo', 'order')}
    binding = None
    if visit_dir is None:
        if visit_kinds:
            raise ValueError('--visit-kinds limits the visits of --request-visits')
    else:
        if getattr(args, 'request_map', None) is not None:
            raise ValueError('--request-visits and the preview\'s request map (--request-map) both name the '
                             'pool\'s requests; pass one')
        if passes and passes != 1:
            raise ValueError('--request-visits takes one visit per pair (production_visits.py writes one RL '
                             'visit number per folder): --passes 1, found %d' % passes)
        if args.repairs:
            # A repair context is still the compact context's system turn + JSON body around
            # config['request'] (Photos._repair_item): it would show the config's placeholder, not the
            # visit's request. What a repair attempt sees is an open owner question (handoff item D9),
            # and the adopted pilot has no repairs (plan of record rl.pilot).
            raise ValueError('--request-visits needs --no-repairs: a repair attempt would be shown the config '
                             'placeholder request, not its visit\'s request (the repair input is undecided)')
        from . import visits as visits_module
        binding = visits_module.bind_rows(rows, visits_module.load_visits(visit_dir, pool='rl'),
                                          kinds=visits_module.parse_kinds(visit_kinds))
        report['request_visits'] = {'directory': str(visit_dir), 'coverage': binding['coverage'],
                                    'config': binding['config']}
    if shuffle_seed is not None and not passes:
        raise ValueError('--shuffle-seed orders the visits of each pass; it needs --passes')
    members = binding['eligible'] if binding is not None else None
    no_repeat = bool(getattr(args, 'no_repeat_photo', 0))
    if no_repeat:
        if passes != 1 or shuffle_seed is None:
            raise ValueError('--no-repeat-photo lays out one shuffled pass: it needs --passes 1 and --shuffle-seed')
        if not rows or any(row.get('before_sha256') is None for row in rows):
            raise ValueError('--no-repeat-photo needs every manifest row\'s before_sha256 (the photo of each pair)')
        plan = rl.NoRepeatPlan(len(records), args.groups, getattr(args, 'max_updates', None),
                               shuffle_seed=shuffle_seed, members=members,
                               photo_of=[row['before_sha256'] for row in rows])
    else:
        plan = rl.PassPlan(len(records), args.groups, passes, getattr(args, 'max_updates', None),
                           shuffle_seed=shuffle_seed, members=members) if passes \
            else rl.CyclePlan(len(records), args.groups, args.updates, members=members)
    total_updates = len(plan)
    report['visit_order'] = {
        'no_repeat_photo': no_repeat, 'updates_in_the_pass': getattr(plan, 'per_pass', None),
        'shuffle_seed': shuffle_seed, 'order': 'file order' if shuffle_seed is None else 'seeded shuffle of each pass',
        'visits_per_pass': len(plan.members),
        # how many updates hold one photo twice (sibling pairs are adjacent in file order)
        'photo_repeats': rl.repeat_share(plan, [row.get('before_sha256') for row in rows])
        if passes and rows and all(row.get('before_sha256') is not None for row in rows) else None}
    block_updates = int(getattr(args, 'block_updates', rl.BLOCK_UPDATES) or rl.BLOCK_UPDATES)
    # pool: every photo's inputs and frozen-reference memory are built once, before update 0
    # (cycling timing runs). block: records, photo inputs and the reference memory are streamed
    # per update / per block of updates (a corpus pass never holds the pool).
    scope = getattr(args, 'reference_scope', 'auto') or 'auto'
    if scope == 'auto':
        scope = 'block' if passes else 'pool'
    streaming = scope == 'block'
    # Original frame (schema, profile, renderer) for the lean tables and parity replays.
    frame = hooks.frame()
    actor, decoder = hooks.model(meta)
    base = actor.get_base_model() if hasattr(actor, 'get_base_model') else actor
    qwen = base.model
    bound = bind_fla(qwen) if args.fla_path is not None else 0
    image_token = base.config.image_token_id
    if adaptation == 'full':
        full_trainable(base)
        backbone = [(n, p) for n, p in base.named_parameters() if p.requires_grad]
    else:
        backbone = [(n, p) for n, p in actor.named_parameters() if p.requires_grad]
    backbone_parameters = [p for _, p in backbone]
    taps_index = tuple(meta['taps'])
    schema = DecoderSchema.from_decoder(decoder)
    tables = engine.Tables(frame['profile'], frame['schema'], decoder.config)
    report.update(fla_layers_bound=bound, gpu=torch.cuda.get_device_name(0) if cuda else 'cpu', records=len(records),
                  adaptation=adaptation, reference=reference_mode, backbone_lr=backbone_lr, decoder_lr=decoder_lr,
                  shared_kv=bool(getattr(args, 'shared_kv', 1)),
                  decoder_checkpoint=bool(getattr(args, 'decoder_checkpoint', 1)),
                  bucket_ratio=float(getattr(args, 'bucket_ratio', 1.5)),
                  raster_replicas=int(getattr(args, 'raster_replicas', 1)),
                  packed_upload=bool(getattr(args, 'packed_upload', 1)),
                  wait_any=bool(getattr(args, 'wait_any', 1)), wait_min=int(getattr(args, 'wait_min', 1)),
                  reuse_batch=bool(getattr(args, 'reuse_batch', 1)),
                  banked_sampling=bool(getattr(args, 'banked_sampling', 1)),
                  card_chunked=bool(getattr(args, 'card_chunked', 1)),
                  decoder_max_rows=args.decoder_max_rows,
                  trainable_backbone_parameters=sum(p.numel() for p in backbone_parameters),
                  decoder_parameters=sum(p.numel() for p in decoder.parameters()))
    photos = hooks.photos(records, meta, image_token)
    if binding is not None:
        use_visits = getattr(photos, 'use_visits', None)
        if use_visits is None:
            raise ValueError('this photo source cannot take per-visit requests')
        use_visits(binding)                # also checks every request text of the run, before any update
    # the editor's initial turn: photo + request text only (owner, 22 Nov; plan of record section A8).
    # Called here so a placeholder without request text stops the run before any photo is built.
    describe = getattr(photos, 'editor_input', None)
    report['editor_input'] = describe() if describe is not None else None
    t_photos = time.monotonic()
    if not streaming:
        for i in plan.members:
            photos.item(i)
            if args.repairs and getattr(photos, 'repairs', None):
                for reason in ('stopped', 'invalid'):
                    photos.item(i, reason)
    report['photo_preprocess_seconds'] = time.monotonic() - t_photos
    report['streaming'] = streaming
    report['repair_contexts_precomputed'] = bool(getattr(photos, 'repairs', None))
    # ---- the reward (--reward similarity / full): everything it needs is checked here, before the pool starts
    reward_run = None
    own_image_dir = None
    reward_mode = getattr(args, 'reward', 'valid')
    scorer_config = getattr(args, 'reward_scorer_config', None)
    if scorer_config is not None and (reward_mode != 'full' or not getattr(args, 'reward_scorers', None)):
        raise ValueError('--reward-scorer-config needs --reward full and --reward-scorers')
    if reward_mode != 'full' and (getattr(args, 'reward_worker_inputs', 0) or getattr(args, 'reward_stream', 0)):
        raise ValueError('--reward-worker-inputs and --reward-stream need --reward full')
    if reward_mode in ('similarity', 'full'):
        from .reward import pool_reward
        if getattr(args, 'reward_finals', None) is None:
            raise ValueError('--reward %s needs --reward-finals, the folder of comparison images' % reward_mode)
        if getattr(args, 'reward_control_seed', None) is not None and args.repairs:
            raise ValueError('--reward-control-seed needs --no-repairs: what a repair of a shuffled reward '
                             'should be paid is not defined')
        full_options = {}
        if reward_mode == 'full':
            image_dir = getattr(args, 'reward_image_dir', None)
            if image_dir is None:
                import os
                shm = Path('/dev/shm')
                image_dir = shm / ('rl_reward_%d' % os.getpid()) if shm.is_dir() else args.out / 'reward_images'
                if not getattr(args, 'reward_keep_images', False):
                    own_image_dir = image_dir         # this run's own folder: removed when the run ends
            settings_for_scorers = pool_reward.load_settings(getattr(args, 'reward_settings', None),
                                                             getattr(args, 'reward_overrides', None))
            worker_inputs = bool(getattr(args, 'reward_worker_inputs', 0))
            scorer_context = {'device': device, 'settings': settings_for_scorers, 'worker_inputs': worker_inputs}
            if scorer_config is not None:
                scorer_context['config'] = json.loads(Path(scorer_config).read_text())
            full_options = dict(mode='full', labels_path=getattr(args, 'reward_labels', None), image_dir=image_dir,
                                keep_images=bool(getattr(args, 'reward_keep_images', False)),
                                worker_inputs=worker_inputs, stream=bool(getattr(args, 'reward_stream', 0)),
                                stream_batch=int(getattr(args, 'reward_stream_batch', 0) or 0),
                                scorers=pool_reward.load_scorers(getattr(args, 'reward_scorers', None),
                                                                 scorer_context))
        reward_run = pool_reward.TrainerReward(
            finals=args.reward_finals, log_dir=getattr(args, 'reward_log', None) or args.out / 'reward_log',
            settings_path=getattr(args, 'reward_settings', None), overrides_path=getattr(args, 'reward_overrides', None),
            control_seed=getattr(args, 'reward_control_seed', None), cache=getattr(args, 'cache_sources', 24),
            **full_options)
        visited = sorted({int(i) for u in range(total_updates) for i in plan.ids(0 if scan_seeds else u)})
        report['reward'] = dict(reward_run.describe(), **reward_run.preflight(rows, visited))
        if reward_run.full and binding is not None:
            # the label file's request must be the one the editor is given
            report['reward'].update(reward_run.preflight_full(
                [rows[i]['pair_id'] for i in visited],
                {rows[i]['pair_id']: binding['entries'][i]['request'] for i in visited if binding['entries'][i]}))
        reward_run.write_settings(args.out / 'REWARD_SETTINGS.json')
        args.reward_spec = reward_run.spec
        args.reward_needs_render = True       # the reward reads the final render
    elif any(getattr(args, name, None) not in (None, False, 0) for name in
             ('reward_finals', 'reward_settings', 'reward_overrides', 'reward_log', 'reward_control_seed',
              'reward_labels', 'reward_scorers', 'reward_image_dir', 'reward_keep_images',
              'reward_worker_inputs', 'reward_stream')):
        raise ValueError('the --reward-* options need --reward similarity or --reward full')
    else:
        report['reward'] = {'mode': 'valid'}
    pool = hooks.pool(rows, len(records))
    report['setup_seconds'] = time.monotonic() - t_setup
    save()

    # ---------------------------------------------------------- SFT warmup (realistic policy)
    cache = getattr(args, 'policy_cache', None)
    init_policy = getattr(args, 'init_policy', None)
    reference_id = 'initial'
    from . import narrow as narrow_module
    narrowing = None
    if init_policy is not None:
        saved = torch.load(Path(init_policy) / 'backbone.pt', map_location=device, mmap=True)
        named = dict(backbone)
        if sorted(saved) != sorted(named):
            raise ValueError('init policy backbone tensors differ from the trainable set')
        with torch.no_grad():
            for name, value in saved.items():
                named[name].copy_(value)
        decoder.load_state_dict(torch.load(Path(init_policy) / 'decoder.pt', map_location=device, mmap=True))
        del saved
        reference_id = 'init:' + str(init_policy)
        report['init_policy'] = str(init_policy)
        # A narrowed copy (training.fast.narrow) is both the actor's start and, below, the frozen reference
        # (plan of record rl.start_narrowed). Its record must describe exactly these weights.
        narrowing = narrow_module.read_record(init_policy)
        if narrowing is not None:
            if narrow_module.file_sha256(Path(init_policy) / 'decoder.pt') != narrowing['decoder_sha256']:
                raise ValueError('%s: decoder.pt is not the narrowed decoder NARROWING.json records' % init_policy)
            if narrow_module.HeadGroups(list(decoder.config.heads)).table() != narrowing['groups']:
                raise ValueError('%s: NARROWING.json lists other heads than this decoder has' % init_policy)
    elif cache is not None and Path(cache).exists():
        state = torch.load(cache, map_location=device, mmap=True)
        with torch.no_grad():
            params = dict(backbone)
            for name, value in state['backbone'].items():
                params[name].copy_(value)
            decoder.load_state_dict(state['decoder'])
        report['policy_cache_loaded'] = str(cache)
        report['warmup_loss'] = state.get('warmup_loss')
        reference_id = 'cache:' + str(cache)
        del state
    elif args.warmup_updates:
        t0 = time.monotonic()
        opt = MasterAdamW(groups=[(list(decoder.parameters()), decoder_lr), (backbone_parameters, backbone_lr)],
                          betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        warm_mb = getattr(args, 'warmup_microbatch', None) or (8 if adaptation == 'full' else 16)
        warm_plan = Plan(len(files), args.warmup_updates, 64, warm_mb)
        loader = RecordLoader(files, meta, schema, args.pin_dir, warm_plan.denominators, image_token,
                              shared_kv=bool(getattr(args, 'shared_kv', 1)),
                              card_chunked=bool(getattr(args, 'card_chunked', 1)))
        from .backbone import backbone_taps
        from .decoder import decoder_outputs, stage_nll, to_device
        current = None
        losses = []
        for key in warm_plan.keys:
            item = loader(key)
            if item['update'] != current and current is not None:
                opt.step()
                opt.zero_grad()
                report.setdefault('warmup_loss', []).append(float(torch.stack(losses).sum()))
                losses = []
            current = item['update']
            hidden = backbone_taps(qwen, to_device(item['backbone'], device), taps_index)
            batch = to_device(item['decoder'], device)
            loss, _, _ = stage_nll(decoder_outputs(decoder, batch, hidden), batch)
            loss.backward()
            losses.append(loss.detach())
        opt.step()
        opt.zero_grad()
        report.setdefault('warmup_loss', []).append(float(torch.stack(losses).sum()))
        del opt
        gc.collect()
        sync()
        if cuda:
            torch.cuda.empty_cache()
        report['warmup_seconds'] = time.monotonic() - t0
        if cache is not None:
            torch.save({'backbone': {n: p.detach() for n, p in backbone},
                        'decoder': decoder.state_dict(), 'warmup_loss': report['warmup_loss']}, cache)
            reference_id = 'cache:' + str(cache)
        save()

    # ---------------------------------------------------------- frozen reference = the SFT policy
    # Built here, before the RL optimizer exists and before any resume: the
    # actor still holds the SFT policy, which is the reference.
    kinds = ('root',) + (('stopped', 'invalid') if args.repairs else ())
    reference_decoder = copy.deepcopy(decoder).requires_grad_(False).eval()
    reference_qwen = reference_memory = None
    reference_host = None        # block scope: the SFT backbone tensors, for the later blocks' caches
    cache_block = None
    forget = getattr(photos, 'forget', None)
    checkpoint_dir = getattr(args, 'checkpoint_dir', None)
    resume_path = rl_checkpoint.latest(checkpoint_dir) \
        if getattr(args, 'resume', False) and checkpoint_dir is not None else None

    def block_photos(block):
        """Pool indices of the photos a block of updates visits, in order."""
        seen = {}
        for u in range(block * block_updates, min((block + 1) * block_updates, total_updates)):
            for i in plan.ids(u):
                seen.setdefault(i, None)
        return list(seen)

    def build_reference(indices, *, swap, keep=()):
        """Frozen-reference decoder memory (projected taps) of these photos, every
        context kind. The backbone must hold the SFT policy: it does before the
        first RL step and before a checkpoint is loaded; later (swap=True) the SFT
        tensors are put in for the pass and the current ones restored exactly."""
        from .decoder import project_taps
        t0 = time.monotonic()
        keys = [(i, kind) for i in indices for kind in kinds]
        count = getattr(photos, 'tokens', None)
        tokens = [count(*key) if count is not None else int(photos.item(*key)['input_ids'].shape[0]) for key in keys]
        probe = decoder.query_head.weight
        width, layers = decoder.config.width, len(taps_index)
        nbytes = layers * sum(tokens) * width * probe.element_size()
        file = getattr(args, 'reference_cache_file', None)
        if file is None and streaming and nbytes > float(getattr(args, 'reference_cache_host_gib', 16.)) * 2 ** 30:
            file = args.out / 'reference_cache' / 'block'
        if file is not None:
            Path(file).parent.mkdir(parents=True, exist_ok=True)
            for stale in Path(file).parent.glob(Path(file).name + '.*'):
                stale.unlink()
        memory = rl.ReferenceMemory(keys, tokens, layers=layers, width=width, dtype=probe.dtype, device=probe.device,
                                    gpu_bytes=int(getattr(args, 'reference_cache_gpu_gib', 0.) * 2 ** 30), file=file)
        stash = None
        if swap:
            with torch.no_grad():
                stash = [p.detach().clone() for p in backbone_parameters]
                for p, value in zip(backbone_parameters, reference_host):
                    p.copy_(value)
        try:
            actor.eval()
            chunk = args.backbone_chunk
            with torch.no_grad():
                for start in range(0, len(keys), chunk):
                    part_keys = keys[start:start + chunk]
                    part = taps_for(qwen, [photos.item(*key) for key in part_keys], taps_index, device=device,
                                    chunk=chunk, image_token_id=image_token)
                    memory.fill(part_keys, project_taps(reference_decoder, part))
                    if streaming and forget is not None:
                        forget(keep)
        finally:
            if stash is not None:
                with torch.no_grad():
                    for p, value in zip(backbone_parameters, stash):
                        p.copy_(value)
                del stash
        sync()
        return memory, {'photos': len(indices), 'contexts': len(keys), 'gib': memory.bytes / 2 ** 30,
                        'store': memory.kind, 'seconds': time.monotonic() - t0, 'weights_swapped': bool(swap)}

    t_ref = time.monotonic()
    if reference_mode == 'live':
        reference_qwen, shared = rl.shared_frozen_copy(qwen)
        report['reference_live'] = shared
    elif streaming:
        # Per-block cache. The first block is the one the run starts in: block 0, or on a
        # resume the block of the checkpoint's position (read before the checkpoint is loaded,
        # while the actor still holds the SFT policy).
        first = 0
        if resume_path is not None:
            first = int(json.loads((Path(resume_path) / 'STATE.json').read_text())['cursor'])
        reference_host = [p.detach().to('cpu', copy=True) for p in backbone_parameters]
        report['reference_blocks'] = []
        if first < total_updates:
            cache_block = rl.block_of(first, block_updates)
            reference_memory, built = build_reference(block_photos(cache_block), swap=False,
                                                      keep=plan.ids(first))
            report['reference_blocks'].append(dict(built, block=cache_block, before_update=first))
        report['reference_memory'] = {'scope': 'block', 'block_updates': block_updates,
                                      'first_block': report['reference_blocks'][:1]}
    else:
        reference_memory, built = build_reference(plan.members, swap=False)
        report['reference_memory'] = {'scope': 'pool', 'contexts': built['contexts'], 'gib': built['gib'],
                                      'store': built['store']}
    report['reference_setup_seconds'] = time.monotonic() - t_ref
    # ---- narrowed start (proposal section 4.3): per-decision beta, the width monitor and its alarm
    head_groups = narrow_module.HeadGroups(list(decoder.config.heads))
    beta_by_width = bool(int(getattr(args, 'beta_by_width', 0) or 0))
    if beta_by_width:
        if narrowing is None:
            raise ValueError('--beta-by-width needs an --init-policy written by training.fast.narrow '
                             '(its NARROWING.json holds the widths)')
        if (getattr(args, 'penalty', 'sampled') or 'sampled') != 'latent':
            raise ValueError('--beta-by-width scales the per-decision penalty: it needs --penalty latent')
    width_scale = (head_groups, narrowing['widths']) if beta_by_width else None
    amounts_width = narrowing['widths']['amounts'] if narrowing is not None else None
    width_alarm = getattr(args, 'width_alarm', None)
    width_alarm = float(width_alarm) if width_alarm is not None else None
    width_monitor = bool(int(getattr(args, 'width_monitor', 0) or 0)) or width_alarm is not None \
        or narrowing is not None
    if narrowing is not None:
        report['narrowing'] = {'widths': narrowing['widths'], 'rounding': narrowing.get('rounding'),
                               'source': narrowing.get('source', {}).get('path'),
                               'source_decoder_sha256': narrowing.get('source', {}).get('decoder_sha256'),
                               'beta_by_width': beta_by_width,
                               'beta_of_a_decision': 'beta x (width of its head group)^2' if beta_by_width
                               else 'beta for every decision: against a narrowed reference the pull per slider '
                                    'unit is 1 / width^2 as strong as the plan intends (--beta-by-width 1)'}
        if not beta_by_width:
            print(json.dumps({'WARNING': 'the start policy is a narrowed copy and --beta-by-width is off',
                              'widths': narrowing['widths']}), flush=True)
    report['width_monitor'] = {'on': width_monitor, 'alarm_below': width_alarm,
                               'definition': 'narrow.WidthStats: 1.0 = as wide as the frozen reference'}
    report['alarms'] = 0
    fixed_photos = getattr(hooks, 'fixed_photos', None) or hooks.photos

    def floor_report(parts):
        """Narrowed reference: how many slider decisions of these fixed edits sit on the sigma floor,
        i.e. were within ln(1 / amounts width) of it in the SFT editor (narrow.floor_census)."""
        if narrowing is None or not parts:
            return None
        return narrow_module.floor_census([(reference, prepared) for _, prepared, reference in parts],
                                          amounts_width=amounts_width, narrowed=True)
    # ---- EXPERIMENTAL (brush-mask test): fixed teacher-forced probe and head sets. The probe's
    # reference head outputs are computed here, while the actor still holds the SFT policy.
    group_text = getattr(args, 'group_heads', 'dab') or 'dab'
    dab_heads = [i for i, h in enumerate(schema.heads) if group_text in h.name]
    # EXPERIMENTAL stress test (results_20261113_rl_stress/RULE.md): all None unless asked for
    cap = getattr(args, 'dab_reward_cap', None)
    reward_cap = (dab_heads, float(cap)) if cap is not None else None
    grad_clip = getattr(args, 'grad_clip_norm', None)
    grad_clip = float(grad_clip) if grad_clip is not None else None
    inject_dir = getattr(args, 'inject_records', None)
    probe_heads = {ending: [i for i, h in enumerate(schema.heads) if h.name.endswith(ending)]
                   for ending in (getattr(args, 'probe_heads', None) or 'dab_point,dab_radius').split(',') if ending}
    def probe_setup(directory):
        """Fixed teacher-forced batches of the records in ``directory`` with the frozen reference's
        head outputs on them (computed now, while the actor still holds the SFT policy)."""
        files_ = sorted(Path(directory).glob('[0-9]*.pkl'))
        store = RecordStore(files_, keep=len(files_) + 1)
        photos_ = fixed_photos(store, meta, image_token)
        step = max(1, int(getattr(args, 'probe_microbatch', 8) or 8))
        actor.eval()
        parts = []
        for start in range(0, len(files_), step):
            ids = list(range(start, min(start + step, len(files_))))
            items = [photos_.item(i) for i in ids]
            tokens = [int(it['input_ids'].shape[0]) for it in items]
            prepared = rl.prepare([store[i] for i in ids], list(range(len(ids))), tokens, schema, device,
                                  kl_atoms=True, labels=True)
            with torch.no_grad():
                ptaps = taps_for(qwen, items, taps_index, device=device, chunk=len(items), image_token_id=image_token)
                parts.append((items, prepared, rl.bank_of(reference_decoder, prepared, ptaps)))
            del ptaps
        return parts, len(files_)

    # EXPERIMENTAL --no-brush: set before any batch is collated, so the probes and the replay set
    # are scored under the same renormalised mask-kind law as the sampled traces
    no_brush = bool(int(getattr(args, 'no_brush', 0) or 0))
    masked_names = {}
    if no_brush:
        for h in tables.heads:
            if h.name in ('node_kind', 'leaf_kind') and 'brush' in list(h.values):
                masked_names[h.name] = (list(h.values).index('brush'),)
        if not masked_names:
            raise ValueError('--no-brush: no mask-kind head offers "brush"')
        names = [h.name for h in schema.heads]
        batch_module.MASKED_CHOICES = {names.index(n): cols for n, cols in masked_names.items()}
    else:
        batch_module.MASKED_CHOICES = {}
    probe_parts, probe2_parts = [], []
    probe_dir = getattr(args, 'probe_records', None)
    if probe_dir is not None:
        t_probe = time.monotonic()
        probe_parts, n_probe = probe_setup(probe_dir)
        report['probe'] = {'records': n_probe, 'directory': str(probe_dir),
                           'heads': {k: [schema.heads[i].name for i in v] for k, v in probe_heads.items()},
                           'setup_seconds': time.monotonic() - t_probe}
        if narrowing is not None:
            report['probe']['reference_sigma_floor'] = floor_report(probe_parts)
    probe2_dir = getattr(args, 'probe2_records', None)
    probe2_heads = {prefix: [i for i, h in enumerate(schema.heads) if h.name.startswith(prefix)]
                    for prefix in (getattr(args, 'probe2_prefixes', None)
                                   or 'mask_linear_,mask_radial_,local_toning__').split(',') if prefix}
    if probe2_dir is not None:
        t_probe = time.monotonic()
        probe2_parts, n_probe = probe_setup(probe2_dir)
        report['probe2'] = {'records': n_probe, 'directory': str(probe2_dir),
                            'heads': {k: [schema.heads[i].name for i in v] for k, v in probe2_heads.items()},
                            'setup_seconds': time.monotonic() - t_probe}
        if narrowing is not None:
            report['probe2']['reference_sigma_floor'] = floor_report(probe2_parts)

    # ---- EXPERIMENTAL replay penalty: fixed human edits and the reference's head outputs on them
    replay_parts = []
    replay_dir = getattr(args, 'replay_records', None)
    replay_beta = getattr(args, 'replay_beta', None)
    replay_beta = float(args.beta if replay_beta is None else replay_beta)
    if replay_dir is not None:
        replay_files = sorted(Path(replay_dir).glob('[0-9]*.pkl'))
        replay_store = RecordStore(replay_files, keep=len(replay_files) + 1)
        replay_photos = fixed_photos(replay_store, meta, image_token)
        step = max(1, int(getattr(args, 'replay_microbatch', 4) or 4))
        actor.eval()
        for start in range(0, len(replay_files), step):
            ids = list(range(start, min(start + step, len(replay_files))))
            items = [replay_photos.item(i) for i in ids]
            tokens = [int(it['input_ids'].shape[0]) for it in items]
            prepared = rl.prepare([replay_store[i] for i in ids], list(range(len(ids))), tokens, schema, device,
                                  kl_atoms=True, labels=width_monitor, width_scale=width_scale)
            with torch.no_grad():
                rtaps_ = taps_for(qwen, items, taps_index, device=device, chunk=len(items), image_token_id=image_token)
                replay_parts.append((items, prepared, rl.bank_of(reference_decoder, prepared, rtaps_)))
            del rtaps_
        report['replay'] = {'records': len(replay_files), 'directory': str(replay_dir), 'beta': replay_beta,
                            'penalty': 'latent KL to the frozen reference, summed per trace, added to the numerator'
                            + (', every decision weighted by its head group\'s width^2' if beta_by_width else '')}
        if narrowing is not None:
            report['replay']['reference_sigma_floor'] = floor_report(replay_parts)

    def replay_queue():
        """Backward of beta x the replay traces' latent KL (accumulates into the update's gradients): the
        passes are queued on the card here and nothing is read back. The replay edits are fixed and take no
        reward, so within an update this can run at any time before the gradients are scaled."""
        t0 = time.perf_counter()
        values, total = [], None
        widths = narrow_module.WidthStats(head_groups) if width_monitor else None
        for items, prepared, reference in replay_parts:
            rtaps_ = taps_for(qwen, items, taps_index, device=device, chunk=len(items), image_token_id=image_token)
            bank = rl.bank_of(decoder, prepared, rtaps_)
            value = rl.replay_kl(bank, reference, prepared)
            term = replay_beta * value.sum()
            term.backward()
            if widths is not None:
                widths.add(bank.detach(), reference, prepared)
            values.append(value.detach())
            total = term.detach() if total is None else total + term.detach()
            del rtaps_, value, term, bank
        return total, torch.cat(values), widths, time.perf_counter() - t0

    def replay_read(queued, early=False):
        """The queued replay passes' numbers (this waits for the card to reach them)."""
        total, values, widths, seconds = queued
        t0 = time.perf_counter()
        out = {'traces': int(values.numel()), 'kl_mean': float(values.mean()), 'kl_max': float(values.max())}
        if widths is not None:
            out['width_ratio'] = widths.result()         # the same fixed edits every update: a clean series
        out['seconds'] = seconds + time.perf_counter() - t0
        out['queued_early'] = early
        return total, out

    def replay_step():
        return replay_read(replay_queue())

    # ---- EXPERIMENTAL injection (stress test): fixed human edits scored as if sampled, at one update
    inject_parts = []
    inject_update = int(getattr(args, 'inject_update', 0) or 0)
    inject_coefficient = float(getattr(args, 'inject_coefficient', -1.))
    if inject_dir is not None:
        inject_files = sorted(Path(inject_dir).glob('[0-9]*.pkl'))
        if not inject_files or inject_update < 1:
            raise ValueError('--inject-records needs at least one record and --inject-update >= 1')
        inject_store = RecordStore(inject_files, keep=len(inject_files) + 1)
        inject_photos = fixed_photos(inject_store, meta, image_token)
        step = max(1, int(getattr(args, 'inject_microbatch', 1) or 1))
        actor.eval()
        injected_dabs = injected_decisions = 0
        for start in range(0, len(inject_files), step):
            ids = list(range(start, min(start + step, len(inject_files))))
            items = [inject_photos.item(i) for i in ids]
            tokens = [int(it['input_ids'].shape[0]) for it in items]
            prepared = rl.prepare([inject_store[i] for i in ids], list(range(len(ids))), tokens, schema, device,
                                  kl_atoms=True, labels=True, reward_cap=reward_cap)
            injected_dabs += rl.head_decisions(prepared, dab_heads)[0]
            injected_decisions += int(len(prepared['census_host']['head']))
            with torch.no_grad():
                itaps_ = taps_for(qwen, items, taps_index, device=device, chunk=len(items), image_token_id=image_token)
                inject_parts.append((items, prepared, rl.bank_of(reference_decoder, prepared, itaps_)))
            del itaps_
        report['inject'] = {'records': len(inject_files), 'directory': str(inject_dir), 'update': inject_update,
                            'coefficient': inject_coefficient, 'dab_decisions': injected_dabs,
                            'decisions': injected_decisions,
                            'term': '-(coefficient) x log-probability of each edit, added to the root numerator once'}

    def inject_step():
        """Backward of the injected edits' reward part (accumulates into the update's gradients)."""
        t0 = time.perf_counter()
        values, total = [], None
        for items, prepared, reference in inject_parts:
            itaps_ = taps_for(qwen, items, taps_index, device=device, chunk=len(items), image_token_id=image_token)
            terms = rl.trace_terms(rl.bank_of(decoder, prepared, itaps_), reference, prepared)
            term, whole = rl.injected_reward_term(terms, inject_coefficient)
            term.backward()
            values.append(torch.stack((whole, terms['actor_whole'].detach(), terms['reference_whole'])))
            total = term.detach() if total is None else total + term.detach()
            del itaps_, terms, term
        values = torch.cat(values, dim=1)
        return total, {'edits': int(values.shape[1]), 'coefficient': inject_coefficient,
                       'reward_weighted_log_prob': float(values[0].sum()), 'log_prob': float(values[1].sum()),
                       'reference_log_prob': float(values[2].sum()), 'seconds': time.perf_counter() - t0}

    def probe_measure(parts=None, heads=None):
        """The actor's laws on a probe against the frozen reference's (no gradient)."""
        parts = probe_parts if parts is None else parts
        heads = probe_heads if heads is None else heads
        t0 = time.perf_counter()
        actor.eval()
        scored = []
        with torch.no_grad():
            for items, prepared, reference in parts:
                ptaps = taps_for(qwen, items, taps_index, device=device, chunk=len(items), image_token_id=image_token)
                scored.append((rl.bank_of(decoder, prepared, ptaps), reference, prepared))
            out = rl.probe_stats(scored, heads, amounts_width=amounts_width)
            if width_monitor:
                out['width_ratio'] = narrow_module.width_ratio(scored, head_groups)
        out['seconds'] = time.perf_counter() - t0
        return out
    trainable = backbone_parameters + list(decoder.parameters())
    # EXPERIMENTAL (stress test): the brush-dab heads' own layers are the output layer and the value
    # projection of every head in ``dab_heads`` (the rows of the shared query embedding are not separable)
    decoder_named = list(decoder.named_parameters())
    dab_prefixes = tuple('%s.%d.' % (module, i) for module in ('output_heads', 'value_projection') for i in dab_heads)
    dab_named = [(n, p) for n, p in decoder_named if n.startswith(dab_prefixes)]
    dab_lr_scale = getattr(args, 'dab_lr_scale', None)
    dab_moment_floor = getattr(args, 'dab_moment_floor', None)
    if (dab_lr_scale is not None or dab_moment_floor is not None) and not dab_named:
        raise ValueError('no decoder parameter belongs to a brush-dab head (--group-heads %r)' % (group_text,))
    if dab_lr_scale is None:
        base_lrs = [decoder_lr, backbone_lr]
        optimizer = MasterAdamW(groups=[(list(decoder.parameters()), decoder_lr), (backbone_parameters, backbone_lr)],
                                betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    else:
        dab_ids = {id(p) for _, p in dab_named}
        decoder_named = [(n, p) for n, p in decoder_named if id(p) not in dab_ids] + dab_named
        base_lrs = [decoder_lr, decoder_lr * float(dab_lr_scale), backbone_lr]
        optimizer = MasterAdamW(groups=[([p for _, p in decoder_named if id(p) not in dab_ids], base_lrs[0]),
                                        ([p for _, p in dab_named], base_lrs[1]), (backbone_parameters, backbone_lr)],
                                betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        report['dab_lr_scale'] = {'scale': float(dab_lr_scale), 'learning_rate': base_lrs[1], 'tensors': len(dab_named),
                                  'parameters': int(sum(p.numel() for _, p in dab_named))}
    if int(getattr(args, 'init_moments', 0) or 0):
        if init_policy is None:
            raise ValueError('--init-moments needs --init-policy (its moments.pt)')
        t_m = time.monotonic()
        saved = torch.load(Path(init_policy) / 'moments.pt', map_location='cpu', mmap=True)   # copied to the device once
        named_d, named_b = saved['decoder'], saved['backbone']
        values = [named_d.get(n) for n, _ in decoder_named] + [named_b.get(n) for n, _ in backbone]   # optimizer order
        optimizer.load_second_moments(values, saved['steps'])
        report['init_moments'] = {'steps': int(saved['steps']), 'tensors_with_moments': sum(v is not None for v in values),
                                  'tensors': len(values), 'seconds': time.monotonic() - t_m}
        del saved, named_d, named_b, values
    if dab_moment_floor is not None:
        if not int(getattr(args, 'init_moments', 0) or 0):
            raise ValueError('--dab-moment-floor needs --init-moments (the floor is read from the carried moments)')
        moments = dict(zip([n for n, _ in decoder_named], optimizer.second_moments()[:len(decoder_named)]))
        dab_names = {n for n, _ in dab_named}
        flat = lambda names: torch.cat([moments[n].reshape(-1).float().cpu() for n in names if moments.get(n) is not None])
        others = flat([n for n in moments if n.startswith(('output_heads.', 'value_projection.')) and n not in dab_names])
        own = flat(sorted(dab_names))
        if not others.numel() or not own.numel():
            raise ValueError('--dab-moment-floor found no carried second moments for the heads\' own layers')
        floor = float(np.quantile(others.numpy(), float(dab_moment_floor)))
        optimizer.floor_second_moments([p for _, p in dab_named], floor)
        report['dab_moment_floor'] = {'quantile': float(dab_moment_floor), 'floor': floor, 'tensors': len(dab_named),
                                      'elements': int(own.numel()), 'elements_raised_share': float((own < floor).float().mean()),
                                      'dab_median_before': float(own.median()), 'other_heads_median': float(others.median()),
                                      'other_heads_elements': int(others.numel())}
        del moments, others, own
    if args.repairs:
        report['repair_context_check'] = photos.check_root_context(0)
        if not report['repair_context_check']:
            raise RuntimeError('context view builder does not reproduce the captured root tokens')
    sampler = Sampler(tables, decoder, seed=args.seed, max_rows=args.decoder_max_rows)
    if no_brush:
        sampler.masked = {tables.head_index[n]: cols for n, cols in masked_names.items()}
        if getattr(args, 'sft_anchor_records', None) is not None:
            raise ValueError('--no-brush cannot be combined with the SFT anchor (its human edits use brushes)')
    report['no_brush'] = {'masked': {n: list(c) for n, c in masked_names.items()}} if no_brush else None
    sampler.span = span
    report['sampler_stream'] = sampler.use_stream(bool(getattr(args, 'sampler_stream', 1)))
    boundary_sync = bool(getattr(args, 'boundary_sync', 0)) or not cuda
    report['boundary_sync'] = boundary_sync
    pending_loss = []           # (entry, pinned host scalar, event): read without a device sync
    kl_diag = bool(getattr(args, 'kl_diagnostics', 0))
    warm = int(getattr(args, 'lr_warmup_updates', 0) or 0)
    report.update(kl_diagnostics=kl_diag, lr_warmup_updates=warm)
    # Experimental penalty arms and tail diagnostics (measurement only). With the defaults
    # (sampled penalty, no reference floor, no diagnostics) none of this code runs.
    penalty = getattr(args, 'penalty', 'sampled') or 'sampled'
    sigma_floor = float(getattr(args, 'reference_sigma_floor', 0.) or 0.)
    d_clip = float(getattr(args, 'd_clip', 5.) or 5.)
    tail_diag = bool(getattr(args, 'tail_diagnostics', 0))
    grad_parts = tail_diag and bool(getattr(args, 'grad_parts', 1))
    if penalty not in rl.PENALTIES:
        raise ValueError('unknown penalty %r' % (penalty,))
    grouping = getattr(args, 'penalty_grouping', 'none') or 'none'
    if grouping != 'none' and penalty not in ('exact', 'exact_cross', 'latent'):
        raise ValueError('--penalty-grouping needs a per-decision penalty (exact, exact_cross or latent)')
    group_heads = dab_heads if grouping == 'dab' else None
    arm = penalty != 'sampled' or sigma_floor > 0 or tail_diag or bool(probe_parts) or reward_cap is not None \
        or inject_dir is not None or width_monitor
    if arm and not reuse_batch:
        raise ValueError('penalty arms and tail diagnostics need --reuse-batch 1')
    # host labels: attribution, sampled-brush counts, the width monitor's head groups
    labelled = tail_diag or bool(probe_parts) or width_monitor
    arm_options = dict(floor=sigma_floor or None, clip=d_clip if penalty == 'clip' else None,
                       exact=penalty.startswith('exact'), latent=penalty == 'latent', diagnostics=tail_diag)
    decoder_parameters = list(decoder.parameters())
    # ---- EXPERIMENTAL SFT anchor: supervised updates on training originals after every Nth RL update,
    # through the RL optimizer (its moments are shared: a stated deviation from the design's separate
    # optimizer states for the continuing updates)
    anchor_dir = getattr(args, 'sft_anchor_records', None)
    anchor_every = int(getattr(args, 'sft_anchor_every', 0) or 0) if anchor_dir is not None else 0
    anchor_updates = int(getattr(args, 'sft_anchor_updates', 2) or 0)
    anchor_iter = None
    if anchor_every and anchor_updates:
        if resume_path is not None:
            raise ValueError('the experimental SFT anchor has no resume support')
        anchor_count, anchor_items = hooks.anchor(meta)
        anchor_batch = int(getattr(args, 'sft_anchor_batch', 64) or 64)
        anchor_mb = int(getattr(args, 'sft_anchor_microbatch', 4) or 4)
        anchor_strata = getattr(args, 'sft_anchor_strata', None)
        if anchor_strata is not None:
            strata = json.loads(Path(anchor_strata).read_text())
            anchor_plan = rl.StratifiedPlan(anchor_count, (total_updates // anchor_every) * anchor_updates, anchor_batch,
                                            anchor_mb, strata['rare_cycle'], int(getattr(args, 'sft_anchor_rare', 16)))
        else:
            anchor_plan = Plan(anchor_count, (total_updates // anchor_every) * anchor_updates, anchor_batch, anchor_mb)
        anchor_iter = iter(anchor_items(anchor_plan, schema, image_token))
        anchor_per_update = -(-anchor_batch // anchor_mb)
        report['sft_anchor'] = {'records': anchor_count, 'every_rl_updates': anchor_every,
                                'sft_updates_per_slot': anchor_updates, 'batch': anchor_batch,
                                'microbatch': anchor_mb, 'planned_sft_updates': len(anchor_plan.denominators),
                                'optimizer': 'the RL optimizer (shared moments)',
                                'stratified': None if anchor_strata is None else {
                                    'file': str(anchor_strata), 'rare_per_batch': int(getattr(args, 'sft_anchor_rare', 16)),
                                    'rare_heads': strata.get('rare_heads'), 'rare_cycle_length': len(strata['rare_cycle'])},
                                'sft_updates_per_rl_update': anchor_updates / anchor_every}

    def anchor_step(update):
        """The SFT anchor updates that follow RL update ``update`` (None when it has none)."""
        if anchor_iter is None or (update + 1) % anchor_every:
            return None
        from .backbone import backbone_taps
        from .decoder import decoder_outputs, stage_nll, to_device
        t0 = time.perf_counter()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        losses = []
        for _ in range(anchor_updates):
            parts = []
            for _ in range(anchor_per_update):
                item = next(anchor_iter)
                hidden = backbone_taps(qwen, to_device(item['backbone'], device), taps_index)
                batch = to_device(item['decoder'], device)
                loss, _, _ = stage_nll(decoder_outputs(decoder, batch, hidden), batch)
                loss.backward()
                parts.append(loss.detach())
                del hidden, batch, loss
            optimizer.step()
            optimizer.zero_grad()
            losses.append(float(torch.stack(parts).sum()))
        return {'sft_updates': anchor_updates, 'losses': losses, 'seconds': time.perf_counter() - t0,
                'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.}

    def after_update(update, entry):
        """Experimental extras after an RL update (stepped or discarded): SFT anchor updates, then the probe."""
        anchored = None if scan_seeds else anchor_step(update)
        if anchored is not None:
            entry['sft_anchor'] = anchored
        if probe_parts:
            entry['probe'] = probe_measure()
        if probe2_parts:
            entry['probe2'] = probe_measure(probe2_parts, probe2_heads)
    report.update(penalty=penalty, reference_sigma_floor=sigma_floor, d_clip=d_clip if penalty == 'clip' else None,
                  tail_diagnostics=tail_diag, grad_parts=grad_parts, centre_bound=laws_module.CENTRE_BOUND,
                  penalty_grouping=grouping,
                  grouped_heads=[schema.heads[i].name for i in group_heads] if group_heads is not None else None,
                  scan_seeds=scan_seeds or None,
                  estimator='adopted' if penalty == 'sampled' and not sigma_floor and centre_bound is None
                  and anchor_iter is None and not replay_parts and not int(getattr(args, 'init_moments', 0) or 0)
                  and not scan_seeds and not no_brush and not inject_parts and grad_clip is None
                  and reward_cap is None and dab_lr_scale is None and dab_moment_floor is None
                  else 'experimental arm',
                  grad_clip_norm=grad_clip, dab_reward_cap=reward_cap[1] if reward_cap is not None else None,
                  beta_by_width=narrowing['widths'] if beta_by_width else None)
    report.update(plan=plan.kind, passes=passes, planned_updates=total_updates, block_updates=block_updates,
                  reference_scope=scope, blocks=[])
    if passes:
        report['corpus'] = rl.corpus_summary(len(plan.members), groups=args.groups, block_updates=block_updates,
                                             passes=passes)
    profile_from = max(0, total_updates - args.profile_updates)
    profiler = None
    cursor = 0
    parity_done = False
    checkpoint_every = getattr(args, 'checkpoint_every', 0)
    info = rl_checkpoint.run_info(records=len(records), groups=args.groups, adaptation=adaptation,
                                  backbone_lr=backbone_lr, decoder_lr=decoder_lr, rank=getattr(args, 'rank', None),
                                  beta=args.beta, seed=args.seed, repairs=bool(args.repairs),
                                  reference=reference_id, passes=passes, shuffle_seed=shuffle_seed,
                                  request_visits=json.loads(json.dumps(binding['config'])) if binding is not None
                                  else None,
                                  beta_by_width=narrowing['widths'] if beta_by_width else None,
                                  no_repeat_photo=no_repeat)
    start_update = 0
    if resume_path is not None:
        path = resume_path
        resume_changed = tuple(k for k in (getattr(args, 'resume_changed', None) or '').split(',') if k)
        changed = rl_checkpoint.changes(path, info, resume_changed)
        start_update, _ = rl_checkpoint.load(path, backbone=backbone, decoder=decoder, optimizer=optimizer,
                                             info=info, device=device, changed=resume_changed)
        report['resumed_from'] = {'path': str(path), 'update': start_update}
        if changed:
            report['resumed_from']['changed'] = changed
            print(json.dumps({'RESUME_CHANGED': changed, 'update': start_update}), flush=True)
    report['start_update'] = start_update
    if probe_parts:
        report['probe']['start'] = probe_measure()
    if probe2_parts:
        report['probe2']['start'] = probe_measure(probe2_parts, probe2_heads)
    if cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    block_state = {'first': start_update, 'stepped': 0, 'discarded': 0, 'repairs': 0, 'roots_failed': 0,
                   'utilities': []}

    def end_update(update, entry):
        """Block accounting, the block hook and checkpoints; runs for every
        update, stepped or held, so a block boundary is never skipped."""
        stepped = entry.get('status') != 'HELD_DISCARDED'
        block_state['stepped'] += stepped
        block_state['discarded'] += not stepped
        block_state['repairs'] += entry.get('repairs') or 0
        block_state['roots_failed'] += entry.get('roots_failed') or 0
        if entry.get('mean_utility') is not None:
            block_state['utilities'].append(entry['mean_utility'])
        boundary = rl.block_ends(update, total_updates, block_updates)
        if boundary:
            final = update + 1 == total_updates
            block = {'block': rl.block_of(update, block_updates), 'first_update': block_state['first'],
                     'last_update': update, 'final': final}
            # ---- BLOCK-BOUNDARY HOOK POINT (continuing updates, block checks, reflection: see Hooks.block_end)
            hook = getattr(hooks, 'block_end', None)
            result = hook({**block, 'actor': actor, 'decoder': decoder, 'optimizer': optimizer,
                           'report': report}) if hook is not None else None
            utilities = block_state['utilities']
            report['blocks'].append({**block, 'updates_with_step': block_state['stepped'],
                                     'updates_discarded': block_state['discarded'],
                                     'repairs': block_state['repairs'], 'roots_failed': block_state['roots_failed'],
                                     'mean_utility': sum(utilities) / len(utilities) if utilities else None,
                                     'hook': result})
            block_state.update(first=update + 1, stepped=0, discarded=0, repairs=0, roots_failed=0, utilities=[])
        extra = checkpoint_every and (update + 1) % checkpoint_every == 0
        if update + 1 == total_updates and not int(getattr(args, 'checkpoint_final', 1)):
            boundary = extra = False          # a check run that does not need its last checkpoint (49 GB)
        if checkpoint_dir is not None and (boundary or extra):
            t0 = time.monotonic()
            rl_checkpoint.save(checkpoint_dir, update=update + 1, cursor=update + 1, backbone=backbone,
                               decoder=decoder, optimizer=optimizer, info=info)
            entry['checkpoint_seconds'] = time.monotonic() - t0

    # ---- streaming (block scope): the next update's photo inputs are built on a side thread while
    # the current update runs, and dropped once their update is over
    prefetch_kinds = kinds if getattr(photos, 'repairs', None) else ('root',)

    def photo_inputs(indices):
        for i in indices:
            for kind in prefetch_kinds:
                photos.item(i, kind)
    executor = None
    fetch = None
    if streaming:
        from concurrent.futures import ThreadPoolExecutor
        executor = ThreadPoolExecutor(1, thread_name_prefix='rl-photo-inputs')
        if start_update < total_updates:
            fetch = executor.submit(photo_inputs, plan.ids(start_update))
    # ---- every update's entry goes to RL_UPDATES.jsonl as soon as the next update has started (its
    # interval is then known); RL_TIMING.json keeps all entries of a short run and the last
    # ``report_window`` of a long one, so writing it stays cheap over thousands of updates
    stats = {'intervals': [], 'peaks': [], 'discarded': 0}
    window = int(getattr(args, 'report_window', 0) or (200 if total_updates > 1000 else 0))
    updates_log = (args.out / 'RL_UPDATES.jsonl').open('a' if start_update else 'w')
    report.update(updates_log='RL_UPDATES.jsonl', report_window=window or None)
    previous = [None]
    block_setup = [0.]

    def finalize(entry, next_start, next_setup):
        for k, (e_, host_loss, event) in enumerate(pending_loss):
            if e_ is entry:
                event.synchronize()
                e_['loss'] = float(host_loss)
                if stops is not None:
                    stops.loss(e_['update'], e_['loss'])
                del pending_loss[k]
                break
        # update-to-update interval: the throughput metric (no host sync needed); a block's
        # reference-cache build before the next update is reported on its own
        entry['interval_seconds'] = next_start - entry['start_time'] - entry['parity_seconds'] - next_setup
        if entry.get('status') == 'HELD_DISCARDED':
            stats['discarded'] += 1
        else:
            stats['intervals'].append((entry['update'], entry['interval_seconds'], entry.get('cpu_utilization')))
        if 'peak_allocated_gib' in entry:
            stats['peaks'].append(entry['peak_allocated_gib'])
        updates_log.write(json.dumps(entry, default=str) + '\n')
        updates_log.flush()

    def record(update, entry):
        entry['block_setup_seconds'] = block_setup[0]
        if previous[0] is not None:
            finalize(previous[0], entry['start_time'], block_setup[0])
        previous[0] = entry
        report['updates'].append(entry)
        if window and len(report['updates']) > window:
            del report['updates'][:-window]
        if streaming and forget is not None:
            forget(plan.ids(update + 1) if update + 1 < total_updates else ())

    def visit_kinds_of(ids):
        """With --request-visits: how many of an update's visits are of each kind (role/wording style)."""
        if binding is None:
            return None
        counts = collections.Counter(visits_module.kind_of(binding['entries'][i]) for i in ids)
        return dict(sorted(counts.items()))

    # ---- automatic stops (--auto-stop): the limits of the full run, checked after every update
    stops = None
    if int(getattr(args, 'auto_stop', 0) or 0):
        from . import rl_stops
        stops = rl_stops.Stops(rl_stops.load_limits(getattr(args, 'auto_stop_limits', None)),
                               probe_heads={name: list(report[name]['heads']) for name in ('probe', 'probe2')
                                            if name in report and isinstance(report[name], dict)
                                            and 'heads' in report[name]})
        report['auto_stop'] = {'limits': stops.limits, 'probe_heads': stops.probe_heads}
    elif getattr(args, 'auto_stop_limits', None) is not None:
        raise ValueError('--auto-stop-limits needs --auto-stop 1')
    report['stopped'] = None

    def checked(update, entry):
        """The automatic stops' reading of a finished update. True when the run stops here."""
        if stops is None:
            return False
        verdict = stops.check(entry)
        if verdict['warn'] or verdict['stop']:
            entry['auto_stop'] = verdict
        if verdict['warn']:
            print(json.dumps({'WARNING': verdict['warn'], 'update': update}), flush=True)
        if verdict['stop']:
            print(json.dumps({'STOP': verdict['stop'], 'update': update}), flush=True)
        return bool(verdict['stop'])

    def stop_run(update, entry):
        """Save (unless a loss was not finite, or this update's checkpoint is already written) and say why."""
        from . import rl_stops
        reasons = entry['auto_stop']['stop']
        saved = None
        if checkpoint_dir is not None:
            if 'checkpoint_seconds' in entry:
                saved = str(Path(checkpoint_dir) / ('update_%06d' % (update + 1)))
            elif rl_stops.weights_usable(reasons):
                t0 = time.monotonic()
                saved = str(rl_checkpoint.save(checkpoint_dir, update=update + 1, cursor=update + 1,
                                               backbone=backbone, decoder=decoder, optimizer=optimizer, info=info,
                                               keep=3))       # the two kept before a stop stay
                entry['checkpoint_seconds'] = time.monotonic() - t0
        path = rl_stops.write_stop(args.out, update=update, stops=reasons, checkpoint=saved, limits=stops.limits)
        report['stopped'] = {'after_update': update, 'reasons': reasons, 'checkpoint': saved, 'file': path.name}

    recycle = int(getattr(args, 'pool_recycle_updates', 0) or 0)
    report['pool_recycle_updates'] = recycle or None
    recycle_seconds = 0.
    balance = bool(getattr(args, 'pool_balance', 0))
    timeline_on = bool(getattr(args, 'timeline', 0))
    timing_every = max(1, int(getattr(args, 'timing_every', 1) or 1))
    stream = reward_run is not None and reward_run.stream
    stream_eager = int(getattr(args, 'reward_stream_eager', 0) or 0) or None
    replay_early = bool(getattr(args, 'replay_early', 0)) and bool(replay_parts) and not scan_seeds
    report['replay_early'] = replay_early
    report.update(pool_balance=balance, timing_every=timing_every)

    def pool_keys(ids):
        return ['p%d' % i for i in ids]

    def deal(u):
        """--pool-balance: update u's photos over the workers, in visit order. Dealt once per pool: the
        prepare-ahead of the update before and the update itself must find a photo on the same worker."""
        if balance and hasattr(pool, 'assign'):
            pool.assign(pool_keys(plan.ids(0 if scan_seeds else u)), tag=u)
    for update in range(start_update, total_updates):
        block_setup[0] = 0.
        if recycle and update > start_update and (update - start_update) % recycle == 0:
            # between updates: every result the trainer uses has been read; unfinished delivery
            # renders of earlier updates (low priority, results unused) are dropped with the old pool
            t_pool = time.perf_counter()
            pool.close()
            pool = hooks.pool(rows, len(records))
            recycle_seconds = time.perf_counter() - t_pool
        if streaming:
            t_block = time.perf_counter()
            if fetch is not None:
                fetch.result()                # this update's photo inputs, built during the previous update
                fetch = None
            if reference_mode != 'live' and rl.block_of(update, block_updates) != cache_block:
                # block boundary: the frozen-reference memory of the next block's photos
                sync()
                cache_block = rl.block_of(update, block_updates)
                reference_memory = None       # release the previous block's store first
                reference_memory, built = build_reference(block_photos(cache_block), swap=True,
                                                          keep=plan.ids(update))
                report['reference_blocks'].append(dict(built, block=cache_block, before_update=update))
            if update + 1 < total_updates:
                fetch = executor.submit(photo_inputs, plan.ids(update + 1))
            block_setup[0] = time.perf_counter() - t_block
        if update == profile_from and args.profile_updates:
            sync()
            activities = [torch.profiler.ProfilerActivity.CUDA]
            if attribute:
                activities.append(torch.profiler.ProfilerActivity.CPU)
            profiler = torch.profiler.profile(activities=activities)
            profiler.__enter__()
            window_start = time.perf_counter()
            window_cpu = cpu_times()
            window_process = time.process_time()
        if boundary_sync:
            sync()
        update_cpu, update_process = cpu_times(), time.process_time()
        if scan_seeds:
            sampler.seed = scan_seeds[update]      # the first batch of this seed, from the unchanged policy
            sampler.reseed(0)
        else:
            sampler.reseed(update)
        started = time.perf_counter()
        started_wall = time.time()
        phases = collections.OrderedDict()
        mark = [started]
        # --timeline: seconds from this update's start
        tl = {'rollout_end': {}, 'final_seen': {}, 'reference': [], 'actor': [], 'waits': []} if timeline_on else None

        def stamp():
            return round(time.perf_counter() - started, 4)

        def tick(name):
            now = time.perf_counter()
            phases[name] = phases.get(name, 0.) + now - mark[0]
            mark[0] = now
        group_ids = plan.ids(0 if scan_seeds else update)
        with span('host_inputs'):
            deal(update)
            if getattr(args, 'prepare_ahead', True):
                pool.prepare(pool_keys(group_ids))      # idempotent per worker cache
                if update + 1 < total_updates and not scan_seeds:
                    # next update's photos, whenever a worker has nothing urgent
                    deal(update + 1)
                    pool.prepare(pool_keys(plan.ids(update + 1)), low=True)
            root_items = [photos.item(i) for i in group_ids]
        tick('host_inputs')
        actor.eval()
        with span('rollout_backbone'), torch.no_grad():
            taps = taps_for(qwen, root_items, taps_index, device=device, chunk=args.backbone_chunk,
                            image_token_id=image_token)
        tick('rollout_backbone_enqueue')
        G = len(group_ids)                # the last update of a pass can be partial
        waves = max(1, getattr(args, 'waves', 1))
        wave_of = [g * waves // G for g in range(G)]
        logs = [engine.Log('u%d_g%d_r%d' % (update, g, r)) for g in range(G) for r in range(4)]
        index_of = {id(log): i for i, log in enumerate(logs)}
        finals, results = {}, {}
        repair_of = {}            # root index -> repair rollout index (in rlogs)
        rlogs, rfinals = [], {}
        repair_items, repair_key = [], {}
        sampler.rounds = []
        for key in sampler.timing:
            sampler.timing[key] = 0.
        state = {'held': set(), 'held_repairs': set()}

        renders = []

        def submit_final(photo, program, name=None):
            key = 'p%d' % photo
            if reward_run is not None:
                payload = {'program': program, 'final_sha256': rows[photo]['final_sha256']}
                if reward_run.full:           # what to measure on this render, and where to put it for the scorers
                    payload.update(changes=reward_run.changes(rows[photo]['pair_id']), image_name=name)
                return pool.submit('final_reward', key, payload, low=True)
            if getattr(args, 'reward_needs_render', False):
                return pool.submit('final', key, program, low=True)
            # status (engineering reward) first; native delivery render off the critical path
            handle = pool.submit('validate', key, program)
            renders.append((key, program, handle))
            return handle

        def on_done(st):
            log = st['done']
            if id(log) in index_of:
                i = index_of[id(log)]
                if tl is not None:
                    tl['rollout_end'][i] = stamp()
                if log.terminal == 'held':
                    state['held'].add(i // 4)
                elif log.terminal == 'pending_validation':
                    finals[i] = submit_final(group_ids[i // 4], log.program, 'u%06d_r%04d' % (update, i))
            else:
                k = st['repair_index']
                if log.terminal == 'held':
                    state['held_repairs'].add(k)
                elif log.terminal == 'pending_validation':
                    rfinals[k] = submit_final(group_ids[st['group']], log.program, 'u%06d_k%04d' % (update, k))

        def rasterize(block, structural):
            g = block if block < G else repair_items[block - G][0]
            return pool.submit('raster', 'p%d' % group_ids[g], structural)
        runner = RolloutRunner(sampler, taps, [int(it['input_ids'].shape[0]) for it in root_items],
                               rasterize=rasterize, on_done=on_done)
        runner.add([{'gen': engine.rollout(tables, log), 'log': log, 'block': i // 4, 'wave': wave_of[i // 4]}
                    for i, log in enumerate(logs)])

        def root_terminal(i):
            """Root i's log with its terminal resolved from the pool's result (blocks until it is in)."""
            log = logs[i]
            if i in finals:
                if not isinstance(finals[i], dict):
                    finals[i] = finals[i].result()
                log.terminal = 'invalid' if finals[i]['reason'] else 'complete'
                log.invalid_reason = finals[i]['reason']
            return log

        def reward_root(j):
            """--reward similarity: what the reward needs of root j, or None while its result is not in."""
            if logs[j].terminal is None or (j in finals and not ready(finals[j])):
                return None
            log, index = root_terminal(j), int(group_ids[j // 4])
            record = records[index]
            visit = photos.visit(record) if getattr(photos, 'visits', None) is not None else None
            text = photos.request_text(record) if hasattr(photos, 'request_text') else None
            label = reward_run.label(record.get('pair_id')) if reward_run.full else \
                pool_reward.label_for(record.get('pair_id'), visit, text)
            return {'terminal': log.terminal, 'invalid_reason': log.invalid_reason,
                    'final': finals[j] if isinstance(finals.get(j), dict) else None,
                    'label': label,
                    'extra': {'record_index': index, 'final_sha256': rows[index].get('final_sha256'),
                              'decisions': len(log.decisions),
                              'scan_seed': scan_seeds[update] if scan_seeds else None}}

        reward_update = reward_run.begin_update(update, G, reward_root) if reward_run is not None else None

        def root_utility(i):
            log = root_terminal(i)
            # ================================================================================
            # REWARD HOOK POINT: the ONE place a real reward's value for a sampled edit is supplied.
            # Default (--reward valid) it is the placeholder: 1 for a complete valid program, 0
            # otherwise (invalid, stopped). With --reward similarity it is the similarity-only reward
            # of training/fast/reward/ (pool_reward.py): the pool worker measures the final render
            # against the pair's comparison image and the value is scored here from those raw parts
            # (reward_update, built just above). The full reward of the plan of record (checks, judge,
            # Cwupid) is NOT wired.
            # What is at hand here, for root i of this update:
            #   log = logs[i]                    the edit: log.program (None unless it completed), its
            #                                    terminal ('complete' / 'invalid' / 'stopped') and decisions
            #   group_ids[i // 4]                the record index of its photo; records[...] is the record,
            #                                    rows[...] its manifest row (pair_id, before_sha256)
            #   photos.visit(records[...])       with --request-visits, the visit: request text, role,
            #                                    wording style. The reward's own label inputs (the full
            #                                    visit row, the pair's measured edit facts) are in the
            #                                    labeling export under the same pair_id; the trainer keeps
            #                                    only the request and its kind in memory
            #   finals[i]                        the render pool's result for the program: {'reason': None
            #                                    or why it is invalid, 'utility', 'rendered', ...}
            # NOT at hand: the rendered pixels. They exist only inside the pool worker (pool._final,
            # with --reward-needs-render; pool._render otherwise), which returns a status and a mean,
            # no image. A reward that scores the image therefore has to run in the worker and come
            # back in the result (finals[i]), or the pool has to return the image.
            # Whatever replaces the line below must return one float per root and be a pure function
            # of the root: it is called more than once per root (learning pass, repairs, diagnostics,
            # the update's entry). The four roots of a photo are compared with each other
            # (leave-one-out baseline), so only differences within a photo matter. repair_utility
            # below is the same hook for a repair attempt.
            # ================================================================================
            if reward_update is not None:
                return reward_update.utility(i)
            return 1. if log.terminal == 'complete' else 0.

        def dump_traces():
            """DIAGNOSTIC (--dump-traces): the editor's own traces of this update, saved as injectable
            records. A trace's decision arrays are compile_log's; its root context is the photo view
            of its photo's record and the prompt tokens of the root item it was sampled in (the
            request-only initial turn, not the record's captured ids)."""
            dumped = {'events': [], 'terminals': [], 'saved': []}
            programs_dir = getattr(args, 'dump_programs', None)
            if programs_dir is not None:
                Path(programs_dir).mkdir(parents=True, exist_ok=True)
                rows_out = []
                for i, log in enumerate(logs):
                    base = records[group_ids[i // 4]]
                    utility = root_utility(i)  # resolves the native validator before recording status
                    rows_out.append({'rollout': i, 'group': i // 4, 'root': i % 4,
                                     'record_index': int(group_ids[i // 4]), 'pair_id': base.get('pair_id'),
                                     'scan_seed': scan_seeds[update], 'terminal': log.terminal,
                                     'invalid_reason': log.invalid_reason, 'utility': utility,
                                     'decisions': len(log.decisions), 'program': log.program,
                                     'request': photos.request_text(base) if hasattr(photos, 'request_text') else None})
                (Path(programs_dir) / ('programs_%03d.json' % update)).write_text(json.dumps(rows_out, default=str))
            for i, log in enumerate(logs):
                base = records[group_ids[i // 4]]
                compiled = engine.compile_log(tables, log, pair_id=base.get('pair_id'))
                n = rl.head_events(compiled, dump_match)
                utility = root_utility(i)
                dumped['events'].append(n)
                dumped['terminals'].append(log.terminal)
                if n < dump_min or log.terminal == 'held':
                    continue
                context = {'view_png': base['view_png']} if 'view_png' in base else {}
                root = root_items[i // 4]
                for k, dtype in (('input_ids', np.int32), ('mm_token_type_ids', np.int8)):
                    if k in root:
                        context[k] = root[k].cpu().numpy().astype(base[k].dtype if k in base else dtype)
                compiled.update(context)
                compiled['sampled'] = {'scan_seed': scan_seeds[update], 'update': update, 'group': i // 4,
                                       'root': i % 4, 'record_index': int(group_ids[i // 4]),
                                       'pair_id': base.get('pair_id'), 'terminal': log.terminal,
                                       'invalid_reason': log.invalid_reason, 'utility': utility,
                                       'events_of_heads': n, 'heads': dump_match, 'decisions': len(log.decisions)}
                (Path(dump_dir) / ('%03d_%03d.pkl' % (update, i))).write_bytes(pickle.dumps(compiled))
                dumped['saved'].append(i)
            return dumped

        def ready(handle):
            return isinstance(handle, dict) or handle.ready()

        def unit_reads(w):
            """The roots whose rewards unit w's actor pass reads (a control run reads another photo's)."""
            return [4 * s_ + r for g in wave_groups[w] for s_ in reward_update.groups_read(g) for r in range(4)]

        # learning units: microbatches of groups, each scheduled as soon as its
        # rollouts (reference pass) and rewards (actor pass) are ready
        mb = args.microbatch_groups
        wave_groups = [list(range(start, min(start + mb, G))) for start in range(0, G, mb)]
        units = len(wave_groups)
        stage_of = ['rollout'] * units     # rollout -> reference -> actor -> done
        ref_cache, numerators, learn_parts, kl_parts = {}, [], [], []
        tail_parts, repair_tail, part_grads = [], [], {'reward': None, 'penalty': None}
        sampled_widths = narrow_module.WidthStats(head_groups) if width_monitor else None
        brush = {'root_decisions': 0, 'root_traces': 0, 'repair_decisions': 0, 'repair_traces': 0}

        def accumulate_parts(reward, penalty_part):
            """Decoder gradient of the reward part and of the penalty part, summed over the update."""
            for name, value in (('reward', reward), ('penalty', penalty_part)):
                grads = torch.autograd.grad(value, decoder_parameters, retain_graph=True, allow_unused=True)
                if part_grads[name] is None:
                    part_grads[name] = [None if g is None else g.detach().float().clone() for g in grads]
                else:
                    for k, g in enumerate(grads):
                        if g is None:
                            continue
                        if part_grads[name][k] is None:
                            part_grads[name][k] = g.detach().float().clone()
                        else:
                            part_grads[name][k] += g.detach().float()

        def reference_bank(prepared, keys, taps_of):
            with torch.no_grad():
                if reference_memory is not None:
                    return rl.bank_of(reference_decoder, prepared, None, projected=reference_memory.get(keys))
                return rl.bank_of(reference_decoder, prepared, taps_of())
        learn_whole = {}
        timing = collections.defaultdict(float)
        hold_policy = getattr(args, 'hold_policy', 'discard_update')

        def roots_done(w):
            return all(logs[4 * g + r].terminal is not None for g in wave_groups[w] for r in range(4))

        def roots_final(w):
            if reward_update is not None and reward_update.control:
                # control run: a photo is paid another photo's rewards, so that photo's results must be in too
                read = {s for g in wave_groups[w] for s in reward_update.groups_read(g)}
                return all(logs[4 * g + r].terminal is not None and (4 * g + r not in finals or ready(finals[4 * g + r]))
                           for g in read for r in range(4))
            return all(ready(finals[4 * g + r]) for g in wave_groups[w] for r in range(4) if 4 * g + r in finals)

        # ---- repairs: each failed root starts its repair as soon as its failure is
        # known (stopped/invalid at trace end, invalid at validation); repair
        # learning is separate from root learning (the G4 numerator is a sum)
        resolved, repair_queue, repair_learned, failed_roots = set(), [], set(), set()
        root_of = {}

        def resolve_roots():
            for i, log in enumerate(logs):
                if i in resolved or log.terminal is None:
                    continue
                if log.terminal == 'held' or i // 4 in state['held']:
                    resolved.add(i)
                    continue
                if i in finals and not ready(finals[i]):
                    continue
                resolved.add(i)
                root_terminal(i)          # resolves the terminal ('complete' / 'invalid' / 'stopped')
                if rl.root_failed(log.terminal):
                    failed_roots.add(i)
                    if args.repairs:      # one repair for every failed root, none for a root that passed
                        repair_queue.append(i)

        def start_pending_repairs():
            pending = [i for i in repair_queue if i // 4 not in state['held']]
            repair_queue.clear()
            if not pending:
                return False
            new = []
            for i in pending:
                key = (group_ids[i // 4], rl.repair_reason(logs[i].terminal))
                if key not in repair_key:
                    repair_key[key] = len(repair_items)
                    repair_items.append((i // 4, photos.item(*key), key))
                    new.append(repair_items[-1][1])
                repair_of[i] = len(rlogs)
                root_of[len(rlogs)] = i
                rlogs.append(engine.Log('u%d_repair%d' % (update, i)))
            if new:
                with torch.no_grad():
                    rtaps = taps_for(qwen, new, taps_index, device=device, chunk=args.backbone_chunk,
                                     image_token_id=image_token)
                runner.add_blocks(rtaps, [int(it['input_ids'].shape[0]) for it in new])
            runner.add([{'gen': engine.rollout(tables, rlogs[repair_of[i]]), 'log': rlogs[repair_of[i]],
                         'block': G + repair_key[(group_ids[i // 4], logs[i].terminal)], 'group': i // 4,
                         'repair_index': repair_of[i]} for i in pending], wave=runner.active)
            return True

        def repair_excluded(k):
            return rlogs[k].terminal == 'held' or root_of[k] // 4 in state['held']

        def repair_ready(k):
            return rlogs[k].terminal is not None and (k not in rfinals or ready(rfinals[k]))

        def microbatches(w):
            kept = [g for g in wave_groups[w] if g not in state['held']]
            return [kept] if kept else []

        def batch_of(gs):
            keys, recs, blocks, repairs = [], [], [], []
            for g in gs:
                keys.append(('root', g))
                recs.extend(engine.compile_log(tables, logs[4 * g + r]) for r in range(4))
                blocks.extend([len(keys) - 1] * 4)
            items = [root_items[k[1]] for k in keys]
            return recs, blocks, items, repairs

        root_offsets = np.concatenate(([0], np.cumsum([int(it['input_ids'].shape[0]) for it in root_items])))
        ref_root = {}           # group -> reference taps of its root context (frozen: photo only)

        def reference_backbone(gs):
            todo = [g for g in gs if g not in ref_root]
            if not todo or reference_memory is not None:
                return
            with torch.no_grad():
                out = taps_for(reference_qwen, [root_items[g] for g in todo], taps_index, device=device,
                               chunk=args.backbone_chunk, image_token_id=image_token)
            offsets = np.concatenate(([0], np.cumsum([int(root_items[g]['input_ids'].shape[0]) for g in todo])))
            for k, g in enumerate(todo):
                ref_root[g] = [t[offsets[k]:offsets[k + 1]] for t in out]

        filler = [] if reference_memory is not None else \
            [list(range(start, min(start + args.backbone_chunk, G))) for start in range(0, G, args.backbone_chunk)]

        def reference_task(w):
            t0 = time.perf_counter()
            for gs in microbatches(w):
                recs, blocks, items, repairs = batch_of(gs)
                tokens = [int(it['input_ids'].shape[0]) for it in items]
                reference_backbone(gs)
                if arm:
                    prepared = rl.prepare(recs, blocks, tokens, schema, device, kl_atoms=True, labels=labelled,
                                          group_heads=group_heads, reward_cap=reward_cap, width_scale=width_scale)
                    if 'census_host' in prepared:
                        n, t = rl.head_decisions(prepared, dab_heads)
                        brush['root_decisions'] += n
                        brush['root_traces'] += t
                    bank = reference_bank(prepared, [(group_ids[g], 'root') for g in gs],
                                          lambda: [torch.cat([ref_root[g][k] for g in gs])
                                                   for k in range(len(taps_index))])
                    ref_cache[tuple(gs)] = (recs, blocks, items, tokens, repairs, bank, None, prepared)
                    continue
                prepared = rl.prepare(recs, blocks, tokens, schema, device) if reuse_batch else None
                with torch.no_grad():
                    if reference_memory is not None:
                        scored = rl.score(reference_decoder, recs, blocks, tokens, schema, None,
                                          projected=reference_memory.get([(group_ids[g], 'root') for g in gs]),
                                          return_kinds=kl_diag, prepared=prepared)
                    else:
                        parts = [ref_root[g] for g in gs]
                        rtaps = [torch.cat([p[k] for p in parts]) for k in range(len(taps_index))]
                        scored = rl.score(reference_decoder, recs, blocks, tokens, schema, rtaps, return_kinds=kl_diag,
                                          prepared=prepared)
                    ref_whole = scored[0]
                ref_cache[tuple(gs)] = (recs, blocks, items, tokens, repairs, ref_whole,
                                        scored[2] if kl_diag else None, prepared)
            timing['reference_enqueue_seconds'] += time.perf_counter() - t0

        def actor_task(w):
            t0 = time.perf_counter()
            for gs in microbatches(w):
                recs, blocks, items, tokens, repairs, ref_whole, ref_kind, prepared = ref_cache.pop(tuple(gs))
                atap = taps_for(qwen, items, taps_index, device=device, chunk=len(items), image_token_id=image_token)
                if arm:
                    # ref_whole holds the frozen reference's bank here
                    actor_bank = rl.bank_of(decoder, prepared, atap)
                    if sampled_widths is not None:
                        sampled_widths.add(actor_bank.detach(), ref_whole, prepared)
                    terms = rl.trace_terms(actor_bank, ref_whole, prepared, **arm_options)
                    del actor_bank
                    utility = torch.tensor([[root_utility(4 * g + r) for r in range(4)] for g in gs],
                                           dtype=torch.float64).to(device, non_blocking=True)
                    reward, penalty_part, parts = rl.penalized_root_parts(terms, utility, beta=args.beta,
                                                                          penalty=penalty)
                    numerator = reward + penalty_part
                    if grad_parts:
                        accumulate_parts(reward, penalty_part)
                    numerator.backward()
                    numerators.append(numerator.detach())
                    actor_whole, true_reference = terms['actor_whole'].detach(), terms['reference_whole']
                    learn_parts.append((gs, actor_whole, true_reference))
                    if kl_diag or tail_diag:
                        kl_parts.append((gs, actor_whole - true_reference, terms['d_kind'], terms['n_kind']))
                    if tail_diag:
                        p_trace = parts['p'].reshape(-1)
                        # everything the arm's loss holds a trace to: the part inside q plus, for the
                        # exact/latent arms, the per-decision KL sum added to the loss
                        p_loss = p_trace + terms['exact_kl'].detach() if penalty in ('exact', 'latent') else p_trace
                        tail_parts.append({'d': actor_whole - true_reference, 'p': p_trace, 'p_loss': p_loss,
                                           'kl': terms['exact_kl_true'], 'kl_arm': terms['exact_kl'].detach(),
                                           'a_u': parts['advantage_reward'].reshape(-1),
                                           'a_p': parts['advantage_penalty'].reshape(-1),
                                           'dmax': terms['decision_abs_max'], 'dover': terms['decision_over_100'],
                                           'attribution': terms.get('attribution')})
                    del atap, terms, numerator, reward, penalty_part
                    continue
                scored = rl.score(decoder, recs, blocks, tokens, schema, atap, return_kinds=kl_diag, prepared=prepared)
                actor_whole = scored[0]
                if kl_diag:
                    kl_parts.append((gs, (actor_whole - ref_whole).detach(), scored[2] - ref_kind, scored[3]))
                groups = [rl.Group(block=0, roots=[], utilities=[root_utility(4 * g + r) for r in range(4)])
                          for g in gs]
                # unnormalized G4 numerator (denominator applied to the summed gradients)
                numerator, parts = rl.microbatch_loss(groups, actor_whole, ref_whole, beta=args.beta,
                                                      reduction_weight=1., denominator=1.)
                numerator.backward()
                numerators.append(numerator.detach())
                learn_parts.append((gs, actor_whole.detach(), ref_whole))
                del atap, actor_whole, numerator
            timing['actor_enqueue_seconds'] += time.perf_counter() - t0

        def repair_utility(k):
            log = rlogs[k]
            if k in rfinals:
                if not isinstance(rfinals[k], dict):
                    rfinals[k] = rfinals[k].result()
                log.terminal = 'invalid' if rfinals[k]['reason'] else 'complete'
            if reward_update is not None:      # the same hook for a repair attempt (never shuffled)
                root = reward_root(root_of[k])
                return reward_update.repair_utility(k, dict(root, terminal=log.terminal, invalid_reason=None,
                                                            final=rfinals.get(k) if isinstance(rfinals.get(k), dict) else None))
            return 1. if log.terminal == 'complete' else 0.

        def repair_task(ks):
            """Reference + actor pass over completed repairs; conditional repair numerator."""
            t0 = time.perf_counter()
            keys, recs, blocks = [], [], []
            for k in ks:
                i = root_of[k]
                key = repair_key[(group_ids[i // 4], logs[i].terminal)]
                if key not in keys:
                    keys.append(key)
                recs.append(engine.compile_log(tables, rlogs[k]))
                blocks.append(keys.index(key))
            items = [repair_items[key][1] for key in keys]
            tokens = [int(it['input_ids'].shape[0]) for it in items]
            if arm:
                prepared = rl.prepare(recs, blocks, tokens, schema, device, kl_atoms=True, labels=labelled,
                                      group_heads=group_heads, reward_cap=reward_cap, width_scale=width_scale)
                if 'census_host' in prepared:
                    n, t = rl.head_decisions(prepared, dab_heads)
                    brush['repair_decisions'] += n
                    brush['repair_traces'] += t
                bank = reference_bank(prepared, [repair_items[key][2] for key in keys],
                                      lambda: taps_for(reference_qwen, items, taps_index, device=device,
                                                       chunk=len(items), image_token_id=image_token))
                atap = taps_for(qwen, items, taps_index, device=device, chunk=len(items), image_token_id=image_token)
                terms = rl.trace_terms(rl.bank_of(decoder, prepared, atap), bank, prepared, **arm_options)
                repair_u = torch.tensor([repair_utility(k) for k in ks],
                                        dtype=torch.float64).to(device, non_blocking=True)
                initial_u = torch.tensor([root_utility(root_of[k]) for k in ks],
                                         dtype=torch.float64).to(device, non_blocking=True)
                reward, penalty_part, parts = rl.penalized_repair_parts(terms, repair_u, initial_u, beta=args.beta,
                                                                        penalty=penalty)
                numerator = reward + penalty_part
                if grad_parts:
                    accumulate_parts(reward, penalty_part)
                numerator.backward()
                numerators.append(numerator.detach())
                repair_learned.update(ks)
                if tail_diag:
                    repair_tail.append({'d': (terms['actor_whole'] - terms['reference_whole']).detach(),
                                        'p': parts['p'], 'kl': terms['exact_kl_true']})
                timing['repair_learning_enqueue_seconds'] += time.perf_counter() - t0
                return
            prepared = rl.prepare(recs, blocks, tokens, schema, device) if reuse_batch else None
            with torch.no_grad():
                if reference_memory is not None:
                    ref_whole, _ = rl.score(reference_decoder, recs, blocks, tokens, schema, None, prepared=prepared,
                                            projected=reference_memory.get([repair_items[key][2] for key in keys]))
                else:
                    rtaps = taps_for(reference_qwen, items, taps_index, device=device, chunk=len(items),
                                     image_token_id=image_token)
                    ref_whole, _ = rl.score(reference_decoder, recs, blocks, tokens, schema, rtaps, prepared=prepared)
            atap = taps_for(qwen, items, taps_index, device=device, chunk=len(items), image_token_id=image_token)
            actor_whole, _ = rl.score(decoder, recs, blocks, tokens, schema, atap, prepared=prepared)
            repair_u = torch.tensor([repair_utility(k) for k in ks], dtype=torch.float64).to(device, non_blocking=True)
            initial_u = torch.tensor([root_utility(root_of[k]) for k in ks],
                                     dtype=torch.float64).to(device, non_blocking=True)
            mean, _ = rl.repair_loss(actor_whole, ref_whole, repair_u, initial_u, beta=args.beta)
            numerator = len(ks) * mean            # original: repair_count * repair_mean, weight 1
            numerator.backward()
            numerators.append(numerator.detach())
            repair_learned.update(ks)
            timing['repair_learning_enqueue_seconds'] += time.perf_counter() - t0

        def repair_learning(force):
            todo = [k for k in range(len(rlogs)) if k not in repair_learned and not repair_excluded(k)
                    and repair_ready(k)]
            rmb = getattr(args, 'repair_microbatch', 8)
            if not todo or (len(todo) < rmb and not force):
                return False
            for start in range(0, len(todo), rmb):
                repair_task(todo[start:start + rmb])
            return True

        discard = False
        replay_queued = None               # --replay-early: this update's replay passes, queued in a wait
        while True:
            if (state['held'] or state['held_repairs']) and hold_policy == 'discard_update':
                discard = True
            if dump_dir is not None:
                discard = True          # sample only: rollouts and their validation, no learning pass
            progressed = False
            with span('resolve_and_repair_start'):
                resolve_roots()
                if not discard and start_pending_repairs():
                    progressed = True
            if tl is not None:
                for i in finals:
                    if i not in tl['final_seen'] and ready(finals[i]):
                        tl['final_seen'][i] = stamp()
            if stream:
                # --reward-stream: read the model batches the card has finished, and queue one when a
                # unit's results are all in (its actor pass waits for nothing else). A scan (no learning
                # pass) queues a batch whenever 32 results are in.
                need = [] if discard else [j for w in range(units) if stage_of[w] == 'reference' and roots_final(w)
                                           for j in unit_reads(w)]
                with span('reward_models'):
                    if reward_update.pump(len(logs), need, eager=32 if discard else stream_eager):
                        progressed = True
            for w in range(units):
                if discard:
                    break
                if stage_of[w] == 'rollout' and roots_done(w):
                    t_task = stamp() if tl is not None else None
                    with span('reference'):
                        reference_task(w)
                    stage_of[w] = 'reference'
                    progressed = True
                    if tl is not None:
                        tl['reference'].append((w, t_task, stamp()))
                elif stage_of[w] == 'reference' and roots_final(w) and \
                        (not stream or reward_update.models_in(unit_reads(w))):
                    t_task = stamp() if tl is not None else None
                    with span('actor'):
                        actor_task(w)
                    stage_of[w] = 'done'
                    progressed = True
                    if tl is not None:
                        tl['actor'].append((w, t_task, stamp()))
            all_resolved = len(resolved) == len(logs) and not repair_queue
            if not discard and args.repairs:
                with span('repair_learning'):
                    if repair_learning(force=all_resolved and not runner.pending()):
                        progressed = True
            if runner.pending():
                progressed = runner.step(block=False) or progressed
            repairs_left = [k for k in range(len(rlogs)) if k not in repair_learned and not repair_excluded(k)]
            if discard and not runner.pending():
                break
            if (all(s_ == 'done' for s_ in stage_of) and all_resolved and not runner.pending()
                    and not repairs_left):
                break
            if not progressed and filler and runner.pending():
                # the GPU would idle while rasters render: frozen-reference backbone passes
                t0 = time.perf_counter()
                with span('reference_filler'):
                    reference_backbone(filler.pop(0))
                timing['reference_backbone_filler_seconds'] += time.perf_counter() - t0
                continue
            if not progressed:
                if runner.pending():
                    t0 = time.perf_counter()
                    runner.step(block=True)
                    if tl is not None:
                        tl['waits'].append(('raster', round(t0 - started, 4), stamp()))
                else:
                    if replay_early and replay_queued is None and not discard:
                        # nothing to do but wait for final renders: the card is idle, so the replay passes go now
                        with span('replay_early'):
                            replay_queued = replay_queue()
                        if tl is not None:
                            tl['replay_queued'] = stamp()
                        continue
                    # waiting on validations and, with --reward-stream, on the card's model batches
                    t0 = time.perf_counter()
                    waiting = [h for h in list(finals.values()) + list(rfinals.values())
                               if not isinstance(h, dict) and not h.ready()]
                    if stream and reward_update.batches_under_way():
                        # whichever comes first ends the wait: a final render or a model batch
                        with span('model_wait'):
                            while not reward_update.batch_ready() and not any(h.ready() for h in waiting):
                                time.sleep(.0005)
                        timing['model_or_final_wait_seconds'] += time.perf_counter() - t0
                        kind = 'model_or_final'
                    else:
                        with span('final_wait'):
                            for h in waiting:
                                h.result()
                                break
                        timing['final_wait_seconds'] += time.perf_counter() - t0
                        kind = 'final'
                    if tl is not None:
                        tl['waits'].append((kind, round(t0 - started, 4), stamp()))
        tick('overlapped_rollout_and_learning')
        terminals = collections.Counter(log.terminal for log in logs)
        held_groups = sorted(state['held'])
        if discard:
            optimizer.zero_grad()
            for h in list(finals.values()) + list(rfinals.values()):
                if not isinstance(h, dict):
                    h.result()
            dumped = dump_traces() if dump_dir is not None else None
            if dumped is not None:
                terminals = collections.Counter(log.terminal for log in logs)
            reward_summary = reward_update.finish(len(logs)) if reward_update is not None else None
            entry = {'update': update, 'status': 'SAMPLED' if dumped is not None else 'HELD_DISCARDED',
                     'reward': reward_summary,
                     'wall_seconds': time.perf_counter() - started,
                     'start_time': started, 'parity_seconds': 0.,
                     'held_groups': held_groups, 'terminals': dict(terminals),
                     'held': [(i, logs[i].invalid_reason) for i in range(len(logs)) if logs[i].terminal == 'held'],
                     'scan_seed': scan_seeds[update] if scan_seeds else None, 'dump': dumped,
                     'decisions_per_rollout': float(np.mean([len(l.decisions) for l in logs])),
                     'record_ids': [int(i) for i in group_ids], 'edits': rl.edit_stats(logs),
                     'visit_kinds': visit_kinds_of(group_ids)}
            after_update(update, entry)
            stopping = checked(update, entry)
            record(update, entry)
            print(json.dumps({k: v for k, v in entry.items() if k != 'dump'}), flush=True)
            end_update(update, entry)
            if stopping:
                stop_run(update, entry)
            save()
            pool.stats = []
            if stopping:
                break
            if scan_seeds and scan_minutes and time.monotonic() - t_scan > scan_minutes * 60 \
                    and update + 1 < total_updates:
                report['scan_stopped'] = {'after_updates': update + 1, 'of': total_updates, 'minutes': scan_minutes}
                break
            continue
        kept = [g for g in range(G) if g not in state['held']]
        n_rep = len(repair_learned)
        denominator = rl.gradient_denominator(rl.DIAGNOSTIC_REDUCTION, roots=4 * len(kept), repairs=n_rep)
        replayed = None
        if replay_parts and not scan_seeds:
            # same denominator as the sampled traces: a replay trace weighs as one sampled trace
            replay_numerator, replayed = replay_read(replay_queued, early=True) if replay_queued is not None \
                else replay_step()
            numerators.append(replay_numerator)
        injected = None
        if inject_parts and not scan_seeds and update + 1 == inject_update:
            # same denominator as the sampled traces: an injected edit weighs as one sampled edit
            inject_numerator, injected = inject_step()
            numerators.append(inject_numerator)
        with torch.no_grad():
            grads = [p.grad for p in trainable if p.grad is not None]
            if grads:
                torch._foreach_mul_(grads, 1. / denominator)
            loss_device = torch.stack(numerators).sum() / denominator if numerators else None
        tail = None
        if tail_diag and tail_parts:
            from .records import KINDS

            def cat(parts, key):
                return torch.cat([t[key] for t in parts]).double().cpu().numpy()
            d_, p_, a_u, a_p = (cat(tail_parts, k) for k in ('d', 'p', 'a_u', 'a_p'))
            dmax = torch.stack([t['dmax'] for t in tail_parts]).amax(dim=0).cpu().numpy()
            dover = torch.stack([t['dover'] for t in tail_parts]).sum(dim=0).cpu().numpy()
            weight = np.abs(a_u).sum() + np.abs(a_p).sum()
            tail = {'traces': int(d_.size), 'd': rl.tail_stats(d_), 'penalty': rl.tail_stats(p_),
                    'penalty_in_loss': rl.tail_stats(cat(tail_parts, 'p_loss')),
                    'exact_kl': rl.tail_stats(cat(tail_parts, 'kl')),
                    'exact_kl_against_penalty_reference': rl.tail_stats(cat(tail_parts, 'kl_arm')),
                    'coefficient': {'reward_abs_mean': float(np.abs(a_u).mean()),
                                    'penalty_abs_mean': float(np.abs(a_p).mean()),
                                    'penalty_share': float(np.abs(a_p).sum() / weight) if weight else None},
                    'decision_abs_max_by_kind': {KINDS[k]: float(v) for k, v in enumerate(dmax) if v > 0},
                    'decisions_over_100_nats_by_kind': {KINDS[k]: int(v) for k, v in enumerate(dover) if v > 0},
                    'repairs': {'d': rl.tail_stats(cat(repair_tail, 'd')), 'penalty': rl.tail_stats(cat(repair_tail, 'p')),
                                'exact_kl': rl.tail_stats(cat(repair_tail, 'kl'))} if repair_tail else None}
            tail.update(rl.attribution_summary([t['attribution'] for t in tail_parts if t.get('attribution')],
                                               [h.name for h in schema.heads], list(schema.operations)))
            with torch.no_grad():
                def norm(tensors):
                    squares = [torch.linalg.vector_norm(g.float()).square() for g in tensors if g is not None]
                    return float(torch.stack(squares).sum().sqrt()) if squares else 0.
                gradient = {'total_norm': norm([p.grad for p in trainable]),
                            'decoder_norm': norm([p.grad for p in decoder_parameters]),
                            'backbone_norm': norm([p.grad for p in backbone_parameters])}
                if part_grads['reward'] is not None and part_grads['penalty'] is not None:
                    gr, gp = part_grads['reward'], part_grads['penalty']
                    nr, npen = norm(gr) / denominator, norm(gp) / denominator
                    dot = sum(float((a * b).sum()) for a, b in zip(gr, gp) if a is not None and b is not None)
                    both = [a if b is None else b if a is None else a + b for a, b in zip(gr, gp)]
                    gradient.update(decoder_reward_part_norm=nr, decoder_penalty_part_norm=npen,
                                    decoder_parts_sum_norm=norm(both) / denominator,
                                    decoder_parts_cosine=dot / denominator ** 2 / (nr * npen) if nr and npen else None,
                                    decoder_penalty_share=npen / (nr + npen) if nr + npen else None)
            tail['gradient'] = gradient
        part_grads['reward'] = part_grads['penalty'] = None
        # native delivery renders of valid programs (low priority, overlap the next update)
        delivered = 0
        for key, program, handle in renders:
            if handle.result()['reason'] is None:
                pool.submit('render', key, program, low=True)
                delivered += 1
        parity_seconds = 0.
        if args.parity and not parity_done:
            for gs, actor_whole, _ in learn_parts:
                values = actor_whole.tolist()
                for k, g in enumerate(gs):
                    for r in range(4):
                        learn_whole[4 * g + r] = values[4 * k + r]
            sync()
            t_parity = time.perf_counter()
            for i in finals:
                root_utility(i)
            report['parity'] = parity(args, frame, tables, decoder, schema, logs, taps, runner.block_tokens[:G],
                                      group_ids, rows, torch, engine, learn_whole, hooks.decode)
            parity_done = True
            save()
            sync()
            parity_seconds = time.perf_counter() - t_parity
            mark[0] = time.perf_counter()
        lr_factor = min(1., (update + 1) / warm) if warm else 1.
        if warm:
            for group, base in zip(optimizer.optimizer.param_groups, base_lrs):
                group['lr'] = base * lr_factor
        kl = None
        if (kl_diag or tail_diag) and kl_parts:
            order = [g for gs, *_ in kl_parts for g in gs]
            d_trace = torch.cat([d for _, d, _, _ in kl_parts]).cpu().numpy()
            d_kind = torch.cat([k for _, _, k, _ in kl_parts]).cpu().numpy()
            n_kind = torch.cat([n for _, _, _, n in kl_parts]).cpu().numpy()
            kl = rl.kl_summary(d_trace, n_kind.sum(axis=1), d_kind, n_kind,
                               [[root_utility(4 * g + r) for r in range(4)] for g in order], beta=args.beta)
        clipped = None
        if grad_clip is not None and not scan_seeds:
            with torch.no_grad():
                grads = [p.grad for p in trainable if p.grad is not None]
                total = float(torch.stack([torch.linalg.vector_norm(g.float()).square() for g in grads]).sum().sqrt()) \
                    if grads else 0.
                scale = min(1., grad_clip / total) if total > 0. else 1.
                if scale < 1.:
                    torch._foreach_mul_(grads, scale)
            clipped = {'norm': total, 'scale': scale}
        with span('optimizer'):
            if not scan_seeds:
                optimizer.step()
            optimizer.zero_grad()
            if boundary_sync:
                sync()
        tick('optimizer_enqueue' if not boundary_sync else 'optimizer')
        wall = time.perf_counter() - started - parity_seconds
        loss = None
        if loss_device is not None and boundary_sync:
            loss = float(loss_device)
        utilities = [root_utility(i) for i in range(len(logs)) if i // 4 in kept]
        reward_summary = reward_update.finish(len(logs)) if reward_update is not None else None
        # ---- monitoring (proposal sections 4.1, 4.3, 4.5): what the sampled edits look like, and how
        # wide the actor is against the frozen reference. The width ratio needs the head outputs.
        width_ratio = sampled_widths.result() if sampled_widths is not None else None
        alarms = []
        if width_alarm is not None:
            alarms += narrow_module.width_alarms(width_ratio, width_alarm, 'sampled edits')
            alarms += narrow_module.width_alarms((replayed or {}).get('width_ratio'), width_alarm, 'replay edits')
        if alarms:
            report['alarms'] += len(alarms)
            print(json.dumps({'ALARM': alarms, 'update': update}), flush=True)
        entry = {'update': update, 'wall_seconds': wall, 'phases': dict(phases), 'terminals': dict(terminals),
                 'record_ids': [int(i) for i in group_ids], 'edits': rl.edit_stats(logs),
                 'visit_kinds': visit_kinds_of(group_ids), 'width_ratio': width_ratio, 'alarms': alarms,
                 'repair_terminals': dict(collections.Counter(log.terminal for log in rlogs)),
                 'sampling_timing': dict(sampler.timing), 'schedule_timing': dict(timing),
                 'repairs': n_rep, 'roots_failed': sum(i // 4 in kept for i in failed_roots),
                 'mean_utility': float(np.mean(utilities)) if utilities else None, 'loss': loss,
                 'reward': reward_summary,
                 'held': [(i, logs[i].invalid_reason) for i in range(len(logs)) if logs[i].terminal == 'held'],
                 'groups_in_loss': len(kept), 'denominator': denominator, 'renders_queued': delivered,
                 'rounds': list(sampler.rounds), 'decisions_per_rollout': float(np.mean([len(l.decisions) for l in logs])),
                 'stages': dict(collections.Counter(p[0] for l in logs for p in l.plans)),
                 'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.,
                 'start_time': started, 'parity_seconds': parity_seconds, 'lr_factor': lr_factor, 'kl': kl,
                 'tail': tail, 'sampled_brush': dict(brush) if labelled and arm else None,
                 'replay': replayed, 'inject': injected, 'grad_clip': clipped,
                 'scan_seed': scan_seeds[update] if scan_seeds else None,

                 'pool_recycle_seconds': recycle_seconds,
                 'cpu_utilization': cpu_fraction(update_cpu, cpu_times()),
                 'main_process_cpu_seconds': time.process_time() - update_process}
        if loss_device is not None and not boundary_sync:
            host_loss = torch.empty((), dtype=loss_device.dtype, pin_memory=True)
            host_loss.copy_(loss_device, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
            pending_loss.append((entry, host_loss, event))
        while pending_loss and (pending_loss[0][2].query() or len(pending_loss) > 2):
            e_, host_loss, event = pending_loss.pop(0)
            event.synchronize()
            e_['loss'] = float(host_loss)
            if stops is not None:
                stops.loss(e_['update'], e_['loss'])
        by_kind = collections.defaultdict(list)
        for s_ in pool.stats:
            by_kind[s_['kind']].append(s_)
        pool.stats = []
        entry['pool'] = {k: {'tasks': len(v), 'busy_seconds': sum(x['seconds'] for x in v),
                             'prepare_seconds': sum(x['prepare_seconds'] for x in v),
                             'mean_seconds': sum(x['seconds'] for x in v) / len(v)} for k, v in by_kind.items()}
        if tl is not None:
            # every pool task by its own clock, seconds from this update's start: [kind, photo, worker, began, ended]
            tl['pool_tasks'] = [[k, x.get('key'), x.get('pid'), round(x['began'] - started_wall, 4),
                                 round(x['ended'] - started_wall, 4)]
                                for k, v in by_kind.items() for x in v if 'began' in x]
            tl['rollout_end'] = [tl['rollout_end'].get(i) for i in range(len(logs))]
            tl['final_seen'] = [tl['final_seen'].get(i) for i in range(len(logs))]
            if reward_update is not None:
                tl['model_batches'] = [[round(a - started, 4), n, None if b is None else round(b - started, 4)]
                                       for a, n, b in reward_update.batch_times]
            tl['end'] = round(time.perf_counter() - started, 4)
            entry['timeline'] = tl
        after_update(update, entry)
        stopping = checked(update, entry)
        recycle_seconds = 0.
        record(update, entry)
        print(json.dumps({k: entry[k] for k in ('update', 'wall_seconds', 'phases', 'terminals', 'pool',
                                                'sampling_timing', 'schedule_timing')}), flush=True)
        end_update(update, entry)
        if stopping:
            stop_run(update, entry)
        if (update + 1) % timing_every == 0 or update + 1 == total_updates or 'checkpoint_seconds' in entry or stopping:
            save()
        if stopping:
            break
        if scan_seeds and scan_minutes and time.monotonic() - t_scan > scan_minutes * 60 and update + 1 < total_updates:
            report['scan_stopped'] = {'after_updates': update + 1, 'of': total_updates, 'minutes': scan_minutes}
            break
    sync()
    run_end = time.perf_counter()
    for e_, host_loss, event in pending_loss:
        event.synchronize()
        e_['loss'] = float(host_loss)
    pending_loss.clear()
    if previous[0] is not None:
        finalize(previous[0], run_end, 0.)
    updates_log.close()
    if executor is not None:
        executor.shutdown(wait=True)
    if anchor_iter is not None and hasattr(anchor_iter, '_shutdown_workers'):
        anchor_iter._shutdown_workers()       # the anchor's loader workers (unused prefetched microbatches)
    if profiler is not None:
        window = time.perf_counter() - window_start
        report['profile_cpu'] = {'cpu_utilization': cpu_fraction(window_cpu, cpu_times()),
                                 'main_process_cpu_seconds': time.process_time() - window_process,
                                 'window_seconds': window}
        profiler.__exit__(None, None, None)
        trace = args.out / 'cuda_trace.json'
        profiler.export_chrome_trace(str(trace))
        busy_us, events = gpu_busy_union(trace)
        report['profile'] = {'updates': args.profile_updates, 'window_seconds': window,
                             'gpu_busy_seconds': busy_us / 1e6, 'gpu_events': events, 'cpu_traced': attribute,
                             'gpu_busy_fraction': busy_us / 1e6 / window, 'overhead_fraction': 1 - busy_us / 1e6 / window}
        if attribute:
            from .attribution import attribute_trace
            report['attribution'] = attribute_trace(trace)
        trace.unlink()
    timed = stats['intervals']
    steady = [x for x in timed if x[0] > report['start_update']] or timed
    report['discarded_updates'] = stats['discarded']
    if steady:
        report['steady_wall_seconds_mean'] = sum(x[1] for x in steady) / len(steady)
        cpu = [x[2] for x in steady if x[2] is not None]
        report['steady_cpu_utilization_mean'] = sum(cpu) / len(cpu) if cpu else None
    report['peak_allocated_gib'] = max(stats['peaks']) if stats['peaks'] else None
    if report.get('reference_blocks'):
        later = [b['seconds'] for b in report['reference_blocks'] if b['weights_swapped']]
        report['reference_block_seconds_mean'] = sum(later) / len(later) if later else None
    report['record_loads'] = getattr(records, 'loads', None)
    # Weight fingerprint: norms of the trained tensors and their distance from the SFT policy
    # (the frozen reference). Compares an uninterrupted run with a resumed one without a checkpoint.
    with torch.no_grad():
        def l2(values):
            squares = [torch.linalg.vector_norm(v.float()).double().square() for v in values]
            return float(torch.stack(squares).sum().sqrt()) if squares else 0.
        now = list(decoder.parameters())
        fingerprint = {'decoder_l2': l2(now), 'backbone_l2': l2(backbone_parameters),
                       'decoder_drift_l2': l2([a.detach().float() - b.float()
                                               for a, b in zip(now, reference_decoder.parameters())])}
        sft_backbone = reference_host
        if sft_backbone is None:
            # pool scope keeps no copy of the SFT backbone: read it back from where the run started
            try:
                if init_policy is not None:
                    saved = torch.load(Path(init_policy) / 'backbone.pt', map_location='cpu', mmap=True)
                    sft_backbone = [saved[n] for n, _ in backbone]
                elif cache is not None and Path(cache).exists():
                    saved = torch.load(cache, map_location='cpu', mmap=True)['backbone']
                    sft_backbone = [saved[n] for n, _ in backbone]
            except (KeyError, OSError):
                sft_backbone = None
        if sft_backbone is not None:
            fingerprint['backbone_drift_l2'] = l2([p.detach().float() - value.to(p.device).float()
                                                   for p, value in zip(backbone_parameters, sft_backbone)])
    report['fingerprint'] = fingerprint
    save()
    pool.close()
    if own_image_dir is not None:
        # the last updates' untouched photos and prepared inputs (memory-backed on the box: about 0.35 GB)
        import shutil
        shutil.rmtree(own_image_dir, ignore_errors=True)
    report['final_state'] = {'backbone': backbone, 'decoder': decoder, 'optimizer': optimizer} \
        if getattr(args, 'return_state', False) else None
    laws_module.CENTRE_BOUND = None          # the experimental bound never outlives the run that asked for it
    batch_module.MASKED_CHOICES = {}
    print(json.dumps({k: report.get(k) for k in ('steady_wall_seconds_mean', 'profile')}, default=str), flush=True)
    if 'parity' in report:
        print(json.dumps(report['parity']['summary']), flush=True)
    return report


def parity(args, frame, tables, decoder, schema, logs, taps, block_tokens, group_ids, rows, torch, engine, learn_whole,
           decode):
    """Original-engine replays of sampled traces vs the fast scorer, same taps."""
    from action_units_v2 import digest
    from policy_decoder_v1 import MemoryBank
    from policy_joint_editor_v1 import controller
    from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
    from . import rl
    picks = []
    seen = set()
    for i, log in enumerate(logs):
        if len(picks) >= args.parity:
            break
        if i // 4 not in seen and log.terminal in ('complete', 'invalid', 'stopped'):
            picks.append(i)
            seen.add(i // 4)
    offsets = [0]
    for t in block_tokens:
        offsets.append(offsets[-1] + t)
    out = []
    own = str(decoder.query_head.weight.dtype).replace('torch.', '')
    for dtype_name in dict.fromkeys((own, 'float64')):
        dtype = getattr(torch, dtype_name)
        dec = decoder if dtype_name == own else copy.deepcopy(decoder).to(dtype)
        dec.eval()
        for i in picks:
            g = i // 4
            row = rows[group_ids[g]]
            source = decode(row)
            block = [t[offsets[g]:offsets[g + 1]].to(dtype) for t in taps]
            n_layers = max(decoder.config.memory_layers) + 1
            hidden = [block[0].new_zeros((1,) + tuple(block[0].shape))] * n_layers
            for k, layer in enumerate(decoder.config.memory_layers):
                hidden[layer] = block[k][None]
            memory = MemoryBank(tuple(hidden), torch.ones(1, block[0].shape[0], dtype=torch.bool, device=block[0].device),
                                role='editor', component_sha256=digest('rl-parity-component'),
                                context_sha256=digest('rl-parity-context'), source_sha256=pixel_sha256(source))
            options = dict(numerical_profile=frame['numerical'], max_stage_queries=frame['profile'].resource_bounds(frame['schema'])['max_stage_queries'],
                           max_prefix_events=frame['profile'].resource_bounds(frame['schema'])['max_prefix_events'],
                           max_fingerprint_bytes=2 ** 31, _numeric_profile=frame['profile'])
            t0 = time.perf_counter()
            with torch.no_grad():
                condition = controller.run_joint_editor(dec, memory, frame['renderer'], source, frame['schema'],
                                                        generator=torch.Generator(device=block[0].device).manual_seed(0),
                                                        **options)['condition']
                trace = engine.export_trace(tables, logs[i], grammar_sha256=digest(condition))
                replay = controller.run_joint_editor(dec, memory, frame['renderer'], source, frame['schema'],
                                                     replay={'trace': trace}, **options)
            original_seconds = time.perf_counter() - t0
            with torch.no_grad():
                whole, _ = rl.score(dec, [engine.compile_log(tables, logs[i])], [0], [block[0].shape[0]], schema, block)
            a, b = float(replay['scores']['whole_log_prob']), float(whole[0])
            out.append({'dtype': dtype_name, 'rollout': i, 'terminal': logs[i].terminal,
                        'replay_terminal': replay['terminal'], 'events': len(logs[i].decisions),
                        'original_whole_log_prob': a, 'fast_whole_log_prob': b, 'abs_diff': abs(a - b),
                        'rel_diff': abs(a - b) / max(1., abs(a)), 'original_seconds': original_seconds,
                        'learning_pass_whole_log_prob': learn_whole.get(i) if dtype_name == own else None})
            if dtype_name == own and i in learn_whole:
                out[-1]['learning_pass_rel_diff'] = abs(a - learn_whole[i]) / max(1., abs(a))
            print(json.dumps(out[-1]), flush=True)
        if dtype_name != own:
            del dec
    summary = {}
    for name in dict.fromkeys((own, 'float64')):
        rows_ = [r for r in out if r['dtype'] == name]
        summary[name] = {'replays_accepted': len(rows_), 'max_rel_diff': max(r['rel_diff'] for r in rows_),
                         'max_abs_diff': max(r['abs_diff'] for r in rows_),
                         'terminals_equal': all(r['terminal'] == r['replay_terminal'] for r in rows_)}
        if name == own:
            summary[name]['learning_pass_max_rel_diff'] = max(r.get('learning_pass_rel_diff', 0.) for r in rows_)
    return {'rows': out, 'summary': summary}


if __name__ == '__main__':
    main()
