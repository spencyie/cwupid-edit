"""Give compiled records a per-pair request without recompiling them.

A compiled record's decoder trace is a function of the original program only;
the request reaches the model through the Qwen token ids alone (system prompt,
one image-placeholder run, then the canonical JSON body). So a new request
needs new ``input_ids`` and nothing else. This rewrites a records directory
with each pair's own request string (e.g. the output of
``fact_sheet.py requests``), keeping every other field byte-identical.

Before writing anything it rebuilds the stored ids of the first records from
META.pkl's own role prompt and request and requires an exact match, so the
chat template, the canonical body and the image-run splice are proven equal to
what the capture produced with the real compact context.

    python -m training.fast.retokenize --records records_train --out records_train_req \
        --requests requests.jsonl.gz --pin-dir pin --system-prompt-file editor_prompt.txt
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import shutil
from pathlib import Path

EXECUTION_SEMANTICS = 'complete program from immutable original; no inherited controls or masks'


def canonical(value):
    """Canonical JSON text of the user body (sorted keys, compact, UTF-8 kept)."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def body(request):
    return {'execution_semantics': EXECUTION_SEMANTICS, 'request': request}


def messages(system_prompt, request):
    return [{'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': canonical(body(request))}]}]


# Owner decision 22 Nov 2026 ("Yes, request only"): the editor's input is the photo
# and the request text, with no system turn and no JSON wrapper.
REQUEST_ONLY = 'request-only-v1'


def request_only_messages(text):
    return [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]


def splice(text_ids, image_id, count):
    """Expand the single image placeholder of a tokenized prompt into ``count`` tokens."""
    where = [i for i, t in enumerate(text_ids) if t == image_id]
    if len(where) != 1:
        raise ValueError('expected exactly one image placeholder, found %d' % len(where))
    return list(text_ids[:where[0]]) + [image_id] * count + list(text_ids[where[0] + 1:])


def image_count(ids, image_id):
    where = [i for i, t in enumerate(ids) if t == image_id]
    if not where or where != list(range(where[0], where[-1] + 1)):
        raise ValueError('expected one contiguous image-token run')
    return len(where)


class Prompt:
    def __init__(self, pin_dir):
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(pin_dir, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.image_id = self.tokenizer.convert_tokens_to_ids('<|image_pad|>')

    def ids(self, system_prompt, request, count):
        text = self.processor.apply_chat_template(messages(system_prompt, request), tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        return splice(self.tokenizer(text, add_special_tokens=False)['input_ids'], self.image_id, count)

    def request_only_text(self, text):
        """The chat-template text of a request-only editor input (one image placeholder)."""
        self.check_plain(text)
        return self.processor.apply_chat_template(request_only_messages(text), tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)

    def request_only_ids(self, text, count):
        return splice(self.tokenizer(self.request_only_text(text), add_special_tokens=False)['input_ids'],
                      self.image_id, count)

    def check_plain(self, text):
        """Refuse a request containing a special-token string; the tokenizer would read it as markup."""
        import re
        pattern = getattr(self, '_special', None)
        if pattern is None:
            tok = self.tokenizer
            names = set(getattr(tok, 'all_special_tokens', ()) or ()) | set(getattr(tok, 'added_tokens_encoder', {}) or {})
            names = sorted((n for n in names if n), key=len, reverse=True)
            pattern = self._special = re.compile('|'.join(map(re.escape, names))) if names else False
        found = pattern.findall(text) if pattern else []
        if found:
            raise ValueError('request text contains special token(s) %s: %r' % (sorted(set(found)), text))


def load_requests(path):
    out = {}
    with gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path) as handle:
        for line in handle:
            row = json.loads(line)
            out[row['pair_id']] = row
    return out


def rewrite_request(record, prompt, system_prompt, text, role=None, *, request_only=False):
    """Replace a loaded record's request in place, preserving its image run/dtypes.

    request_only=True builds the photo + request-text input (REQUEST_ONLY); system_prompt must be None.
    """
    import numpy as np
    stored = record['input_ids']
    count = image_count(stored.tolist(), prompt.image_id)
    if request_only:
        if system_prompt is not None:
            raise ValueError('a request-only input has no system prompt')
        ids = prompt.request_only_ids(text, count)
    else:
        ids = prompt.ids(system_prompt, {'text': text}, count)
    record['input_ids'] = np.asarray(ids, stored.dtype)
    if 'mm_token_type_ids' in record:
        record['mm_token_type_ids'] = (record['input_ids'] == prompt.image_id).astype(record['mm_token_type_ids'].dtype)
    record['request_text'] = text
    record['request_role'] = role
    return len(ids) - count


def verify_stored_ids(files, prompt, meta, *, limit=8):
    """Reproduce stored IDs using each record's own request and image-run length.

    Raw captures share META.pkl's request; retokenized records store request_text.
    META.pkl's role_prompt is the prompt the records were built with.
    """
    system_prompt = meta['role_prompt']
    for path in files[:limit]:
        record = pickle.loads(path.read_bytes())
        stored = record['input_ids'].tolist()
        request = {'text': record['request_text']} if 'request_text' in record else meta['request']
        try:
            rebuilt = prompt.ids(system_prompt, request, image_count(stored, prompt.image_id))
        except ValueError as exc:
            raise ValueError('cannot reproduce the stored token ids of %s: %s' % (path, exc)) from exc
        if rebuilt != stored:
            raise ValueError('cannot reproduce the stored token ids of %s; '
                             'tokenizer, system prompt or stored request does not match' % path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--requests', type=Path, required=True)
    ap.add_argument('--pin-dir', type=Path, required=True)
    ap.add_argument('--system-prompt-file', type=Path, required=True)
    ap.add_argument('--verify', type=int, default=8, help='records whose stored ids must be reproduced first')
    args = ap.parse_args()
    system_prompt = args.system_prompt_file.read_text().strip()
    meta = pickle.loads((args.records / 'META.pkl').read_bytes())
    files = sorted(args.records.glob('[0-9]*.pkl'))
    requests = load_requests(args.requests)
    prompt = Prompt(args.pin_dir)
    try:
        verify_stored_ids(files, prompt, meta, limit=args.verify)
    except ValueError as exc:
        raise SystemExit('%s; refusing to rewrite' % exc) from exc
    args.out.mkdir(parents=True, exist_ok=True)
    lengths, roles, missing = [], {}, []
    for n, path in enumerate(files):
        record = pickle.loads(path.read_bytes())
        row = requests.get(record['pair_id'])
        if row is None:
            missing.append(record['pair_id'])
            continue
        length = rewrite_request(record, prompt, system_prompt, row['request'], row.get('role'))
        (args.out / path.name).write_bytes(pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
        lengths.append(length)
        roles[row.get('role')] = roles.get(row.get('role'), 0) + 1
        if (n + 1) % 2000 == 0:
            print(json.dumps({'done': n + 1}), flush=True)
    if missing:
        raise SystemExit('%d records have no request, e.g. %s' % (len(missing), missing[:3]))
    meta = dict(meta, role_prompt=system_prompt,
                request={'per_pair': True, 'requests_sha256': hashlib.sha256(args.requests.read_bytes()).hexdigest(),
                         'body': 'request.text'})
    (args.out / 'META.pkl').write_bytes(pickle.dumps(meta))
    for extra in ('CAPTURE_REPORT.json',):
        if (args.records / extra).exists():
            shutil.copy2(args.records / extra, args.out / extra)
    lengths.sort()
    report = {'records': len(files), 'verified_against_stored_ids': min(args.verify, len(files)),
              'text_tokens': {'min': lengths[0], 'median': lengths[len(lengths) // 2], 'max': lengths[-1]},
              'roles': roles, 'system_prompt': system_prompt, 'requests': str(args.requests)}
    (args.out / 'RETOKENIZE_REPORT.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
