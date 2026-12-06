"""Natural wording for the pairs' own requests (DESIGN amendment A8). Standard library only.

A wording file gives, for a pair, another way of saying its own request: the same requirement list in
different words (written by Luna through the labeling session; this code never calls a model). It is joined
on the pair id and accepted only when the template text it was written from is, word for word, the request
this build holds for that pair, so the grade, the bounds and the per-requirement outcomes stay valid.

Only requests that are some pair's own request can be reworded: kinds own, sibling and unrelated
(``request_of`` on the example). Constructed requests (opposite, one clause reversed, partly wrong, wrong
amount, no edit) keep their template text.

  mix   training: each rewordable example takes the natural wording with probability --share (hash of the
        example id), otherwise keeps the template. A reworded example is marked ``no_items`` (never shown a
        clause list) and ``wording`` = 'natural'.
  all   testing: every rewordable example in natural wording, the others dropped. Ids are unchanged, so the
        same metrics code scores it, and the template predictions for the same ids are its paired baseline.

  python3 -m training.fast.judge.reword mix --examples EXAMPLES_train.jsonl --wording W.jsonl.gz \
      --out EXAMPLES_train_mixed.jsonl --report REWORD_train.json
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter

from .label import h, unit

TEMPLATE_KEYS = ('template', 'template_text', 'source_text', 'request', 'text', 'v2')
NATURAL_KEYS = ('luna', 'luna_text', 'wording', 'wordings', 'natural', 'reworded', 'rewording', 'paraphrase', 'paraphrases')
MIN_CHARS, MAX_CHARS = 3, 600          # PLACEHOLDER bounds on an accepted wording: not empty, not an essay ("darker" is a request)


def _open(path, mode='rt'):
    return gzip.open(path, mode) if str(path).endswith('.gz') else open(path, mode.replace('t', ''))


def squash(text):
    return ' '.join(str(text).split())


def read_wordings(path, template_key=None, natural_key=None):
    """{pair_id: {'template': text or None, 'natural': [texts]}} and the keys used."""
    out, used = {}, Counter()
    for line in _open(path):
        if not line.strip():
            continue
        row = json.loads(line)
        tk = template_key or next((k for k in TEMPLATE_KEYS if isinstance(row.get(k), str)), None)
        nk = natural_key or next((k for k in NATURAL_KEYS if row.get(k)), None)
        if nk is None or 'pair_id' not in row:
            used['rows_without_wording'] += 1
            continue
        natural = row[nk] if isinstance(row[nk], list) else [row[nk]]
        natural = [squash(t) for t in natural if isinstance(t, str) and squash(t)]
        used['template_key:%s' % tk] += 1
        used['natural_key:%s' % nk] += 1
        out[row['pair_id']] = {'template': None if tk is None else squash(row[tk]), 'natural': natural}
    return out, dict(used)


def accepted(wordings, own_text, require_template=True):
    """Wordings that may stand in for a pair's own request, with the reason each other one was refused."""
    ok, refused = {}, Counter()
    for pair, entry in wordings.items():
        if pair not in own_text:
            refused['pair_has_no_request_here'] += 1
            continue
        if entry['template'] is None:
            if require_template:
                refused['no_template_text_to_check'] += 1
                continue
        elif entry['template'] != squash(own_text[pair]):
            refused['template_differs_from_this_build'] += 1
            continue
        texts = [t for t in entry['natural'] if MIN_CHARS <= len(t) <= MAX_CHARS and t != squash(own_text[pair])]
        refused['wording_empty_too_long_or_identical'] += len(entry['natural']) - len(texts)
        if texts:
            ok[pair] = texts
        else:
            refused['pair_left_without_wording'] += 1
    return ok, dict(refused)


def own_texts(examples):
    """Each pair's own request text as this build holds it (from any example that carries it)."""
    out = {}
    for example in examples:
        pair = example.get('request_of')
        if pair is not None:
            if out.setdefault(pair, example['request']) != example['request']:
                raise ValueError('two texts for the own request of ' + pair)
    return out


def reword(example, texts):
    """The example in natural wording. One wording per request and example: a hash picks among several."""
    out = dict(example)
    out.update(request=texts[h(example['id'], 'wording') % len(texts)], template_request=example['request'],
               wording='natural', no_items=True)
    return out


def run(command, examples, ok, share):
    out, tally = [], Counter()
    for example in examples:
        pair = example.get('request_of')
        kind = example['req_kind']
        if example.get('e4_kind') or pair is None or pair not in ok:
            tally['kept_template:%s' % ('e4' if example.get('e4_kind') else kind)] += 1
            if command == 'mix':
                out.append(example)
            continue
        if command == 'all':
            # One wording per request, so that candidates under one request share its text.
            texts = ok[pair]
            fixed = dict(example, request=texts[h(pair, 'wording') % len(texts)], template_request=example['request'],
                         wording='natural', no_items=True)
            out.append(fixed)
            tally['natural:%s' % kind] += 1
        elif unit(example['id'], 'natural') < share:
            out.append(reword(example, ok[pair]))
            tally['natural:%s' % kind] += 1
        else:
            out.append(example)
            tally['template_by_draw:%s' % kind] += 1
    return out, dict(sorted(tally.items()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=('mix', 'all'))
    ap.add_argument('--examples', required=True)
    ap.add_argument('--wording', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--share', type=float, default=0.5)
    ap.add_argument('--template-key', default=None)
    ap.add_argument('--natural-key', default=None)
    ap.add_argument('--no-template-check', action='store_true',
                    help='accept wordings whose file carries no template text (say so in the report)')
    a = ap.parse_args(argv)
    examples = [json.loads(line) for line in _open(a.examples) if line.strip()]
    wordings, keys = read_wordings(a.wording, a.template_key, a.natural_key)
    texts = own_texts(examples)
    ok, refused = accepted(wordings, texts, require_template=not a.no_template_check)
    out, tally = run(a.command, examples, ok, a.share)
    with open(a.out, 'w') as handle:
        for example in out:
            handle.write(json.dumps(example) + '\n')
    report = {'command': a.command, 'share': a.share if a.command == 'mix' else 1.0, 'examples_in': len(examples),
              'examples_out': len(out), 'pairs_with_own_request_here': len(texts), 'wording_rows': len(wordings),
              'pairs_accepted': len(ok), 'wordings_accepted': sum(len(v) for v in ok.values()), 'refused': refused,
              'keys': keys, 'template_checked': not a.no_template_check, 'examples': tally,
              'natural_examples': sum(v for k, v in tally.items() if k.startswith('natural:'))}
    with open(a.report, 'w') as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps({k: report[k] for k in ('examples_in', 'examples_out', 'pairs_accepted', 'natural_examples', 'refused')}))


if __name__ == '__main__':
    main()
