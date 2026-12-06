"""The ``editor`` command. ``uv run editor --help`` lists what it does.

The training commands pass every argument after them straight to run 1's own trainers, which are unchanged; the
scripts in configs/run1/ hold the exact arguments run 1 used.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import paths, weights

MODULES = {
    'sft': ('training.fast.train', 'SFT: the fast teacher-forced trainer (run 1: six passes, configs/run1/sft.sh)'),
    'rl': ('training.fast.rl_train', 'RL: the trainer, reward and render pool (run 1: configs/run1/rl.sh)'),
    'judge-train': ('training.fast.judge.train', 'train the compliance judge (run 1 kept H1b: configs/run1/judge.sh)'),
    'judge-score': ('training.fast.scorers.judge_score', 'grade edits with a trained judge'),
    'rescore': ('training.fast.reward.rescore', 'score a reward log again under another settings file'),
    'reward-check': ('training.fast.reward.reward_check', 'the reward check, from a reward log'),
    'capture': ('training.fast.cpu_capture', 'compile SFT training records from edit programs (CPU)'),
    'rl-capture': ('training.fast.rl_capture', 'compile RL records from photo pairs (CPU)'),
}
QWEN_REPO, QWEN_REVISION = 'Qwen/Qwen3.5-4B', '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'


def _pass_through(module: str, args: list[str]) -> int:
    if not weights.missing_renderer():
        paths.write_renderer_config()
    return subprocess.call([sys.executable, '-B', '-m', module, *args], env=paths.subprocess_env(), cwd=paths.REPO)


def _fetch_base_model() -> int:
    import hashlib
    import json
    import shutil
    from huggingface_hub import snapshot_download
    paths.BASE_MODEL.mkdir(parents=True, exist_ok=True)
    snapshot_download(QWEN_REPO, revision=QWEN_REVISION, local_dir=str(paths.BASE_MODEL))
    # The processor folder: the receipt's files copied from the download and checked byte for byte, plus the receipt.
    pin_source = paths.CONFIGS / 'pin'
    receipt = json.loads((pin_source / 'pin_receipt.json').read_text())
    paths.PIN.mkdir(parents=True, exist_ok=True)
    for name, binding in receipt['files'].items():
        data = (paths.BASE_MODEL / name).read_bytes()
        if len(data) != binding['bytes'] or hashlib.sha256(data).hexdigest() != binding['sha256']:
            raise SystemExit('%s differs from the file run 1 pinned' % name)
        (paths.PIN / name).write_bytes(data)
    for name in ('pin_receipt.json', 'model_metadata_at_pin.json'):
        shutil.copyfile(pin_source / name, paths.PIN / name)
    print('Qwen3.5-4B (revision %s) is in %s, its processor in %s' % (QWEN_REVISION[:12], paths.BASE_MODEL, paths.PIN))
    return 0


def _status() -> int:
    rows = [('editor weights', paths.WEIGHTS, weights.missing_editor()),
            ('renderer tables', paths.RENDERER_ASSETS, weights.missing_renderer()),
            ('Qwen3.5-4B', paths.BASE_MODEL, weights.missing_base_model())]
    for name, where, missing in rows:
        print('%-16s %s  %s' % (name, 'found  ' if not missing else 'MISSING', where))
    if weights.missing_editor():
        print('\n' + weights.NOT_RELEASED)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in MODULES:
        return _pass_through(MODULES[argv[0]][0], argv[1:])
    parser = argparse.ArgumentParser(prog='editor', description='Parametric photo editing from text: run 1 of the editor.',
                                     epilog='Training commands (arguments pass through to run 1\'s code):\n' +
                                     '\n'.join('  %-12s %s' % (k, v[1]) for k, v in MODULES.items()),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command')
    e = sub.add_parser('edit', help='edit one photo from a request (needs the weights)')
    e.add_argument('photo', type=Path)
    e.add_argument('request')
    e.add_argument('--out', type=Path)
    e.add_argument('--device', default='cuda:0')
    e.add_argument('--p3-profile', type=Path, help='a Display P3 ICC profile, to convert photos that are not P3')
    e.add_argument('--small', action='store_true', help='draw the 512-pixel version the reward scored')
    sub.add_parser('status', help='say which downloads are present')
    sub.add_parser('fetch-base-model', help='download Qwen3.5-4B at the revision run 1 used')
    args = parser.parse_args(argv)
    if args.command == 'edit':
        from .edit import run
        run(args.photo, args.request, args.out, device=args.device, p3=args.p3_profile, small=args.small)
        return 0
    if args.command == 'fetch-base-model':
        return _fetch_base_model()
    if args.command == 'status':
        return _status()
    parser.print_help()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
