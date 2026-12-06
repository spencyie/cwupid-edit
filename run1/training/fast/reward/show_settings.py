"""List the reward settings with their register ids and statuses.

    python -m training.fast.reward.show_settings            every entry
    python -m training.fast.reward.show_settings --open     entries that are not DECIDED or MEASURED
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Optional, Sequence

from .settings import Settings


def _show(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='List the reward settings with their register ids and statuses.')
    parser.add_argument('--settings', default=None, help='settings file (default: the one beside this module)')
    parser.add_argument('--open', action='store_true', help='only entries that are not DECIDED or MEASURED')
    args = parser.parse_args(argv)
    settings = Settings.load(args.settings)
    rows = settings.open_entries() if args.open else settings.entries()
    print('settings %s  plan %s  sha256 %s' % (settings.source, settings.plan_version, settings.sha256[:16]))
    for name, entry in rows:
        print('%-13s %-52s %-34s %s' % (entry['status'], name, entry['register_id'] or '(not in the register)',
                                        _show(entry['value'])))
    print('%d entries' % len(rows))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
