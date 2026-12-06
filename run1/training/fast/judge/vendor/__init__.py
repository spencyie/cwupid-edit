"""Vendored, unedited copies of the labeling session's code (see SOURCE.md). measured_sheet.py imports its
sibling as the top-level module ``fact_sheet``; this package puts its own directory on sys.path and re-exports
those same module objects, so there is exactly one copy of each in a process."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import fact_sheet  # noqa: E402,F401
import measured_sheet  # noqa: E402,F401
