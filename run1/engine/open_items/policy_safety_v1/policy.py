"""Versioned engineering limits, not Lightroom constants or population claims."""
import copy
import hashlib
from pathlib import Path
from action_units_v2 import digest

VERSION = 'natural-retouching-safety/20261023-v1'
# Case011 incident / REWARD_CONSTRAINTS_RESEARCH.md recorded 23 October 2026:
# monotone evaluated curves, artifact-sensitive subject/patch checks, native final.
# PLACEHOLDER engineering defaults: one known failure + focused controls only;
# these bounds are not validated universal photographic-quality thresholds.
POLICY = {
    'curve': {'max_slope': 4., 'tolerance': 1e-7, 'integer_knots': True,
              'interpolators': ['natural', 'clamped', 'pchip'], 'monotone': True},
    'artifact': {'sigma': .8, 'chroma_excess': 8., 'target_de00': 10.,
                 'tile_size': 64, 'tile_flag_fraction': .02,
                 'minimum_flag_pixels': 8, 'tile_min_pixels': 64},
    'scope': 'natural photographic retouching, aligned reference-specific tasks',
    'intentional_solarization': 'outside this production contract; no model bypass',
    'reward': 'artifact failures cannot receive positive final learning advantages',
    'qualification': 'case011 and focused controls only; not a corpus-wide certificate',
}


def identity():
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob('*.py'))}
    result = {'version': VERSION, 'policy': copy.deepcopy(POLICY), 'code_sha256': code}
    return {**result, 'sha256': digest(result)}
