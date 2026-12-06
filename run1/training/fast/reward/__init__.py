"""The RL reward of the plan of record (CURRENT_PLAN_LABELS_AND_REWARD.md, section 8.3).

Self-contained and not wired into the trainer. Start with README.md in this
folder. The entry point is ``RewardScorer``; every weight, threshold and scale
is in ``settings.json``.

Importing this package loads no model, no image library and no Torch.
"""
from .formula import FULL, MODES, SIMILARITY_ONLY, CheckResult, RewardResult, score_parts
from .labels import Change, Label, label_from_export, pinning
from .parts import RewardParts, log_record, parts_from_record
from .scorer import MissingEvidence, PairContext, RewardScorer
from .settings import PLAN_VERSION, Settings, SettingsError

__all__ = [
    'FULL', 'MODES', 'SIMILARITY_ONLY', 'CheckResult', 'RewardResult', 'score_parts',
    'Change', 'Label', 'label_from_export', 'pinning',
    'RewardParts', 'log_record', 'parts_from_record',
    'MissingEvidence', 'PairContext', 'RewardScorer',
    'PLAN_VERSION', 'Settings', 'SettingsError',
]
