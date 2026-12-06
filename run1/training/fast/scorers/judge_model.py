"""The compliance judge's numerical heads, as saved in JUDGE.pt. torch only.

Copied from training/fast/judge/model.py (git blob d52289c1, the same file on claude/compliance-judge-20261111
and on the top-up branches), without the training losses. Every module is kept, so the saved heads load with
nothing missing and nothing left over, though only the overall score is read here.

The overall head reads the last token's hidden state and gives one score z. Four ordered cut-points turn z into
P(level > k) for k = 1..4, and the graded level is 1 + the sum of those four: a number from 1 (unedited, or
everything reversed) to 5 (the person's edit). Plan of record section 8.6; register item judge.level_numbers
(the levels were kept as 5, 4, 3, 2, 1 and never calibrated).

H1b was trained with ``--no-aux``: its "what changed" and similarity outputs carry no training and are not
reported. Its clause-list head is not used either: H1b is scored with the request shown bare.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

ITEM_CLASSES = ('met', 'under', 'over', 'absent', 'reversed')
N_CHANGE = 9
LOWEST_LEVEL, HIGHEST_LEVEL = 1.0, 5.0


class Mlp(nn.Module):
    def __init__(self, hidden, width, out):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width), nn.GELU(), nn.Linear(width, out))

    def forward(self, x):
        return self.net(x)


class Heads(nn.Module):
    def __init__(self, hidden=2560, width=1024):
        super().__init__()
        self.overall = Mlp(hidden, width, 2)                 # z, similarity
        self.item = Mlp(hidden, width, len(ITEM_CLASSES))
        self.change = Mlp(hidden, width, N_CHANGE)
        self.first_cut = nn.Parameter(torch.tensor(-1.5))
        self.gaps = nn.Parameter(torch.full((3,), 0.5413))   # softplus(0.5413) = 1.0: cuts start at -1.5, -0.5, 0.5, 1.5

    def cuts(self):
        return self.first_cut + torch.cat([self.gaps.new_zeros(1), F.softplus(self.gaps).cumsum(0)])

    def forward(self, last):
        """last: [B, H] hidden states of each example's last token. Returns float32 z, logits and grade."""
        z = self.overall(last.float())[:, 0]
        logits = z[:, None] - self.cuts()[None, :]           # [B, 4]: logit of P(level > k)
        return {'z': z, 'logits': logits, 'grade': LOWEST_LEVEL + torch.sigmoid(logits).sum(dim=1)}


def records(out) -> list:
    """[{'level', 'z', 'p_above'}] from the heads' output, nothing rounded (the qualifying scoring kept z at
    full precision: predict.py --topup-score)."""
    z = out['z'].float().cpu().tolist()
    level = out['grade'].float().cpu().tolist()
    p_above = torch.sigmoid(out['logits']).float().cpu().tolist()
    return [{'level': level[row], 'z': z[row], 'p_above': p_above[row]} for row in range(len(z))]
