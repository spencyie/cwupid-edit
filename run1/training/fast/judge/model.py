"""Numerical heads and losses of the compliance judge (DESIGN.md section 6). torch only.

The backbone is a separate copy of Qwen3.5-4B (training.fast.backbone.backbone_taps gives the last layer's
hidden state of every valid token). Nothing is generated: small heads read four places.

  change   at the last token before the request (the second image's end marker): what changed, 9 numbers.
           It cannot depend on the request, which has not been read at that point.
  overall  at the last token: one score z; four ordered cut-points turn it into P(grade > k), k = 1..4.
           expected grade = 1 + sum_k P(grade > k). The judge accepts at expected grade >= 3.0.
  similar  at the last token: predicted colour difference to the human final (auxiliary only).
  item     at the last token of each listed clause: met / under / over / absent / reversed.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

ITEM_CLASSES = ('met', 'under', 'over', 'absent', 'reversed')
ITEM_THREE = {'fulfilled': (0,), 'partial': (1, 2), 'not': (3, 4)}
N_CHANGE = 9
ACCEPT_AT = 3.0                  # DESIGN section 8: fixed, not tuned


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

    def forward(self, last, change=None, items=None):
        """last / change: [B, H] hidden states; items: [N, H]. Returns a dict of float32 outputs."""
        both = self.overall(last.float())
        out = {'z': both[:, 0], 'similar': both[:, 1]}
        out['logits'] = out['z'][:, None] - self.cuts()[None, :]          # [B, 4]: logit of P(grade > k)
        out['grade'] = 1.0 + torch.sigmoid(out['logits']).sum(dim=1)
        if change is not None:
            out['change'] = self.change(change.float())
        if items is not None and items.shape[0]:
            out['item'] = self.item(items.float())
        return out


def ordinal_targets(lo, hi):
    """Targets and mask for the four 'grade > k' decisions from grade bounds (amendment A2).
    k < lo: yes. k >= hi: no. Between the bounds: unknown, masked."""
    k = torch.arange(1, 5, device=lo.device)[None, :]
    target = (k < lo[:, None]).float()
    mask = ((k < lo[:, None]) | (k >= hi[:, None])).float()
    return target, mask


def losses(out, batch, weights):
    """Every loss term as a scalar (mean over what it applies to), their weighted sum, and counts.

    batch: lo, hi [B] (0 where no bound), weight [B]; pairs [P, 2] (first should outscore second);
    item_target [N] (-100 ignored); change_target, change_mask [B, 9]; similar_target, similar_mask [B].
    """
    terms, counts = {}, {}
    target, mask = ordinal_targets(batch['lo'], batch['hi'])
    mask = mask * (batch['hi'] > 0).float()[:, None] * batch['weight'][:, None]
    per = F.binary_cross_entropy_with_logits(out['logits'], target, reduction='none')
    terms['ordinal'] = (per * mask).sum() / mask.sum().clamp(min=1.0)
    counts['ordinal'] = int((mask.sum(dim=1) > 0).sum())
    pairs = batch['pairs']
    if pairs.shape[0] and weights['rank'] > 0:
        terms['rank'] = F.softplus(out['z'][pairs[:, 1]] - out['z'][pairs[:, 0]]).mean()
    else:
        terms['rank'] = out['z'].sum() * 0.0
    counts['rank'] = int(pairs.shape[0])
    if 'item' in out and (batch['item_target'] >= 0).any():
        terms['item'] = F.cross_entropy(out['item'], batch['item_target'], ignore_index=-100)
    else:
        terms['item'] = out['z'].sum() * 0.0
    counts['item'] = int((batch['item_target'] >= 0).sum())
    if 'change' in out:
        per = F.huber_loss(out['change'], batch['change_target'], reduction='none') * batch['change_mask']
        terms['change'] = per.sum() / batch['change_mask'].sum().clamp(min=1.0)
    else:
        terms['change'] = out['z'].sum() * 0.0
    per = F.huber_loss(out['similar'], batch['similar_target'], reduction='none') * batch['similar_mask']
    terms['similar'] = per.sum() / batch['similar_mask'].sum().clamp(min=1.0)
    total = sum(weights[name] * terms[name] for name in terms)
    return total, {name: float(value.detach()) for name, value in terms.items()}, counts


DEFAULT_WEIGHTS = {'ordinal': 1.0, 'rank': 1.0, 'item': 0.5, 'change': 0.25, 'similar': 0.25}   # DESIGN 6 (PLACEHOLDER)
