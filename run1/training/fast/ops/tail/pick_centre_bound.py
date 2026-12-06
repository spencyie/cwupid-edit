"""Box: the width k of the experimental centre bound, from the held-out census of the SFT
reference, by the rule fixed in results_20261111_rl_brush/RULE.md: the smallest k of the census
grid for which (a) fewer than 0.1% of the reference's slider decisions have their centre beyond
limit +- k sigma and (b) the held-out SFT loss with the bound applied differs from the unbounded
one by less than 0.1% (relative, either sign).

  python pick_centre_bound.py CENSUS.json CENTRE_BOUND.json   -> prints k
"""
import json, sys
census = json.load(open(sys.argv[1]))
rows = census['centre_bound']['by_k']
SHARE, CHANGE = 1e-3, 1e-3
chosen = None
for k in sorted(rows, key=float):
    row = rows[k]
    ok = row['share_of_slider_decisions_affected'] < SHARE and abs(row['relative_change']) < CHANGE
    row['meets_rule'] = bool(ok)
    if ok and chosen is None:
        chosen = k
json.dump({'rule': 'smallest k with share affected < 0.1%% and |relative loss change| < 0.1%%',
           'k': None if chosen is None else float(chosen),
           'unbounded_sft_mean': census['centre_bound']['unbounded_sft_mean'], 'by_k': rows,
           'slider_decisions': census['sliders']['all']['events']}, open(sys.argv[2], 'w'), indent=1)
if chosen is None:
    raise SystemExit('no k of the grid meets the rule')
print(chosen)
