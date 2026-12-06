"""Keep every assigned source visible, including refused/pending executions."""
import numpy as np


def summarize(assigned,outcomes):
    by={row['pair_id']:row for row in outcomes};groups={'all':list(assigned)}
    for stratum in sorted({row.get('stratum','unknown') for row in assigned}):groups[stratum]=[r for r in assigned if r.get('stratum','unknown')==stratum]
    summaries={}
    for name,rows in groups.items():
        measured=[];states={};records=[]
        for assigned_row in rows:
            row=by.get(assigned_row['pair_id'],{'pair_id':assigned_row['pair_id'],'status':'not_started'})
            status=row['status'];states[status]=states.get(status,0)+1;records.append(row)
            if status=='witness':measured.append(row['best']['de00_mean'])
        unknown=len(rows)-len(measured)
        low=float(np.median(measured+[0.]*unknown)) if rows else None
        high=float(np.median(measured+[float('inf')]*unknown)) if rows else None
        summaries[name]={'assigned':len(rows),'witnesses':len(measured),'pending_or_refused':unknown,'fates':states,
            'witness_only_median_de00':float(np.median(measured)) if measured else None,
            'all_assigned_median_bound':{'lower':low,'upper':high if high is not None and np.isfinite(high) else None,'unbounded_upper':high is not None and not np.isfinite(high)},
            'confirmed_below_1_5_fraction':sum(v<1.5 for v in measured)/len(rows) if rows else None,
            'records':records}
        if any(row.get('native_guard') is not None for row in records):
            native=[];native_fates={}
            for row in records:
                fate=row.get('native_terminal_status','not_started_or_not_requested');native_fates[fate]=native_fates.get(fate,0)+1
                if fate=='verified_native_selection' and row.get('final_selected') is not None:native.append(row['final_selected']['native_metrics']['de00_mean'])
            missing=len(rows)-len(native)
            lower=float(np.median(native+[0.]*missing)) if rows else None
            upper=float(np.median(native+[float('inf')]*missing)) if rows else None
            summaries[name]['terminal_native']={'assigned':len(rows),'verified_selected':len(native),'pending_or_unrequested':missing,'fates':native_fates,
                'verified_only_median_de00':float(np.median(native)) if native else None,
                'all_assigned_median_bound':{'lower':lower,'upper':upper if upper is not None and np.isfinite(upper) else None,'unbounded_upper':upper is not None and not np.isfinite(upper)},
                'confirmed_below_1_5_fraction':sum(v<1.5 for v in native)/len(rows) if rows else None,
                'scope':'actual native human-final outcome of each same-program terminal-selected bundle; canonical primary summary remains separate; context/source admission pending'}
    return {'strata':summaries,'interpretation':'Balanced engineering strata; no population median claim. Refused/pending sources remain assigned. Search failures do not prove impossibility.'}
