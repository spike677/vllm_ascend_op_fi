"""Read-only comparison of packaged measurement output with retained source49 originals."""
from copy import deepcopy
from dcatpfi_effect.comparison import historical_four_view,exact_validation
from phase_equivalence import fingerprint

def compare_measurement(current,historical):
    current=deepcopy(current);historical=historical_four_view(historical)
    names={p['phase'] for w in historical['workers'] for p in w['phases']}
    excluded=sorted({p['phase'] for w in current['workers'] for p in w['phases']}-names)
    if excluded not in ([],['fault_tf']):raise ValueError('UNEXPECTED_EXTRA_MEASUREMENT_PHASE')
    for w in current['workers']:w['phases']=[p for p in w['phases'] if p['phase'] in names]
    exact=exact_validation(current,historical)
    if exact['status']!='EXACT_MATCH':raise ValueError('PACKAGED_EFFECT_EXACT_VALIDATION:'+str(exact))
    selected={a['logical_request'] for a in historical['answers']};proof={}
    for phase in ('baseline','fault','off','health'):
        proof[phase]={}
        for rank in (0,1):
            values=[]
            for record in (current,historical):
                workers=[w for w in record['workers'] if w['rank']==rank]
                if len(workers)!=1:raise ValueError('MEASUREMENT_TWO_RANKS_REQUIRED')
                rows=[p for p in workers[0]['phases'] if p['phase']==phase]
                if len(rows)!=1:raise ValueError('MEASUREMENT_PHASE_REQUIRED')
                row=deepcopy(rows[0]);calls=[]
                for call in row['hidden_calls']:
                    ids={r['logical_request'] for r in call['requests']}
                    if ids & selected:
                        if not ids<=selected:raise ValueError('SERIAL_HIDDEN_COMPARISON_REQUIRED')
                        calls.append(call)
                row['hidden_calls']=calls;values.append(fingerprint(row))
            if values[0]!=values[1]:raise ValueError('MEASUREMENT_FULL_TENSOR_MISMATCH:'+phase+':'+str(rank))
            proof[phase][str(rank)]=values[0]
    return dict(status='EXACT_MATCH',exact_validation=exact,full_tensors=proof,
                scope='COMMON_ORIGINAL_FOUR_ZERO_TOLERANCE',extra_phase_excluded_from_historical_comparison=excluded,
                raw_records_modified=False)
