"""Offline acceptance of independently captured native effect control logs."""
import hashlib
import json

from dcatpfi_tools.effect_client import review
from dcatpfi_tools.effect_distribution import require
from dcatpfi_tools.effect_worker import PROTOCOL


def cycle(controls, lines, groups, model):
    """Bind a successful operation, active queries, clean and readback to the launch roster.

    Keep earlier failed attempts as separate evidence. Do not upgrade the CLI
    confirmation and do not infer anything about generated text from counters.
    """
    wanted = [c['receipt'] for c in controls]
    require(len(wanted)>=4 and len(set(wanted))==len(wanted), 'EFFECT_CHECK_STAGES')
    expected = {k:(e,list(tp)) for e,tp in enumerate(groups) for k in tp}
    require(expected and len(expected)==sum(map(len,groups)), 'EFFECT_CHECK_MEMBERS')
    by_receipt = {k:[] for k in wanted}
    alias = hashlib.sha256(model.encode()).hexdigest()
    for line in lines:
        if 'DCAT_EFFECT_RECEIPT ' not in line:
            continue
        item,_ = json.JSONDecoder().raw_decode(line.split('DCAT_EFFECT_RECEIPT ',1)[1])
        if item['receipt'] in by_receipt:
            require(item.pop('model_sha256')==alias, 'EFFECT_CHECK_ALIAS')
            by_receipt[item['receipt']].append(dict(item,model=model))
    initial,counts={},{}
    operations=['inject']+['query']*(len(wanted)-3)+['clean','query']
    phases=['active']*(len(wanted)-2)+['clean','clean']
    key={k:controls[0][k] for k in ('generation','effect','level')}
    for i,(request,stage,phase) in enumerate(zip(controls,operations,phases,strict=True)):
        receipt=request['receipt']
        msg=dict(protocol=PROTOCOL,action=stage,model=model,receipt=receipt)
        if stage!='query':
            msg.update(key)
        rows=by_receipt[receipt]
        require(len(rows)==len(expected), 'EFFECT_CHECK_INCOMPLETE')
        actual=review(msg,dict(results=rows))
        visible=review(msg,dict(results=request['workers']))
        require(actual['confirmation']=='all_groups' and actual['phase']==phase
                and visible['confirmation']==request['confirmation']
                and all(row in rows for row in request['workers'])
                and all(request[k]==actual[k]==v for k,v in key.items()), 'EFFECT_CHECK_REPLY')
        for row in rows:
            rank=row['rank']
            require(expected.get(rank)==(row['engine'],row['tp']) and
                    initial.setdefault(rank,row['boot'])==row['boot'], 'EFFECT_CHECK_MEMBER')
            require(not row.get('sampling_error') and row['attached']==(phase=='active')
                    and (phase=='active' or row['pending']==0), 'EFFECT_CHECK_CLEAN')
            observed=row['counters']
            require(all(type(v) is int and v>=0 for v in observed.values())
                    and all(observed.get(k,0)>=v for k,v in counts.get(rank,{}).items())
                    and (i!=len(wanted)-1 or observed==counts[rank]), 'EFFECT_CHECK_COUNTS')
            counts[rank]=observed
    return dict(**key,workers=sorted(initial),counters_per_worker=counts,
                all_hooks_removed=True,text_verified=False,qualification_granted=False)
