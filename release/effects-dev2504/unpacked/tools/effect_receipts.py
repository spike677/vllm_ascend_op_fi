"""Offline acceptance of independently captured native effect control logs."""
import hashlib
import json

from dcatpfi_tools.effect_client import _unique, review
from dcatpfi_tools.effect_distribution import require
from dcatpfi_tools.effect_worker import PROTOCOL


def cycle(controls, lines, groups, model, *, confirm_port=None):
    """Bind a successful operation, active queries, clean and readback to the launch roster.

    Keep earlier failed attempts as separate evidence. Do not upgrade the CLI
    confirmation and do not infer anything about generated text from counters.
    """
    require(confirm_port is None or type(confirm_port) is int and 0<confirm_port<65536,
            'EFFECT_CHECK_PORT')
    wanted = [c['receipt'] for c in controls]
    require(len(wanted)>=4 and len(set(wanted))==len(wanted), 'EFFECT_CHECK_STAGES')
    expected = {k:(e,list(tp)) for e,tp in enumerate(groups) for k in tp}
    require(expected and len(expected)==sum(map(len,groups)), 'EFFECT_CHECK_MEMBERS')
    by_receipt = {k:[] for k in wanted}
    alias = hashlib.sha256(model.encode()).hexdigest()
    decoder = json.JSONDecoder(object_pairs_hook=_unique)
    for line in lines:
        if 'DCAT_EFFECT_RECEIPT ' not in line:
            continue
        item,_ = decoder.raw_decode(line.split('DCAT_EFFECT_RECEIPT ',1)[1])
        if item['receipt'] in by_receipt:
            require(item.pop('model_sha256')==alias, 'EFFECT_CHECK_ALIAS')
            by_receipt[item['receipt']].append(dict(item,model=model))
    initial,counts={},{}
    fenced = False
    operations=['inject']+['query']*(len(wanted)-3)+['clean','query']
    phases=['active']*(len(wanted)-2)+['clean','clean']
    key={k:controls[0][k] for k in ('generation','effect','level')}
    selection=controls[0].get('scope','generation')
    require(selection in ('generation','body','auto') and
            all(c.get('scope','generation')==selection for c in controls),'EFFECT_CHECK_SCOPE')
    if selection!='generation':
        key['scope']=selection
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
                and actual.get('scope','generation')==selection
                and all(request.get(k)==actual.get(k)==v for k,v in key.items()), 'EFFECT_CHECK_REPLY')
        for row in rows:
            rank=row['rank']
            require(expected.get(rank)==(row['engine'],row['tp']) and
                    initial.setdefault(rank,row['boot'])==row['boot'], 'EFFECT_CHECK_MEMBER')
            require(not row.get('sampling_error') and row['attached']==(phase=='active')
                    and (phase=='active' or row['pending']==0), 'EFFECT_CHECK_CLEAN')
            if row.get('sampling',{}).get('target')=='apply_sampling_params':
                fenced = True
            if confirm_port is not None and phase=='clean':
                # The native stop fence covers the whole operation, including
                # workers whose final readback lacks optional sampler details.
                kv=row.get('transfer',{})
                require((not fenced or row.get('stopped') is True)
                        and not (kv.get('pending') or kv.get('deferred') or kv.get('guard_error')),
                        'EFFECT_CHECK_CLEAN')
            observed=row['counters']
            require(all(type(v) is int and v>=0 for v in observed.values())
                    and all(observed.get(k,0)>=v for k,v in counts.get(rank,{}).items())
                    and (i!=len(wanted)-1 or observed==counts[rank]), 'EFFECT_CHECK_COUNTS')
            counts[rank]=observed
    # Read-only by default. Only the exact partial clean can close an owned
    # retry record, after independent logs and final readback cover all groups.
    if confirm_port is not None and controls[-2]['confirmation']=='first_group_only':
        from dcatpfi_tools.effect_client import acknowledge_stop
        receipt=controls[-2]['receipt']
        acknowledge_stop(confirm_port,dict(protocol=PROTOCOL,model=model,
                         action='clean',receipt=receipt,**key),by_receipt[receipt])
    return dict(**key,workers=sorted(initial),counters_per_worker=counts,
                all_hooks_removed=True,text_verified=False,qualification_granted=False)


def main():
    """Verify local evidence and optionally close the matching local retry record."""
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(allow_abbrev=False,description='Verify correlated effect CLI and native Worker receipts offline')
    parser.add_argument('--model',required=True)
    parser.add_argument('--confirm-port',type=int,metavar='PORT',
                        help='After all ranks verify, mark the matching local first-group stop '
                             'closed for this model and port. No RPC. Omit for read-only review.')
    parser.add_argument('--groups',required=True,help='JSON TP members ordered by DP index, from launch logs')
    parser.add_argument('--log',type=Path,required=True,help='combined Worker log for this instance')
    parser.add_argument('controls',nargs='+',type=Path,help='inject query [query ...] clean query JSON files in order')
    args=parser.parse_args()
    try:
        groups=json.loads(args.groups)
        require(type(groups) is list and groups and all(
            type(g) is list and len(g)>0 and all(type(k) is int and k>=0 for k in g)
            for g in groups), 'EFFECT_CHECK_MEMBERS')
        outputs=[json.loads(p.read_text(encoding='utf-8-sig'),object_pairs_hook=_unique) for p in args.controls]
        with args.log.open(encoding='utf-8',errors='replace') as lines:
            result=cycle(outputs,lines,groups,args.model,confirm_port=args.confirm_port)
    except (OSError,ValueError,KeyError,IndexError,TypeError,AttributeError) as exc:
        print(json.dumps(dict(verification='unconfirmed',reason=str(exc)[:240])))
        return 4
    if args.confirm_port is not None:
        confirmation=outputs[-2]['confirmation']
        result.update(clean_confirmation=confirmation,
                      stop_acknowledged=confirmation=='first_group_only')
    print(json.dumps(dict(verification='all_groups',**result),sort_keys=True))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
