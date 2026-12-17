"""CPU counterexamples using the signed destinations from a read-only DP2 run."""
from collections import Counter
from hashlib import sha256
import json

import torch

from ep_observation_review import one
from ep_permutation import classes, matrix
from ep_return import return_review
from fault_injection.b3.service_catalogue import CONTRACTS, OVERFLOW_NAME
from fault_injection.b3.service_dispatch_ops import checked_dispatch, overflow_weights
from replica_archive import check


def reference(routes, experts, factor, *, source_order=False):
    """Independent oracle on (physical row, column, logical id, destination slot).

    This diagnostic only covers the identity expert map and one physical owner
    per expert. Source-major order is intentionally wrong as a control.
    """
    if not routes:
        return None, 0, set()
    hist = Counter(e for _, _, e, _ in routes)
    winner = min(hist, key=lambda e: (-hist[e], e))
    budget = ((len(routes) + experts - 1) // experts) * factor
    selected = [(dest, i, j) for i, j, e, dest in routes if e == winner]
    check(len({x[0] for x in selected}) == len(selected), 'EP_SLOT_COLLISION')
    selected.sort(key=lambda x:x[1:] if source_order else x[0])
    return winner, budget, {(i, j) for _, i, j in selected[budget:]}


def contrast(routes, extent, experts, factor):
    check(len(set((i,j) for i,j,_,_ in routes)) == len(routes) and
          all(0<=i<extent*2 and 0<=e<experts and dest>=0 for i,j,e,dest in routes),
          'EP_CONTROL_DOMAIN')
    winner, budget, target = reference(routes, experts, factor)
    _, _, naive = reference(routes, experts, factor, source_order=True)
    parts = [reference([x for x in routes if x[0]//extent==src], experts, factor)
             for src in (0, 1)]
    separate = parts[0][2] | parts[1][2]
    def delta(alt):
        return dict(affected=len(alt), missed=len(target-alt), unrelated=len(alt-target))
    return target, dict(expert=winner, capacity=budget, excess=len(target),
                        selected_sha256=sha256(json.dumps(sorted(target)).encode()).hexdigest(),
                        source_order=delta(naive), split=delta(separate),
                        local_targets=[p[0] for p in parts])


def step_control(rows, step, owners):
    """Compare actual slot order with the installed primitive on membership bits."""
    spans, tags = classes(rows, step)
    check(bool(spans) and len(rows)==len(owners)==2 and
          sorted(owners[0]+owners[1])==list(range(256)), 'EP_CONTROL_OWNERS')
    cfg = CONTRACTS[OVERFLOW_NAME]
    routes = []
    changed = set()
    target = None
    remote = set()
    for index, (record, owner) in enumerate(zip(rows, owners, strict=True)):
        check(len(owner)==128 and owner==list(range(owner[0],owner[0]+128)), 'EP_CONTROL_LAYOUT')
        calls = record['events']
        selection = one(calls,'_select_experts')
        dispatch = one(calls,'token_dispatch')
        combine = one(calls,'npu_moe_token_unpermute')
        fused = one(calls,'fused_experts')
        signed = matrix(combine['expanded_digest'],combine['expanded'])
        check(selection['selected']==fused['ids'] and
              dispatch['expanded_digest']==combine['expanded_digest'], 'EP_CONTROL_IDS')
        plan = checked_dispatch(matrix(selection['logical'],selection['selected']),
                    matrix(dispatch['physical'],fused['ids']),signed.flatten(),
                    torch.tensor(fused['counts']),spans,experts=256,local_start=owner[0])
        # Only the effective participation bits are retained by the observer.
        # These neither reconstruct the real BF16 weights nor mask any on-device NaN.
        indicator = torch.tensor(combine['effective'],dtype=torch.bfloat16)
        after, stats = overflow_weights(plan,indicator,cfg)
        key = (stats['expert'],stats['capacity'],stats['over_capacity'])
        if target is None:
            target = key
        check(target==key, 'EP_CONTROL_DISAGREEMENT')
        moved = {tuple(x) for x in torch.nonzero(after!=indicator).tolist()}
        check(not moved & changed and all(tags[i]=='valid' and
              plan.logical[i][j] in owner for i,j in moved), 'EP_CONTROL_OTHER_ROW')
        changed.update(moved)
        for i in plan.valid:
            for j,e in enumerate(plan.logical[i]):
                check(combine['finite'][i][j] and combine['effective'][i][j] == (e in owner),
                      'EP_CONTROL_READER')
                if e in owner:
                    routes.append((i,j,e,abs(int(signed[i,j]))))
                    if not step['valid'][index]:
                        remote.add((i,j))
    check(len(routes)==8*sum(step['valid']), 'EP_CONTROL_CARDINALITY')
    true, out = contrast(routes,step['extent'],256,cfg.gain)
    check((out['expert'],out['capacity'],out['excess'])==target and true==changed,
          'EP_CONTROL_REFERENCE')
    return dict(sequence=step['sequence'],valid=step['valid'],routes=len(routes),
                idle_destination=len(remote), excess_on_idle=len(remote & true), **out)


def order_review(files, report):
    from ep_observation_review import review
    reader = return_review(files, report)
    summary = review(files, report)
    view = json.loads(files['device/'+report['run']+'-api-0/discovery-final.json'])
    ranks = {x['rank']:x['ep_observation']['rows'] for x in view['status']}
    order = reader['ordered_dp']
    owners = [report['groups']['experts_by_ep'][str(report['census']['ep'].index(i))]
              for i in order]
    results = [step_control(rows,step,owners) for rows, step in
               zip(zip(*(ranks[i] for i in order),strict=True),summary['steps'],strict=True)
               if any(step['valid'])]
    totals = {key:sum(row[key] for row in results)
              for key in ('routes','excess','idle_destination','excess_on_idle')}
    check(totals['idle_destination']==summary['remote_to_idle'] and
          totals['routes']==8*reader['actual_business_positions'], 'EP_CONTROL_SUM')
    for mode in ('source_order','split'):
        counts = Counter()
        for row in results:
            counts.update(row[mode])
            counts['different_steps'] += int(bool(row[mode]['missed'] or row[mode]['unrelated']))
        totals[mode] = dict(counts)
    return dict(archive=report['archive'],wheel=report['wheel'],run=report['run'],
                site=reader['site'],steps=results,totals=totals,observed_routes=True,
                cpu_indicator_only=True,real_weight_values_retained=False,actual_overflow_writes=0,
                strict_batch_passed=reader['strict_batch_passed'],qualification_granted=False)
