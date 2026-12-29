"""Route source-to-destination replay for the archived TP1, non-SP AllGather path."""
import json
from collections import Counter

from fault_injection.b3.service_expert_ownership import Placement, join_gather
from ep_observation_review import review
from ep_permutation import _trace
from replica_archive import check, engine_map, read


def replay(folder,report):
    files,_,_=read(folder,report['archive'])
    check(engine_map(files['device/trial.log'].decode(errors='replace'))==report['groups'],
          'EP_LAUNCH_MAP')
    proof=review(files,report)
    run=proof['run']
    order=proof['ordered_dp']
    ep=report['census']['ep']
    final=json.loads(files['device/'+run+'-api-0/discovery-final.json'])
    engines={r['rank']:r['replica']['engine'] for r in final['identity']}
    check(set(ep)==set(order)==set(engines) and
          all(engines[r]==report['groups']['assigned'][str(r)]['dp'] and
              ep.index(r)==report['groups']['assigned'][str(r)]['ep'] for r in ep),'EP_LABELS')
    records={r['rank']:r['ep_observation']['rows'] for r in final['status']}
    slots={r:report['groups']['experts_by_ep'][str(i)] for i,r in enumerate(ep)}
    observed=[]
    # This historical image logged the dense local->global table at startup.
    # Invert only those recorded slots. No live tensor map was captured.
    n=sum(map(len,slots.values()))
    for r in ep:
        mapping=[-1]*n
        for i,physical in enumerate(slots[r]):
            mapping[physical]=i
        observed.append(dict(rank=r,ep=ep,epoch=run,slots=len(slots[r]),mapping=mapping))
    approved={r:tuple(range(i*(n//len(ep)),(i+1)*(n//len(ep)))) for i,r in enumerate(ep)}
    layout=Placement.verify(epoch=run,members=ep,placements=approved,observations=observed,
                            physical_to_logical=range(n),experts=n)
    traffic=Counter()
    tracks=[]
    for k,step in enumerate(proof['steps']):
        parts=[]
        rows=[records[r][k] for r in order]
        _trace(rows,step,[slots[r] for r in order],strict=False,destinations=parts)
        if not any(step['valid']):
            check(not parts,'EP_INACTIVE')
            continue
        origin=[(engines[r],pos) if pos<valid else None
                for r,valid in zip(order,step['valid'],strict=True) for pos in range(step['extent'])]
        by_rank=dict(zip(order,parts,strict=True))
        result=join_gather(layout,[(r,by_rank[r]) for r in ep],origins=origin,engines=engines)
        actual={(src,dst):cnt for src,dst,cnt in result['counts']}
        check(all(actual.get((engines[src],dst),0)==step['effective'][i][j]
                  for i,src in enumerate(order) for j,dst in enumerate(order))
              and result['remote_to_idle']==step['remote_to_idle'],'EP_TRAFFIC')
        traffic.update(actual)
        tracks.append(dict(step=step['sequence'],**result))
    return dict(run=run,archive=report['archive'],observed_ep=ep,ordered_dp=order,
                calls=proof['calls_per_worker'],business=len(tracks),
                active_routes=traffic.total(),per_source=[[s,r,v]for (s,r),v in sorted(traffic.items())],
                remote=sum(row['across_engines']for row in tracks),
                to_idle=sum(row['remote_to_idle']for row in tracks),steps=tracks,
                scope='First routed layer only. Positions are local rows, without choice identity.',
                source='Launch placement and signed dispatch, compared against effective combine slots.',
                placement_reread=False,weight_readback=False,full_batch_bits=False,
                injected=False,qualification_granted=False)
