"""Independent join of writer calls, scheduled requests and free-barrier proofs."""
from collections import Counter


def check(records,status,position,proofs,members):
    assert sorted(r['rank'] for r in records)==sorted(members),'ROLE_KV_FRAME_RANKS'
    schedules=[]
    for record in records:
        frames=record.get('frame_records',[])
        assert frames and len(frames)==record['frames'],'ROLE_KV_FRAME_MISSING'
        previous=-1;schedule=[]
        for f in frames:
            assert type(f['sequence']) is int and f['sequence']>previous,'ROLE_KV_FRAME_SEQUENCE'
            previous=f['sequence']
            assert f['scheduled'] and all(type(v) is int and v>0 for v in f['scheduled'].values()),'ROLE_KV_FRAME_SCHEDULE'
            schedule.append((f['sequence'],sorted(f['scheduled'].items())))
        schedules.append(schedule)
    assert all(s==schedules[0] for s in schedules),'ROLE_KV_FRAME_RANK_JOIN'
    record=next(r for r in records if r['rank']==position['rank'])
    targets=record['targets'];index=[t['name'] for t in targets].index(position['site'])
    counts=[0,0,0];expected=Counter();batch=False
    for frame in record['frame_records']:
        delta=frame['target_count_delta']
        assert len(delta)==len(targets) and all(len(d)==3 and all(type(v) is int and v>=0 for v in d) for d in delta),'ROLE_KV_FRAME_COUNTS'
        applied,consumed,failed=delta[index]
        assert applied in (0,1) and failed==0,'ROLE_KV_WRITER_MULTIPLICITY'
        for i,v in enumerate(delta[index]):counts[i]+=v
        if applied:
            expected.update(frame['scheduled'].keys());batch|=len(frame['scheduled'])>1
    assert counts==[position[k] for k in ('applied','consumed','failed')],'ROLE_KV_FRAME_COUNT_JOIN'
    assert Counter(p['request_id'] for p in proofs)==expected,'ROLE_KV_REQUEST_WRITE_JOIN'
    assert set(status['requests'])==set(expected),'ROLE_KV_REQUEST_COVERAGE'
    if len(expected)>1:assert batch,'ROLE_KV_NO_SHARED_WRITER_FRAME'
