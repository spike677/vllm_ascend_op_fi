"""KV writer call counts are per frame; restoration is per request write."""
from collections import Counter


def request_writes(record,status,site,applied,consumed):
    requests=set(status.get('requests',[]))
    if record is None:
        return Counter({next(iter(requests)):applied}) if len(requests)==1 else None
    try:
        frames=record['frame_records'];targets=record['targets']
        if not frames or len(frames)!=record['frames']:return None
        if [t['name'] for t in targets]!=[t['name'] for t in status['targets']]:return None
        index=[t['name'] for t in targets].index(site)
        expected=Counter();counts=[0,0,0];previous=-1;batch=False
        for frame in frames:
            sequence=frame['sequence'];scheduled=frame['scheduled'];delta=frame['target_count_delta']
            if type(sequence) is not int or sequence<=previous:return None
            previous=sequence
            if not scheduled or not set(scheduled)<=requests or any(type(v) is not int or v<=0 for v in scheduled.values()):return None
            if len(delta)!=len(targets) or any(len(d)!=3 or any(type(v) is not int or v<0 for v in d) for d in delta):return None
            a,c,f=delta[index]
            if a not in (0,1) or f:return None
            for i,v in enumerate((a,c,f)):counts[i]+=v
            if a:expected.update(scheduled.keys());batch|=len(scheduled)>1
        if counts!=[applied,consumed,0] or set(expected)!=requests:return None
        if len(requests)>1 and not batch:return None
        return expected
    except (KeyError,TypeError,ValueError,IndexError):
        return None
