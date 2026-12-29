"""Verify the exact BF16 +Inf mask against real sampling and control boundaries."""
import numpy as np


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def locations(raw,shape):
    """Return the rows with both markers. Every other bit pattern must be finite."""
    require(len(shape)==2 and shape[0]>0 and shape[1]==248320,'OUTPUT_TRACE_SHAPE')
    data=np.frombuffer(raw,dtype='<u2').reshape(shape)
    special=(data & 0x7f80)==0x7f80
    valid=np.flatnonzero(special[:,0])
    require(np.count_nonzero(special)==2*len(valid) and
            np.all(data[valid,0]==0x7f80) and np.all(data[valid,124160]==0x7f80),
            'OUTPUT_TRACE_NON_TARGET')
    return valid.tolist()


def audit(indices,observed,read):
    """Qwen4 A2 TP2 only. A step can contain prefill rows discarded by the sampler."""
    require(set(indices)=={'0','1'} and len(indices['0'])==len(indices['1'])>0,
            'OUTPUT_TRACE_RANKS')
    count=len(indices['0'])
    require(set(observed)=={f'device/logits-rank-{rank}/{i:05d}.bin'
                            for rank in indices for i in range(1,count+1)},'OUTPUT_TRACE_COVERAGE')
    def get(i):
        vals=[observed[f'device/logits-rank-{rank}/{i:05d}.bin'] for rank in indices]
        require(vals[0]==vals[1],'OUTPUT_TRACE_REPLICAS')
        return vals[0]
    def trace(rows):
        require([x['rank'] for x in rows]==[0,1],'OUTPUT_TRACE_MEMBERS')
        a,b=[r['value']['trace'] for r in rows]
        require(a==b and not a['dropped'] and not a['failed'],'OUTPUT_TRACE_COUNTERS')
        return a['calls']

    on_start=prev=None
    waves=[]
    total=0
    for i in range(4):
        rows=read('query-'+str(i))['ranks']
        end=trace(rows)
        stats=[r['value']['report'] for r in rows]
        for rank,stat in enumerate(stats):
            p=stat['nonfinite']
            require(p['global_column']==124160*rank and stat['steps']==p['joined'] and
                    stat['steps']==stats[0]['steps'] and p['received_rows']==p['changed']
                    and not stat['attempts']['failed'],'OUTPUT_TRACE_OWNER')
        if prev is None:
            prev=on_start=end-stats[0]['steps']
            require(on_start>=len(read('base')['tokens'][0]),'OUTPUT_TRACE_BASE')
        require(end-on_start==stats[0]['steps'] and prev<end<=count,'OUTPUT_TRACE_INTERVAL')
        calls=[get(j) for j in range(prev+1,end+1)]
        valid=sum(map(len,calls))
        total+=valid
        require(valid==sum(map(len,read('work-'+str(i))['tokens'])) and valid>0 and
                all(s['nonfinite']['received_rows']==total for s in stats),'OUTPUT_TRACE_ROWS')
        waves.append(dict(first=prev+1,last=end,rows=valid,changed_rows=calls))
        prev=end
    final=trace(read('idle')['ranks'])
    require(count==final>prev and all(not get(j) for j in range(1,on_start+1))
            and all(not get(j) for j in range(prev+1,final+1)),'OUTPUT_TRACE_OFF')
    require(read('close')['recovery_proven'] and read('result')['audit'],'OUTPUT_TRACE_CLEAN')
    return dict(columns=[0,124160],waves=waves,before=on_start,after=final-prev,
                finite_before_and_after=True,rows=total,positive_per_rank=2*total)
