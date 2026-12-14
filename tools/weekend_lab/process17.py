"""Observe only this private container's PID namespace and cgroup during service startup."""
import time,json,os
from pathlib import Path
out=Path('/evidence/startup17.jsonl')
scope=Path('/sys/fs/cgroup')
keys=['memory.current','memory.peak','memory.events','memory.max','memory/memory.failcnt','memory/memory.max_usage_in_bytes','memory/memory.limit_in_bytes']
last=None
while Path('/proc/1').exists() and not Path('/evidence/DONE').exists():
    values={}
    for k in keys:
        try:values[k]=(scope/k).read_text().strip()
        except OSError:pass
    children={}
    for d in Path('/proc').glob('[0-9]*'):
        try:
            stat=(d/'stat').read_text()
            label,fields=stat[stat.index('(')+1:stat.rindex(')')],stat[stat.rindex(')')+2:].split()
            if d.name==str(os.getpid()) or label not in ('python','python3') and 'Vllm' not in label and 'VLLM' not in label:continue
            children[d.name]=[label,fields[0],fields[1],int(fields[21])*os.sysconf('SC_PAGE_SIZE'),int(fields[49])]
        except (OSError,ValueError,IndexError):pass
    sample=(values,children)
    if sample!=last:
        with out.open('a') as f:f.write(json.dumps(dict(time=time.time(),memory=values,processes=children))+'\n')
        last=sample
    time.sleep(.5)
