"""Check Qwen4 captured BF16 tensors independently of CLI token comparisons."""
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from q4_compare19 import pack
from q4_preflight19 import check, sha, read
from service_review20 import OUTPUT, read_archive


def count(blob,shape):
    data=np.frombuffer(blob,dtype='<u2')
    check(len(shape)==2 and len(data)==shape[0]*shape[1] and min(shape)>0,'BF16_SHAPE')
    special=data[(data & 0x7f80)==0x7f80]
    return dict(nan=int(np.count_nonzero(special & 127)),
                pos_inf=int(np.count_nonzero(special==0x7f80)),
                neg_inf=int(np.count_nonzero(special==0xff80)))


def report(formal):
    joined=read(OUTPUT/(formal+'-join.json'))
    tag=joined['measured']
    base=Path('.codex-tmp/dcat-blue-1215-service-'+tag)
    files,hashes,meta=read_archive(base)
    check(meta['archive']==joined['measurement_archive'] and not joined['qualification_granted'],'ORIGINAL')
    def doc(k):
        return json.loads(files['device/'+k+'.json'])
    group=[str(x['rank']) for x in doc('initial')['identity']]
    check(set(group)==joined['measured_logits'].keys(),'RANKS')
    indices={}
    for rank in group:
        idx='device/logits-rank-'+rank+'/index.jsonl'
        check(hashes[idx]==joined['measured_logits'][rank]['index'],'INDEX')
        indices[rank]=[json.loads(x) for x in files[idx].splitlines()]
    rows={}
    for rank,entries in indices.items():
        for i,x in enumerate(entries,1):
            path=f'device/logits-rank-{rank}/{i:05d}.bin'
            check(i==x['step'] and x['dtype']=='torch.bfloat16' and x['sha256']==hashes[path],'TENSOR')
            rows[path]=x
    found={}
    positions={}
    proxy=set(joined['variants'])=={'projection.nonfinite'}
    if proxy:
        import importlib.util
        from service_trial21 import OUTPUT_WHEEL
        check(joined['artifact']==OUTPUT_WHEEL,'OUTPUT_TRACE_ARTIFACT')
        spec=importlib.util.spec_from_file_location('output_trace',Path(__file__).resolve().parents[1]/
                                                    'service_validation'/'output_trace.py')
        trace=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trace)
    with tarfile.open(base/'evidence.tar.gz','r|gz') as tar:
        for entry in tar:
            if entry.name in rows:
                raw=tar.extractfile(entry).read()
                check(sha(raw)==hashes[entry.name],'TENSOR_SHA')
                found[entry.name]=count(raw,rows[entry.name]['shape'])
                if proxy:
                    positions[entry.name]=trace.locations(raw,rows[entry.name]['shape'])
    check(rows.keys()==found.keys(),'COVERAGE')
    ranges={}
    for row,case in joined['variants'].items():
        folder='attempt-0/'+case['recipe']['mode']+'-dcat/'
        def boundary(label):
            query=doc(folder+label)
            check([str(r['rank']) for r in query['ranks']]==group,'MEMBERS')
            traces=[r['value']['trace'] for r in query['ranks']]
            check(all(v and v['calls']==traces[0]['calls'] and not v['dropped']
                      and not v['failed'] for v in traces),'BOUNDARY')
            return traces[0]['calls']
        a,b=boundary('query-3'),boundary('idle')
        check(0<a<b and doc(folder+'close')['recovery_proven'] and doc(folder+'result')['audit'],'CLEAN')
        ranges[row]=dict(first=a+1,last=b,restored=hashes['device/'+folder+'restored.json'],
                         rows_per_call=[x['shape'][0] for x in indices[group[0]][a:b]],
                         nonfinite={k:v for k,v in found.items() if a<int(Path(k).stem)<=b and any(v.values())})
    more={}
    if proxy:
        more['output_proof']=trace.audit(indices,positions,lambda k:doc(folder+k))
    if set(joined['variants'])=={'matmul.accumulation_range'}:
        from service_trial21 import RANGE_WHEEL, range_checks
        check(joined['artifact']==RANGE_WHEEL,'RANGE_TRACE_ARTIFACT')
        more['range_proof']=range_checks().logits(indices,found,lambda k:doc(folder+k))
    return dict(archive=meta['archive'],traces=joined['measured_logits'],**more,
                same_indices=all(o==indices[group[0]] for o in indices.values()),
                nonfinite_tensors={k:v for k,v in found.items() if any(v.values())},
                post_clean=ranges,formal_logits=False,qualification_granted=False,
                scope='Isolated step captures only. Chunked prefills and scheduler reordering prevent choice-level alignment.')


if __name__=='__main__':
    note=report(sys.argv[1])
    (OUTPUT/(sys.argv[1]+'-logits.json')).write_bytes(pack(note))
    print(note['same_indices'],len(note['nonfinite_tensors']),
          [(k,v['rows_per_call'],len(v['nonfinite'])) for k,v in note['post_clean'].items()])
