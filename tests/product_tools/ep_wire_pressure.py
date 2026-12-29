"""Manual wire size regression. Run on a verified qprod154 archive from a test tree.

Only the old scheduler and packet data are original. The second TP peer,
gate digests, sampled words and positions are simulated. No qualification,
hardware or live use. Do not use this as a deployment or reader fixture.
"""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import torch
import test_ep_stack_call as case


def pressure(archive, sha):
    t=case.Stack('test_transfer')
    t.setUp()
    name=next(n for n in case.binding.EP_ALL if case.CONTRACTS[n].mode=='transfer')
    try:
        raw,c=t.cycle(name)
        from copy import deepcopy
        rows=deepcopy(raw);c.join_ep(rows,'report')
        print(c.members,c.owners.ep,len(c.layer_paths),len(json.dumps(rows,separators=(',',':'))))
        import random,re
        from fault_injection.b3 import service_expert_layers as ly
        rng=random.Random(194)
        template=case.decode_layers(rows[0]['report'],rows[0]['rank'],c.layer_paths)[0][0]['edges']
        pat=re.compile(r'[a-f0-9]{64}')
        def remake(sample,rank,path,layer):
            step=sample['step']
            src=sample['frame']
            dig={}
            edge=json.loads(pat.sub(lambda m:dig.setdefault(m.group(),rng.randbytes(32).hex()),json.dumps(template)))
            edge.update(path=path,rank=rank,step=step,layer=layer)
            scores=[rng.randbytes(32).hex() for _ in range(sample['extent']*2)]
            srcs=[];back=[]
            for i,(request,n) in enumerate(zip(src['requests'],src['counts'])):
                for j in range(n):
                    srcs.append(None if src['dummy'] else [request,i,j,scores[rank*sample['extent']+len(srcs)]])
                    back.append(None if src['dummy'] else [len(back),case.fingerprint([request,i,j])])
            edge.update(source=srcs,score_rows=scores,returned=back)
            def rnd(o):
                if isinstance(o,dict):
                    for k,x in o.items():
                        if k=='words':o[k]=[rng.randrange(65536) for _ in x]
                        else:rnd(x)
                elif isinstance(o,list):
                    for v in o:rnd(v)
            rnd(edge)
            return dict(sample,edges=edge)
        from dcatpfi_tools.service_ep_wire import segments,read_pages,_json
        from dcatpfi_tools.service_socket import MAX_RESPONSE
        totals=[]
        assert sha=='418de482b732ffd597c6d949b4c271eadb1313adc25e45e138a15a58395cf253'
        for api in ['dcat','cfe']:
            profiles=[]
            received=[]
            reports=json.load(archive.extractfile('device/'+api+'-batch_scale_crowding-query-4.json'))['ranks']
            for rank,w in enumerate(reports):
                rep=w['value']['report']
                raw=ly.decode_layers(rep,rank,rep['paths'])
                layers=[[remake(rec,rank,path,l) for rec in layer] for l,(path,layer) in enumerate(zip(rep['paths'],raw))]
                frames=ly.encode_layers(rep['epoch'],rank,rep['paths'],layers,columns=True)
                pathed=dict(rep,**frames,column_returns={k:dict(steps=rep['steps']) for k in rep['paths']})
                assert ly.decode_layers(pathed,rank,rep['paths'])==layers
                received.append(pathed)
                profiles.append(dict(step=rep['steps'],worker=rank,wire_bytes=sum(len(x['data'])for x in pathed['frames']),raw_bytes=sum(x['size'] for x in pathed['frames']),end_layers=pathed['column_pages']))
                print(api,profiles[-1],flush=True)
            # Synthetic transport sizing only: new envelope replicates two receipt profiles.
            query=dict(exit_code=0,identity=[dict(rank=i)for i in range(4)],ranks=[dict(rank=i,ok=True,value=dict(report=received[i//2])) for i in range(4)])
            clean=dict(exit_code=0,outcome='applied',recovery_proven=True,evidence=dict(prepared_workers=[dict(rank=i,boot=str(i),report=dict(frame_source=ly.PREFIX_SOURCE))for i in range(4)],applied=[dict(rank=i,boot=str(i),ok=True,final=received[i//2])for i in range(4)]))
            for action,item in [('status',query),('clean',clean)]:
                initial=_json(item)
                head,*stream=segments(action,initial,MAX_RESPONSE)
                back=read_pages(io.BytesIO(b''.join(stream)),action,json.loads(head),MAX_RESPONSE)
                assert _json(back)==initial
                totals.append(dict(api=api,action=action,workload=profiles,pages=len(stream),endpoints=len(back.get('ranks',[]) or back['evidence']['applied']),metadata=len(head),max_page=max(map(len,stream)),exact=True,bytes=len(initial),sha256=hashlib.sha256(initial).hexdigest()))
                del initial,head,stream,back
        out=dict(scope='synthetic wire sizing only; mirrors two workload distributions; no EP4 dispatch claim',cases=totals,archive=sha,source='qprod154 steps + randomized column witness payloads',seed=194,devices_used=False,qualification_granted=False)
        return out
    finally:t.doCleanups()


if __name__=='__main__':
    torch.set_num_threads(1)
    with Path(sys.argv[1]).open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
        stream.seek(0)
        with tarfile.open(fileobj=stream,mode='r:gz') as tar:
            result=pressure(tar,digest)
    if len(sys.argv)==3:
        if result!=json.loads(Path(sys.argv[2]).read_bytes()):
            raise ValueError('DIFFERENT_PRESSURE_RESULT')
    print(json.dumps(result,sort_keys=True))
