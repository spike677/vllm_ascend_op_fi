"""Compare the raw samples around the first divergent OFF check without a retry."""
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np
from q4_preflight19 import O, check, read, sha
from q4_compare19 import pack

OUT=O/'service20'


def review():
    proof=read(OUT/'r6-review.json')
    path=Path('.codex-tmp/dcat-blue-1215-service-r6/evidence.tar.gz')
    with path.open('rb') as stream:
        check(hashlib.file_digest(stream,'sha256').hexdigest()==proof['archive'],'ARCHIVE')
    raw={}
    with tarfile.open(path,'r|gz') as tg:
        for x in tg:
            if x.isfile() and x.name.startswith('device/'):
                raw[x.name[7:]]=tg.extractfile(x).read()
    def record(name):return json.loads(raw[name+'.json'])
    def case(name,k):return record('attempt-0/'+name+'-cfe/'+k)
    for key,h in record('files').items():
        check(sha(raw[key])==h,'FILE:'+key)
    key='weight_scale'
    boot=record('initial')['identity']
    history=[]
    for item in ('weight','saturation','shared_int8','requant_scale','requant','previous',key):
        idle=case(item,'idle')
        check(idle['identity']==boot and idle['active_key'] is None and not idle['inflight'] and
              all(r['value']['report']==dict(idle=True,pins=0) for r in idle['ranks']),'IDLE')
        before,after=case(item,'base'),case(item,'restored')
        check(before['prompts']==after['prompts']==case('weight','base')['prompts'],'PROMPTS')
        history.append(dict(item=item,base=before['tokens'],off=after['tokens'],cached=[before['cached'],after['cached']]))
    close=case(key,'close')
    check(close['recovery_proven'] and all(r['idle_audit'] and r['bytes_verified'] and r['restored'] and
         len(r['final']['physical_recovery'])==2 and all(x['restored_sha256']==x['before_sha256']
         for x in r['final']['physical_recovery']) for r in close['ranks']),'WEIGHT_RECOVERY')
    def steps(name,stage):
        values=[r['value']['trace'] for r in case(name,stage)['ranks']]
        check(len(values)==2 and all(v==values[0] and not v['failed'] and v['dropped']==0 for v in values),'TRACE')
        return values[0]['calls']
    def logits(rank,i):
        label='logits-rank-'+str(rank)+'/'
        blob=raw[label+('%05d.bin'%i)]
        entry=json.loads(raw[label+'index.jsonl'].splitlines()[i-1])
        check(entry['step']==i and entry['sha256']==sha(blob) and entry['dtype']=='torch.bfloat16','TENSOR')
        return (np.frombuffer(blob,dtype='<u2').astype('<u4')<<16).view('<f4').reshape(entry['shape'])
    # The first active request has one prompt and four steps. The previous idle
    # and the first query delimit the array baseline on this isolated instance.
    cases=[('previous-recovered',steps('previous','query-3')+1,steps('previous','idle')),
           ('before-enable',steps('previous','idle')+1,steps(key,'query-0')-4),
           ('after-clean',steps(key,'query-3')+1,steps(key,'idle'))]
    tensors={}
    for stage,first,last in cases:
        ranks=[]
        for rank in (0,1):
            arrays=[logits(rank,i) for i in range(first,last+1)]
            check(len(arrays[0])==1 and sum(map(len,arrays))==12,'BATCH')
            x=arrays[0][0]
            ids=x.argsort()[-5:][::-1]
            ranks.append(dict(rank=rank,sequence=[len(a) for a in arrays],
                        finite=all(bool(np.isfinite(a).all()) for a in arrays),top5=ids.tolist(),
                        scores=x[ids].tolist(),score_220=float(x[220]),score_561=float(x[561]),
                        first_logits_fp32_sha256=sha(x.tobytes())))
        tensors[stage]=dict(first=first,last=last,ranks=ranks)
    check(history[-1]['off']==history[0]['base']!=history[-1]['base'],'DIFFERENCE')
    reassessed,=[i for i in proof['validated'] if i['row']==21 and i['reassessed']]
    check(reassessed['passed'] and reassessed['recovery_result']=='state_verified'
          and reassessed['off_token_difference'] and reassessed['audit'],'STATE_REVIEW')
    item=dict(source=proof['archive'],result='OFF_TOKEN_DRIFT',prefix_reported=history[-1]['cached'],
              history=history,first_steps=tensors,weight_restored=True,audit=True,initial_exact_pass=False,
              state_review='r6-review.json',state_recovery='state_verified',
              reason='偏差在本次写入前的第一题已经出现。清理后与前六轮正常结果一致，与本轮基线不同。保留首败。两 rank 恢复原址字节并清空资源，清理后新请求正常。状态复核通过，单次差异成因未定。',
              qualification_granted=False)
    (OUT/'r6-drift.json').write_bytes(pack(item))
    print([(k,v['ranks'][0]['top5'],v['ranks'][0]['sequence']) for k,v in tensors.items()])


if __name__=='__main__':
    review()
