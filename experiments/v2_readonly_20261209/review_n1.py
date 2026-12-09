"""Offline N1 boundary review and descriptive baseline noise; no acceptance gate."""
import collections
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np


def load(path):return json.loads(Path(path).read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def tensor(root,event):
    p=root/event['file'];assert sha(p)==event['sha256']
    dtype=event['dtype']
    if dtype=='torch.bfloat16':return (np.frombuffer(p.read_bytes(),dtype='<u2').astype(np.uint32)<<16).view(np.float32).reshape(event['shape'])
    names={'torch.float16':'<f2','torch.float32':'<f4','torch.float64':'<f8','torch.int64':'<i8','torch.int32':'<i4','torch.bool':'?','torch.int8':'i1','torch.uint8':'u1'}
    return np.frombuffer(p.read_bytes(),dtype=names[dtype]).reshape(event['shape'])


def numerical(a,b):
    if a.shape!=b.shape:return dict(shape_mismatch=True)
    a=a.astype(np.float64);b=b.astype(np.float64)
    finite=np.isfinite(a)&np.isfinite(b);delta=np.abs(a[finite]-b[finite])
    return dict(max_abs=float(delta.max()) if delta.size else None,rms=float(np.sqrt(np.mean(delta**2))) if delta.size else None,
        nonfinite_left=int(np.count_nonzero(~np.isfinite(a))),nonfinite_right=int(np.count_nonzero(~np.isfinite(b))))


def logits_stats(a,b):
    a=a.astype(np.float64).reshape(-1);b=b.astype(np.float64).reshape(-1)
    result=numerical(a,b)
    if not np.isfinite(a).all() or not np.isfinite(b).all():return result
    order=[np.argsort(x,kind='stable')[-5:][::-1] for x in (a,b)]
    result.update(top1=[int(x[0]) for x in order],top1_equal=bool(order[0][0]==order[1][0]),
        top2_margin=[float(x[o[0]]-x[o[1]]) for x,o in zip((a,b),order)],top5_overlap=len(set(order[0])&set(order[1]))/5)
    la=a-(np.max(a)+np.log(np.exp(a-np.max(a)).sum()));lb=b-(np.max(b)+np.log(np.exp(b-np.max(b)).sum()))
    pa=np.exp(la);pb=np.exp(lb)
    result.update(kl_left_right=float(np.sum(pa*(la-lb))),kl_right_left=float(np.sum(pb*(lb-la))),
        probability_l1=float(np.abs(pa-pb).sum()),centered_max_abs=float(np.max(np.abs((a-a.mean())-(b-b.mean())))))
    return result


def boundary_pair(root,a,b,folder='boundaries'):
    rows=[]
    for rank in (0,1):
        ds=[root/folder/n/('rank'+str(rank)) for n in (a,b)];ts=[load(d/'manifest.json') for d in ds]
        assert all(t['removed'] and not t['errors'] and not t['truncated'] for t in ts)
        diffs=[];same=[];matched=True
        for i,(x,y) in enumerate(zip(ts[0]['events'],ts[1]['events'])):
            if (x['kind'],x['name'])!=(y['kind'],y['name']):
                matched=False;diffs.append(dict(sequence=i,kind='UNALIGNED_EVENTS',left=[x['kind'],x['name']],right=[y['kind'],y['name']]));break
            changed=[]
            if len(x['tensors'])!=len(y['tensors']):matched=False;diffs.append(dict(sequence=i,kind='UNALIGNED_TENSOR_TREE'));break
            for u,v in zip(x['tensors'],y['tensors']):
                assert u['path']==v['path']
                aa=tensor(ds[0],u);bb=tensor(ds[1],v)
                if u['sha256']!=v['sha256'] or u['shape']!=v['shape'] or u['dtype']!=v['dtype']:
                    item=dict(path=u['path'],left_shape=u['shape'],right_shape=v['shape'],metrics=numerical(aa,bb))
                    if x['kind']=='qsa_output' and aa.shape==bb.shape and aa.ndim==2:
                        item.update(rows_different_order=int(np.count_nonzero(np.any(aa!=bb,axis=1))),
                            rows_different_raw_integer_multiset=int(np.count_nonzero(np.any(np.sort(aa,axis=1)!=np.sort(bb,axis=1),axis=1))))
                    changed.append(item)
            if changed:diffs.append(dict(sequence=i,kind=x['kind'],name=x['name'],changed=changed))
            else:same.append(dict(sequence=i,kind=x['kind'],name=x['name']))
        rows.append(dict(rank=rank,aligned=matched and len(ts[0]['events'])==len(ts[1]['events']),
            first_difference=diffs[0] if diffs else None,first_output_difference=next((x for x in diffs if x['kind'].endswith('_output')),None),
            differences=diffs,identical_events=same))
    return rows


def review(root):
    root=Path(root);state=load(root/'state.json')
    for n,h in load(root/'SHA256SUMS.json').items():assert sha(root/n)==h,('ORIGINAL_CHANGED',n)
    assert state['window_closed'] and state['isolation_removed']
    result=dict(state=state,manifest_sha256=sha(root/'SHA256SUMS.json'),qualification_granted=False)
    if state['status']!='COLLECTED':return result
    result['boundaries']={}
    for pair in [('layers-a','layers-b'),('operators-a','operators-b')]:
        if (root/'boundaries'/pair[0]).exists():result['boundaries']['/'.join(pair)]=boundary_pair(root,*pair)
    baselines=[]
    for rank in (0,1):
        runs=[]
        for d in sorted((root/'logits').glob('baseline-*')):
            rd=d/('rank'+str(rank));trace=load(rd/'manifest.json');assert trace['removed'] and not trace['errors'];e=trace['events'][0]
            runs.append((d.name,tensor(rd,e)))
        pairs=[dict(left=a[0],right=b[0],**logits_stats(a[1],b[1])) for a,b in itertools.combinations(runs,2)]
        baselines.append(dict(rank=rank,rounds=len(runs),pairs=pairs,scope='first prefill position, one fixed token history; pairwise samples are correlated'))
    result['baseline_noise']=baselines
    result['generated_first_tokens']={}
    for p in sorted(root.glob('*-response.json')):
        data=load(p)
        result['generated_first_tokens'][p.name]=[{k:c.get(k) for k in ('index','text','token_ids','finish_reason')} for c in data.get('choices',[])]
    result['comparisons']=[]
    result['qsa_comparisons']={}
    for prefix in ('below','above','serial'):
        for rank in (0,1):
            ds=[root/'logits'/(prefix+'-%02d'%i)/('rank'+str(rank)) for i in (0,1)]
            if not all(d.exists() for d in ds):continue
            es=[load(d/'manifest.json')['events'][0] for d in ds]
            result['comparisons'].append(dict(group=prefix,rank=rank,**logits_stats(*[tensor(d,e) for d,e in zip(ds,es)])))
        if (root/'qsa'/(prefix+'-00')).exists():
            result['qsa_comparisons'][prefix]=boundary_pair(root,prefix+'-00',prefix+'-01',folder='qsa')
    result['cross_rank_logits']=[]
    for d in sorted((root/'logits').iterdir()):
        es=[load(d/('rank'+str(rank))/'manifest.json')['events'] for rank in (0,1)]
        assert len(es[0])==len(es[1]),'RANK_LOGITS_CALL_COUNT_MISMATCH'
        result['cross_rank_logits'].append(dict(label=d.name,calls=len(es[0]),all_bitwise_equal=all(
            a['sha256']==b['sha256'] and a['shape']==b['shape'] and a['dtype']==b['dtype'] for a,b in zip(*es))))
    result['parallel_comparison']=[]
    if (root/'logits/parallel').exists():
        for rank in (0,1):
            d=root/'logits/parallel'/('rank'+str(rank));trace=load(d/'manifest.json')
            assert trace['removed'] and not trace['errors']
            sd=root/'logits/serial-00'/('rank'+str(rank));se=load(sd/'manifest.json')['events'][0];serial=tensor(sd,se)[0]
            requests=[];calls=[]
            for e in trace['events']:
                raw=tensor(d,e);rows=e['rows'];assert rows['status']=='OBSERVED'
                assert len(rows['request_to_row'])==raw.shape[0],'PARALLEL_ROW_COUNT_MISMATCH'
                calls.append(dict(frame=e['frame'],request_ids=rows['request_ids'],shape=e['shape']))
                for rid,index in rows['request_to_row'].items():requests.append((rid,raw[index]))
            assert len(requests)==2 and len({r[0] for r in requests})==2,'PARALLEL_REQUEST_IDENTITY_MISMATCH'
            result['parallel_comparison'].append(dict(rank=rank,calls=calls,same_model_call=any(len(c['request_ids'])==2 for c in calls),
                between_parallel_requests=logits_stats(requests[0][1],requests[1][1]),
                against_serial=[dict(request_id=rid,**logits_stats(serial,value)) for rid,value in requests]))
    return result


if __name__=='__main__':
    result=review(sys.argv[1]);Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
