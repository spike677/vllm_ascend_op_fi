"""Score only first observations. A shared pre-arm rejection is not correctness."""
from score_extension import joined,aggregate
from independent_weekend_matrix import P,sha,matrix,json,Counter
from archive import BASE


def trace(root):
    name='b3.row26.attention_destination'
    receipt=json.loads((root/('trial-'+name+'.json')).read_bytes())
    if receipt['exit_code']!=0:return dict(proven=False,reason=receipt.get('code'))
    requests=receipt['inject']['verification']['fault']['request_ids']
    assert len(requests)==1
    rows=[]
    for rank in range(2):
        path=root/('fia-reader-%d.jsonl'%rank)
        events=list(map(json.loads,path.read_bytes().splitlines()))
        assert len(events)==112
        frames=sorted({v['frame'] for v in events})
        assert len(frames)==4
        expected={('model.layers.%d.self_attn.attn'%layer,step) for layer in range(28) for step in frames}
        assert {(e['site'],e['frame']) for e in events}==expected
        for e in events:
            assert e['rank']==rank and e['recipe']==name and e['request']==e['source_request']==requests
            assert e['source_frame']==e['frame'] and e['source_site']==e['site']
            assert e['source_shape']==e['residual_shape']==[e['actual_rows'],1024]
            assert e['dtype']=='torch.bfloat16' and e['leases']==0
            assert '::npu_fused_infer_attention_score' in e['writer'] and '::npu_add_rms_norm' in e['reader']
        rows.append(dict(rank=rank,count=len(events),trace_sha256=sha(path),width=1024,
                         writer=Counter(e['writer'].split('(')[0] for e in events),
                         reader=Counter(e['reader'].split('(')[0] for e in events)))
    return dict(proven=True,ranks=rows)


def summarize():
    pred=P/'holdout-qwen3-026-v5.json'
    prefix='qwen3-026-1212-v5'
    reports=[json.loads((P/(prefix+s+'-review.json')).read_bytes()) for s in ('','-native')]
    assert all(v['first_attempt'] and v['forecast_sha']==sha(pred) for v in reports)
    rows=joined(json.loads(pred.read_bytes())['rows'],reports)
    assert len(rows)==67
    evidence=trace(BASE/('dcat-blue-'+prefix))
    overview=dict(forecast=sha(pred),first_attempt=True,qualification_granted=False,
        qwen2_v4=aggregate()['qwen2-026']['assessment'],qwen3_v5=matrix(rows),fia=evidence,rows=rows)
    (P/'prospective-v4-v5.json').write_bytes((json.dumps(overview,indent=2)+'\n').encode())
    print(overview['qwen3_v5'])
if __name__=='__main__':summarize()
