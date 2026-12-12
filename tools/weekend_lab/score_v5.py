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
    assert len(rows)==67 and len({x['internal_name'] for x in rows})==67
    for row in rows:
        name=row['internal_name']
        if row['outcome']=='REFUSED_BEFORE_ARM' and row['prediction']=='EXPECTED_OPEN':
            if name.startswith('generic.activation.') and 'M2_COMPONENT_CALLABLE_BINDING_CHANGED:forward' in row['code']:
                row.update(cause='adapter_defect',attribution_reason='Qwen3Attention.forward has a reviewed vendor class patch with a different function name. Original registry could not bind it; retry scored separately.')
            if name=='b3.row24.sampling_noise_bias' and 'M2_HEAD_UNTIED_HEAD_REQUIRED' in row['code']:
                row.update(cause='predictor_rule',attribution_reason='v5 checked the sampler but omitted head_protocol.check requiring tie_word_embeddings=False.')
        if name.startswith('b3.row14.') and row['outcome']=='FAILED':
            assert row['applied']==0 and row['clean_audit_and_output']
            row['diagnosis']='No proven pre-rotary writer. No injection. Do not count as agreement.'
    evidence=trace(BASE/('dcat-blue-'+prefix))
    row26,=[r for r in rows if r['internal_name']=='b3.row26.attention_destination']
    assert (row26['outcome']=='PASSED')==evidence['proven']
    if evidence['proven']:
        for rank in row26['per_rank']:
            assert rank['sites']==28 and rank['applied']==rank['consumed']==112 and rank['failed']==0
    overview=dict(forecast=sha(pred),first_attempt=True,qualification_granted=False,
        qwen2_v4=aggregate()['qwen2-026']['assessment'],qwen3_v5=matrix(rows),fia=evidence,rows=rows)
    (P/'prospective-v4-v5.json').write_bytes((json.dumps(overview,indent=2)+'\n').encode())
    print(overview['qwen3_v5'])
if __name__=='__main__':summarize()
