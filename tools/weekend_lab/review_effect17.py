"""Pair real Qwen4 outcomes with controls in the same server lifetime."""
import json,math
from v4_1214 import BASE,OUT,pack,sha

def review():
    folder='dcat-blue-1214-q4-qproduct-r4'
    p=BASE/folder
    sums=json.loads((p/'SHA256SUMS.json').read_bytes())
    def read(name):
        f=name+'.json'
        b=(p/f).read_bytes()
        assert sha(b)==sums[f]
        return json.loads(b)
    def response(name):
        choice,=read(name)['choices']
        scores=choice['logprobs']['token_logprobs']
        toks=choice['logprobs']['tokens']
        assert len(scores)==len(toks)==4 and all(math.isfinite(x) for x in scores)
        return dict(text=choice['text'],tokens=toks,logprobs=scores)
    plain=[response('plain'+str(i)) for i in range(3)]
    assert all(t['tokens']==plain[0]['tokens'] and t['text']==plain[0]['text'] for t in plain)
    data=json.loads((OUT/(folder+'-review.json')).read_bytes())
    assert data['complete'] and read('state')['closed']
    out=dict(window=folder,manifest=sha((p/'SHA256SUMS.json').read_bytes()),baseline=plain,
             baseline_ranges=[[min(x),max(x)] for x in zip(*(t['logprobs'] for t in plain))],
             qualification_granted=False,rows={})
    for i,name in [(7,'b3.row7.mlp_contribution_loss'),(13,'q4.row13.router_quant_noise'),(38,'b3.row38.communication_quant.entry')]:
        test=data['passed'][name]
        assert test['audit']=='idle' and all(t[0] and t[1] and not t[2] for t in test['counts'].values())
        a=read(name+'-audit')
        assert sorted(x['rank'] for x in a)==[0,1]
        for x in a:
            v=x['value']
            assert x['ok'] and v['owner'] is None and not v['recovery_required']
            assert all(v[k]==0 for k in ('active_hooks','method_pins','kv_leases','snapshots','native_regions','hccl_state','hccl_buffer_bytes','pending'))
        fault=response(name+'-fault')
        health=response(name+'-health')
        result=dict(mechanism=name,counts=test['counts'],fault=fault,health=health,
                     text_changed=fault['text']!=plain[0]['text'],
                     tokens_restored=health['tokens']==plain[0]['tokens'] and health['text']==plain[0]['text'],
                     exact=health==plain[0],audit='idle')
        if i==13:
            layers={}
            for w in read(name+'-query')['ranks']:
                assert w['ok'] and w['rank'] not in layers
                records=w['value']['state_events']
                assert records
                for e in records:
                    assert e['before']['sha']!=e['written']['sha'] and e['reader_frame']==e['frame']
                    assert e['reader']=='AscendFusedMoEMethod.apply' and e['ids']['shape']==[e['rows'],8]
                layers[w['rank']]=[{k:e[k]['sha'] for k in ('before','written','ids','weights','output')} for e in records]
            assert sorted(layers)==[0,1]
            result['router']=layers
        out['rows'][i]=result
    (OUT/'q4-product-effects17.json').write_bytes(pack(out))
    print([(i,v['text_changed'],v['tokens_restored'],v['exact']) for i,v in out['rows'].items()])
if __name__=='__main__':review()
