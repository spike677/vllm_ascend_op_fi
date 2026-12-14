"""Join every structural predicate with an actual observation source before starting a service."""
import re
from v4_1214 import OUT,ROOT,pack,json,sha
from position_facts14 import required

def main():
    def load(f):return json.loads((OUT/f).read_bytes())
    survey=load('q38-survey-r1-bindings-v2.json')['regression']
    q4=load('adapters-q4.json')
    extra=load('development-rules.json')
    contract=json.loads((OUT.parent/'fault-contracts-41.json').read_bytes())
    contracts={v['internal_name']:v['contract_axes'] for r in contract['contracts'] for v in r['variants']}
    assert len(survey)==67 and len(q4)==7 and not set(survey)&set(q4) and set(extra)<=set(survey)
    old=ROOT/'.codex-tmp/weekend-1212/dcat-blue-q4-1212-product-qsa-r1'
    ident=(old/'identity.json').read_bytes()
    assert sha(ident)==json.loads((old/'SHA256SUMS.json').read_bytes())['identity.json']
    original=json.loads(ident)['results']
    assert sorted(x['rank'] for x in original)==[0,1] and all(x['ok'] for x in original)
    result={}
    for n in sorted(set(survey)|set(q4)):
        row=survey.get(n,{})
        profile,need,source,missing=required(n)
        terms=q4.get(n,extra.get(n,[]))
        binding=row.get('state','不在 Qwen3.8 目录')
        facts=[dict(rank=w['rank'],targets=len(w['bindings']),seen=len(w['observed']),reason=w['reason'])
               for w in row.get('workers',[])]
        assert all(k in ('calls','dtype','operator','consumer','methods','compressed','token_topk','has_expert_selection')
                   for k,op,value in terms)
        original_binding=[dict(rank=x['rank'],supported=x['value']['recipes'][n]['supported'],
                         reason=x['value']['recipes'][n].get('reason')) for x in original]
        result[n]=dict(profile=profile,required=need,collector=source,limits=missing,
              q4_original=original_binding,q4_original_sha256=sha(ident),
              axes=contracts.get(n),terms=terms,observations=facts,binding=binding,trigger='未证实',
              qualification_granted=False)
    lines=['# 采集器反查 · 67 个目录变体和 7 个专项','',
        '观测列取 Qwen3.8 旧普查的各 rank 目标数。Qwen4 专项只列采集契约。算子级增补尚未用于实机。结构条件只筛选候选位置，不自动产生写入、消费或恢复证明。','',
        '每项都要求同一部署身份、全组参与、真实所有者写入与消费、恢复、资源审计。JSON 另列契约轴及声明式谓词。','',
        '|变体|请求|必需事实|采集来源|Qwen3.8 本次观测|缺口或复核点|','|---|---|---|---|---|---|']
    for n,r in result.items():
        seen='、'.join(str(w['seen'])+'/'+str(w['targets']) for w in r['observations'])
        lines.append('|'+ '|'.join([n,r['profile'],r['required'],r['collector'],r['binding']+' '+seen,r['limits']])+'|')
    (OUT/'collector-audit.md').write_bytes(('\n'.join(lines)+'\n').encode())
    (OUT/'collector-audit.json').write_bytes(pack(result))
    print(len(result),'rules checked')

if __name__=='__main__':main()
