"""Review final r3 originals against r2, without rerunning any operation."""
import argparse,hashlib,json
from pathlib import Path
from tools.b1_r2.review_window import review,sha,load

def review_one(root,baseline):
    root,baseline=Path(root),Path(baseline)
    result=review(root)
    assert {r['row'] for r in result['rows']} <= {7,14,18,40}
    listed=(root/'duplicate-cfe-list.stdout').read_text(encoding='utf8').splitlines()
    assert 'profile=text_1024_tokens4' in listed[0],listed[0]
    from dcatpfi_effect.comparison import exact_validation
    for item in result['rows']:
        new=next(root.glob('row-'+str(item['row'])+'-*'))
        old=next((baseline/'evidence/text3').glob('row-'+str(item['row'])+'-*'))
        current=load(new/'measurement-report.json')['result']['record']
        prior=load(old/'measurement-report.json')['result']['record']
        comparison=exact_validation(current,prior)
        assert comparison['status']=='EXACT_MATCH',comparison
        def hidden(record):
            return {w['rank']:{p['phase']:p['hidden'] for p in w['phases']} for w in record['workers']}
        assert hidden(current)==hidden(prior),'R2_HIDDEN_MISMATCH'
        for phase in ('baseline','fault','health'):
            assert (new/(phase+'.txt')).read_bytes()==(old/(phase+'.txt')).read_bytes(),('R2_ANSWER_MISMATCH',item['row'],phase)
        clean=load(new/'clean.json');audit=clean['audit'];ref=audit['original']
        raw=root/'service'/Path(ref['path']).name
        assert sha(raw)==ref['sha256'] and raw.stat().st_size==ref['bytes']
        original=load(raw)
        assert audit['ranks']==[{k:r.get(k) for k in ('rank','leases','owners','bindings','wrappers')} for r in original['ranks']]
        assert len(json.dumps(audit).encode())<2048
        assert '可以继续服务' in (new/'clean.stdout').read_text(encoding='utf8')
        query=load(new/'query.json');counts=query['presentation']['request_counts']
        assert counts['business']>=1 and counts['measurement']>=4 and counts['canary']>=1
        aggregate=load(new/'query-all.json')
        active=[s for s in aggregate['sessions'] if s['state']=='ACTIVE']
        assert len(active)==1 and active[0]['mechanism']==item['mechanism'] and active[0]['owner']
        for verb in ('show','inject','query','clean'):
            lines=(new/(verb+'.stdout')).read_text(encoding='utf8').splitlines()
            assert 3<=len(lines)<=8 and lines[-1].startswith('JSON_FILE=/'),(verb,lines)
        item.update(r2_comparison=comparison,r2_hidden_exact=True,r2_answers_exact=True,
                    request_counts=counts,clean_audit_sha256=ref['sha256'],aggregate_active=active)
    assert (root/'service/vllm-host.log').stat().st_size>0
    result.update(scope='A2_QWEN38_TP2_R3_DISPLAY_FOUR_ROWS',baseline=str(baseline),
                  original_host_log_sha256=sha(root/'service/vllm-host.log'))
    return result

def run(root,baseline,output):
    windows=[review_one(p,baseline) for p in root]
    assert len({(w['source_commit'],w['implementation_sha256'],w['optional_wheel_sha256']) for w in windows})==1,'MIXED_FINAL_IDENTITIES'
    rows=[r for w in windows for r in w['rows']]
    assert len(rows)==4 and {r['row'] for r in rows}=={7,14,18,40}
    result={k:v for k,v in windows[0].items() if k not in ('rows','closures','summary_sha256','original_host_log_sha256')}
    result.update(rows=rows,closures=[r for w in windows for r in w['closures']],windows=[dict(root=str(p),summary_sha256=w['summary_sha256'],host_log_sha256=w['original_host_log_sha256'],rows=[r['row'] for r in w['rows']]) for p,w in zip(root,windows)])
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status=result['status'],rows=len(result['rows']),r2_exact=True)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',action='append',required=True);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True)
    run(**vars(p.parse_args()))
