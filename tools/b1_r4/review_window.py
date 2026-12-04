"""Independent final-original review for r4's four named representatives."""
import argparse,json
from pathlib import Path
from tools.b1_r2.review_window import review,sha,load

def review_one(root,baseline):
    root,baseline=Path(root),Path(baseline);result=review(root)
    assert {r['row'] for r in result['rows']}<={7,14,30,40}
    assert '当前部署能力' in (root/'duplicate-cfe-list.stdout').read_text(encoding='utf8')
    short=load(root/'short-tokens.json');assert short['status']=='PASSED' and len(short['cases'])==3
    for r in short['cases']:assert r['max_tokens']==r['completion_tokens'] and sha(root/('short-'+str(r['max_tokens'])+'.json'))==r['sha256']
    from dcatpfi_effect.comparison import exact_validation
    for item in result['rows']:
        new=next(root.glob('row-'+str(item['row'])+'-*'));current=load(new/'measurement-report.json')['result']['record']
        matches=[p for p in (baseline/'evidence').glob('*/row-*/run.json') if load(p)['mechanism']==item['mechanism']]
        if item['row']==7:
            assert item['mechanism']=='external.mlp_output_rows' and not matches
            assert item['summary']['delta_nll_mean'] is not None and item['summary']['delta_nll_mean']!=0,'MLP_EFFECT_MISSING'
            item['previous_comparison']='NEW_MLP_DEMO_NO_INPUT_GAIN_SUBSTITUTION'
        else:
            assert len(matches)==1,(item['mechanism'],matches)
            old=matches[0].parent;prior=load(old/'measurement-report.json')['result']['record']
            comparison=exact_validation(current,prior);assert comparison['status']=='EXACT_MATCH',comparison
            def hidden(r):return {w['rank']:{p['phase']:p['hidden'] for p in w['phases']} for w in r['workers']}
            assert hidden(current)==hidden(prior),'R3_HIDDEN_MISMATCH'
            for phase in ('baseline','fault','health'):assert (new/(phase+'.txt')).read_bytes()==(old/(phase+'.txt')).read_bytes(),('R3_ANSWER_MISMATCH',item['row'],phase)
            item.update(previous_comparison=comparison,previous_hidden_exact=True,previous_answers_exact=True)
        clean=load(new/'clean.json');audit=clean['audit'];ref=audit['original'];raw=root/'service'/Path(ref['path']).name
        assert sha(raw)==ref['sha256'] and raw.stat().st_size==ref['bytes']
        assert audit['ranks']==[{k:r.get(k) for k in ('rank','leases','owners','bindings','wrappers')} for r in load(raw)['ranks']]
        query=load(new/'query.json');shown=query['presentation'];counts=shown['request_counts']
        assert counts['business']>=1 and counts['measurement']>=4 and counts['canary']>=1
        assert shown['enabled_elapsed_seconds']>0 and shown['elapsed_basis']=='SAME_ENABLE_CYCLE_MONOTONIC'
        active=[s for s in load(new/'query-all.json')['sessions'] if s['state']=='ACTIVE']
        assert len(active)==1 and active[0]['mechanism']==item['mechanism'] and active[0]['owner']
        for verb in ('show','inject','query','clean'):
            lines=(new/(verb+'.stdout')).read_text(encoding='utf8').splitlines()
            assert 2<=len(lines)<=5 and lines[-1].startswith('JSON_FILE=/'),(verb,lines)
            assert not any(w in '\n'.join(lines) for w in ('金丝雀','owner','rank 0','rank 1'))
        assert '已开启 ' in (new/'query.stdout').read_text(encoding='utf8')
        assert '算子调用' not in (new/'query.stdout').read_text(encoding='utf8')
        assert '可以继续服务' in (new/'clean.stdout').read_text(encoding='utf8')
        req=load(new/'run.json')['commands'];curl=next(c for c in req if c['label']=='baseline')['args']
        assert curl[curl.index('--unix-socket')+1]=='/run/dcatpfi/current/inference.sock'
        assert (new/'measurement-report.stdout').read_text(encoding='utf8').startswith('效果报告 '+item['mechanism'])
        item.update(request_counts=counts,enabled_elapsed_seconds=shown['enabled_elapsed_seconds'],clean_audit_sha256=ref['sha256'])
    events=[json.loads(s) for s in (root/'service/vllm-host.log').read_text(encoding='utf8').splitlines()]
    assert any(e.get('display_label')=='内部检查' for e in events) and any(e.get('display_label')=='业务请求' for e in events)
    result.update(scope='A2_QWEN38_TP2_R4_FOUR_ROWS',baseline=str(baseline),original_host_log_sha256=sha(root/'service/vllm-host.log'))
    return result

def run(root,baseline,output):
    windows=[review_one(p,baseline) for p in root]
    assert len({(w['source_commit'],w['implementation_sha256'],w['optional_wheel_sha256']) for w in windows})==1,'MIXED_FINAL_IDENTITIES'
    rows=[r for w in windows for r in w['rows']];assert len(rows)==4 and {r['row'] for r in rows}=={7,14,30,40}
    result={k:v for k,v in windows[0].items() if k not in ('rows','closures','summary_sha256','original_host_log_sha256')}
    result.update(rows=rows,closures=[r for w in windows for r in w['closures']],windows=[dict(root=str(p),summary_sha256=w['summary_sha256'],host_log_sha256=w['original_host_log_sha256'],rows=[r['row'] for r in w['rows']]) for p,w in zip(root,windows)])
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print('PASS: four r4 representatives')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',action='append',required=True);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True);run(**vars(p.parse_args()))
