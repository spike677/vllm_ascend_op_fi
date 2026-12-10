"""Prepare a separate immutable OFF/ON/OFF controller, never patch live files."""
from pathlib import Path
import json
import hashlib
ROOT=Path(__file__).resolve().parents[1]

def build():
    source=(ROOT/'experiments/v2_readonly_20261209/run_window.py').read_text()
    def replace(old,new):
        nonlocal source
        assert source.count(old)==1,old
        source=source.replace(old,new)
    replace("BASE=Path('/home/dcat-q38-full-20261201/v2-readonly-20261209')", "BASE=Path('/home/dcat-q38-full-20261201/p3-observer-control-r2-20261210')")
    replace("name='dcat-v2-readonly-'+kind+'-'+number", "name='dcat-p3-observer-r2-'+kind+'-'+number")
    replace("        items=json.loads(subprocess.check_output(['docker','inspect',*ids]))", """        from p3_docker_inventory import inspect_listed
        items,vanished=inspect_listed(ids)
        if vanished:
            with (root/'inventory-races.jsonl').open('a') as log:
                log.write(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),vanished=vanished,action='SKIP_ALREADY_REMOVED'))+'\\n')""")
    replace("method='v2_readonly'", "method='observer_control'")
    replace("assert x['removed'] and y['removed'] and x['events'] and y['events']", "assert x['complete'] and y['complete'] and x['events'] and y['events']")
    replace("rpc('logits_start',dict(label=label))", "rpc('begin',dict(label=label))")
    replace("rpc('logits_stop')", "rpc('end')")
    replace("x['removed'] and x['events'] and not x['errors']", "x['complete'] and x['class_function_owned'] and x['events'] and not x['errors']")
    # Per-request labels identify serialized requests. The minimal recorder does
    # not add Runner/prepare/sample wrappers or pretend to have row metadata.
    replace("            assert all(e['rows'] for e in row['events']),'LOGITS_REQUEST_METADATA_MISSING'", "            assert all(e['label']==label for e in row['events']),'LOGITS_REQUEST_LABEL_MISMATCH'")
    replace("requests=json.loads((BASE/'requests16.json').read_bytes());assert len(requests['requests'])==16", "requests=json.loads((BASE/'requests16.json').read_bytes());assert len(requests['requests'])==4")
    replace("'worker_probe.V2ReadonlyExtension'", "'observer_control_probe.ObserverControlExtension'")
    replace("        outputs={}", """        fixed=[]
        for i,body in enumerate(requests['requests']):
            tokenized=http('/tokenize',dict(model='acceptance',prompt=body['prompt'],add_special_tokens=True)) if isinstance(body['prompt'],str) else dict(tokens=body['prompt'])
            assert tokenized['tokens'] and all(type(t) is int for t in tokenized['tokens']),'FIXED_TOKEN_INPUT_REQUIRED'
            write(root/('tokenized-%02d.json'%i),tokenized)
            fixed.append(dict(body,prompt=tokenized['tokens']))
        requests=dict(requests,requests=fixed)
        write(root/'fixed-token-requests.json',requests)
        write(root/'recorder-install.json',rpc('install'))
        outputs={}""")
    source=source.replace('range(16)','range(4)')
    replace("dict(max_events=100000,max_bytes=128*1024*1024)", "dict(max_events=100000,max_bytes=128*1024*1024,channels='three_channel')")
    replace("            survey_body=dict(requests['requests'][0],request_id='v2-'+kind+'-survey')\n            write(root/'survey-request.json',survey_body);write(root/'survey-response.json',http('/v1/completions',survey_body))", "            outputs['on']=[generate('on',i,body) for i,body in enumerate(requests['requests'])]")
    replace("        generate('post-survey',0,requests['requests'][0]);write(root/'post-survey-comparison.json',diff_trace(root,'pass2-00','post-survey-00'))", """        outputs['off-after']=[generate('off-after',i,body) for i,body in enumerate(requests['requests'])]
        checks=[dict(index=i,off_on=diff_trace(root,'pass2-%02d'%i,'on-%02d'%i),
                     off_after=diff_trace(root,'pass2-%02d'%i,'off-after-%02d'%i)) for i in range(4)]
        write(root/'observer-control-comparisons.json',checks)
        write(root/'recorder-remove.json',rpc('remove'))
        write(root/'observer-control-review.json',dict(status='PASSED' if all(c[k]['equal'] for c in checks for k in ('off_on','off_after')) and all(c['equal'] for c in comparisons) and all(x['complete'] for x in stopped) else 'FAILED',
            scope='four fixed token prompts, one generated token, both ranks; no claim about unexecuted model-specific APIs',comparisons=checks,qualification_granted=False))""")
    source=source.replace('requests_per_pass=16','requests_per_pass=4')
    out=ROOT/'.codex-tmp/p3-observer-control-r2';out.mkdir(exist_ok=True)
    compile(source,'run_window.py','exec');(out/'run_window.py').write_text(source,encoding='utf-8',newline='\n')
    original=json.loads((ROOT/'.codex-tmp/v2-20261209/requests16.json').read_bytes())
    selected=[]
    for body in original['requests']:
        prompt=body['prompt']
        assert isinstance(prompt,(list,str)) and prompt,'PROMPT_REQUIRED'
        if prompt not in [b['prompt'] for b in selected]:selected.append(dict(body,max_tokens=1))
        if len(selected)==4:break
    assert len(selected)==4
    (out/'requests16.json').write_text(json.dumps(dict(requests=selected,source_sha256=hashlib.sha256((ROOT/'.codex-tmp/v2-20261209/requests16.json').read_bytes()).hexdigest()),indent=2)+'\n')
    (out/'serve_v2.py').write_text("import serve\nserve.EXTENSION='observer_control_probe.ObserverControlExtension'\nif __name__=='__main__':serve.main()\n")
    return out

if __name__=='__main__':print(build())
