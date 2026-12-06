"""Build a separate screenshot supplement; never rewrite the frozen rc1 ZIP."""
import argparse,hashlib,json,zipfile
from pathlib import Path

SOURCE='72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458'

def sha(raw):return hashlib.sha256(raw).hexdigest()
def encoded(value):return (json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode()

def answer(response):
    return [(c['index'],c.get('text',c.get('message',{}).get('content')),c.get('token_ids'),c.get('finish_reason'))
            for c in sorted(response.get('choices',[]),key=lambda c:c['index'])]

def build(base,evidence,output,allow_partial=False):
    base,evidence,output=Path(base),Path(evidence),Path(output)
    # Identity is pinned in the original release's detached SHA file as well.
    assert sha(base.read_bytes())=='a2462170b2a73f9eebb02591f51bb2739669409a7b81cb8659b31b5eb99c790a'
    if output.exists():raise FileExistsError('Use a fresh staging directory')
    files={};entries=[]
    with zipfile.ZipFile(base) as z:
        ready=json.loads(z.read('screenshot-ready.json'))
        assert len(ready['items'])==56
        for row in ready['items']:
            row=dict(row,profile='text',endpoint='/v1/completions',evidence_bundle='frozen_rc1')
            entries.append(row)
            for suffix in ('','-4','-8'):
                name='requests/'+row['name']+suffix+'.json';files[name]=z.read(name)
            for key in ('review_path','migration_path'):
                if row.get(key):files[row[key]]=z.read(row[key])
        files['base-release.json']=encoded(dict(tag='blue-b3-text-20261206-rc1',
            commit='54c8512545b602322204b4bf88ada03124653781',zip_name=base.name,zip_sha256=sha(base.read_bytes()),
            source_manifest_sha256=SOURCE,product_modified=False,latest_switch=False))
    for window in sorted(evidence.iterdir()):
        if not (window/'reviewed.json').exists():continue
        report=json.loads((window/'reviewed.json').read_bytes());assert report['source_manifest_sha256']==SOURCE
        for item in report['items']:
            if item['public_name'] not in report['screenshot_ready']:continue
            name=item['public_name'];assert name not in {r['name'] for r in entries}
            internal=item['internal_name'].replace('.','_')
            matches=list(window.glob('*-daily/'+internal+'/review.json'));assert len(matches)==1
            path=matches[0].parent
            full=list(window.glob('*-full/'+internal+'/review.json'));assert len(full)==1
            raw=matches[0].read_bytes();fullraw=full[0].read_bytes()
            assert sha(raw)==item['phases']['daily']['review_sha256']
            assert sha(fullraw)==item['phases']['full']['review_sha256']
            checks='checks/'+name
            files[checks+'-daily.json']=raw;files[checks+'-full.json']=fullraw
            full_prefix='originals/'+window.name+'/'+full[0].parent.relative_to(window).as_posix()
            for p in full[0].parent.rglob('*.json'):
                files[full_prefix+'/'+p.relative_to(full[0].parent).as_posix()]=p.read_bytes()
            record=dict(name=name,internal_name=item['internal_name'],profile=item['profile'],status='PASSED',
                qualification_granted=False,endpoint='/v1/chat/completions' if item['profile']=='vision' else '/v1/completions',
                review_path=checks+'-daily.json',review_sha256=sha(raw),full_review_path=checks+'-full.json',full_review_sha256=sha(fullraw),
                tested_source_manifest_sha256=SOURCE,source_window=window.name,
                original_folder=path.relative_to(window).as_posix(),sequence_sha256={},evidence_bundle='supplement')
            record['full_original_folder']=full[0].parent.relative_to(window).as_posix()
            observed={}
            for tokens in (4,8):
                filename=(str(tokens) if item['profile']=='b8' else '0-'+str(tokens))+'.json'
                originals={stage:json.loads((path/stage/filename).read_bytes()) for stage in ('baseline','fault','restored')}
                request=dict(originals['baseline']['request']);request.pop('request_id',None)
                for stage,original in originals.items():
                    compare=dict(original['request']);compare.pop('request_id',None);assert compare==request
                    files['originals/'+window.name+'/'+path.relative_to(window).as_posix()+'/'+stage+'/'+filename]=(path/stage/filename).read_bytes()
                assert answer(originals['baseline']['response'])==answer(originals['restored']['response'])
                request_raw=encoded(request);files['requests/'+name+'-'+str(tokens)+'.json']=request_raw
                record['sequence_sha256'][str(tokens)]=sha(request_raw)
                fault=originals['fault']['response']
                observed[tokens]=('NONFINITE_LOGITS' if fault.get('status')=='NONFINITE_RESULT' else
                                  'ANSWER_CHANGED' if answer(fault)!=answer(originals['baseline']['response']) else None)
            chosen=8 if observed[8] else 4;assert observed[chosen]
            record.update(screenshot_max_tokens=chosen,effect=observed[chosen],request_sha256=record['sequence_sha256'][str(chosen)])
            files['requests/'+name+'.json']=files['requests/'+name+'-'+str(chosen)+'.json']
            entries.append(record)
    entries.sort(key=lambda r:(r['profile'],r['name']))
    if not allow_partial:assert len(entries)==65,('INCOMPLETE',len(entries))
    files['screenshot-ready.json']=encoded(dict(status='READY' if len(entries)==65 else 'NOT_READY',items=entries,qualification_granted=False))
    source=Path(__file__).parent
    files['tools/infer_sequence.py']=(source/'screenshot_infer.py').read_bytes()
    files['tools/verify_supplement.py']=(source/'verify_supplement.py').read_bytes()
    files['SCREENSHOT-LIST.md']=('# B.3 rc1 截图清单\n\n产品为原 rc1/c22；每项依次执行基线、inject、故障推理与 query、clean、恢复推理。\n\n|公开名|组|效果|证据窗口|\n|---|---|---|---|\n'+''.join('|'+r['name']+'|'+r['profile']+'|'+('非有限值' if r['effect']=='NONFINITE_LOGITS' else '回答变化')+'|'+r['source_window']+'|\n' for r in entries)).encode()
    for name,raw in files.items():
        p=output/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    print(json.dumps(dict(status='READY' if len(entries)==65 else 'NOT_READY',count=len(entries),stage=str(output))))
    return entries

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--evidence',required=True);p.add_argument('--output',required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
    build(a.base,a.evidence,a.output,a.allow_partial)
