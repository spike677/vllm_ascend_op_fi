"""Assemble rc1 only from reviewed candidate archives and closed-window originals."""
import argparse,hashlib,json,shutil,sys,tarfile,zipfile
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def sha(raw):return hashlib.sha256(raw).hexdigest()


def build(candidate,stage,release_dir):
    root=Path.cwd();stage=Path(stage);release_dir=Path(release_dir)
    docs=root/'docs/b3-design-20261205';prepared=root/'.codex-tmp'/('b3-full-'+candidate)
    meta=json.loads((prepared/'prepare.json').read_bytes());source=meta['source_manifest_sha256']
    expected={'c21':'8b882ba367a91289a86c49796944ca345b467136','c22':'cf6dc0ace9641661fad41982645acf390dadb2ca'}
    assert candidate in expected
    stage.mkdir(parents=True,exist_ok=True)
    for n in ('candidate','checks','docs','requests','tools','originals'):(stage/n).mkdir(exist_ok=True)
    for p in prepared.iterdir():
        if p.is_file():shutil.copyfile(p,stage/'candidate'/p.name)
    ready=json.loads((docs/(candidate+'-linux-preflight.json')).read_bytes())
    for n in ('cpu-container.json','no-device.json'):
        receipt=ready[n]['receipt'];assert receipt['status']=='PASSED' and receipt['source_manifest_sha256']==source
        (stage/'checks'/('final-'+n)).write_text(json.dumps(receipt,indent=2)+'\n')
    # Closed archives are copied in beforehand; validate them independently.
    archives={}
    for window,c in (('w19','c20'),('w20','c21'))+((('w21','c22'),) if candidate=='c22' else ()):
        record=json.loads((docs/(window+'-closed-archive.json')).read_bytes())
        assert record['closed']['phase']=='WINDOW_CLOSED' and record['closed']['isolation_removed']
        file=stage/'originals'/Path(record['path']).name
        assert sha(file.read_bytes())==record['sha256']
        recheck=json.loads((docs/(c+'-originals-recheck.json')).read_bytes())
        assert recheck['status']=='PASSED' and recheck['archive_sha256']==record['sha256'] and recheck['checkpoint_file_hashes_verified']>0
        shutil.copyfile(docs/(c+'-originals-recheck.json'),stage/'checks'/(c+'-originals-recheck.json'))
        archives[window]=tarfile.open(file)
    def raw(window,path):return archives[window].extractfile(window+'/'+path).read()
    def doc(window,path):return json.loads(raw(window,path))
    for window,number in (('w19',8),('w20',5)):
        plan=doc(window,'executor-plan-r1.json')
        assert len(plan['items'])==number
        for item in plan['items']:
            review=doc(window,plan['output']+'/'+item['name'].replace('.','_')+'/review.json')
            assert review['status']=='PASSED' and review['source_manifest_sha256']==plan['source_manifest_sha256']
    daily=doc('w20','daily-selected-plan.json');assert len(daily['items'])==55
    c21source=daily['source_manifest_sha256'];entries={i['name']:(i,'w20',daily) for i in daily['items']}
    if candidate=='c22':
        strict=json.loads((docs/'c22-row26-release-review.json').read_bytes())
        assert strict['status']=='PASSED' and strict['source_manifest_sha256']==source and all(strict['checks'].values())
        shutil.copyfile(docs/'c22-row26-release-review.json',stage/'checks/row26-release-review.json')
        shutil.copyfile(docs/'c22-results.md',stage/'docs/c22-results.md')
        extra=doc('w21','daily-selected-plan.json');assert len(extra['items'])==3
        assert {i['internal_name'] for i in extra['items']}=={'b3.row26.attention_destination','b3.row20.input_buffer_swap','b3.row41.kv_tail_corruption'}
        entries.update({i['name']:(i,'w21',extra) for i in extra['items']})
    assert len(entries)==(56 if candidate=='c22' else 55)
    rows=[]
    for name,(item,window,plan) in sorted(entries.items()):
        folder=plan['output']+'/'+name.replace('.','_');reviewraw=raw(window,folder+'/review.json');review=json.loads(reviewraw)
        assert review['status']=='PASSED' and review['measurement_enabled'] is False and review['source_manifest_sha256']==plan['source_manifest_sha256']
        path='checks/daily-'+name+'.json';(stage/path).write_bytes(reviewraw)
        # Publish the exact request length that demonstrated an effect in this run.
        selected=None
        sequence_sha={}
        for count in (4,8):
            request=dict(doc(window,folder+'/baseline/0-'+str(count)+'.json')['request']);request.pop('request_id',None)
            seq=stage/'requests'/(name+'-'+str(count)+'.json')
            seq.write_text(json.dumps(request,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
            sequence_sha[str(count)]=sha(seq.read_bytes())
        for tokens in (8,4):
            base=doc(window,folder+'/baseline/0-'+str(tokens)+'.json')
            fault=doc(window,folder+'/fault/0-'+str(tokens)+'.json')
            b,f=base['response'],fault['response']
            if f.get('status')=='NONFINITE_RESULT' or b.get('choices')!=f.get('choices'):
                selected=(tokens,base);break
        assert selected is not None,name
        tokens,base=selected;body=dict(base['request']);body.pop('request_id',None)
        assert body['max_tokens']==tokens and body['seed']==42
        (stage/'requests'/(name+'.json')).write_text(json.dumps(body,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        rows.append(dict(name=name,internal_name=item['internal_name'],status='PASSED',qualification_granted=False,
            effect='NONFINITE_LOGITS' if review['nonfinite_fault_requests'] else 'ANSWER_CHANGED',
            review_path=path,review_sha256=sha(reviewraw),tested_source_manifest_sha256=review['source_manifest_sha256'],
            migration_path='checks/c21-to-c22-daily-migration.json' if window=='w20' and candidate=='c22' else None,
            request_sha256=sha((stage/'requests'/(name+'.json')).read_bytes()),source_window=window,
            screenshot_max_tokens=tokens,original_folder=folder,sequence_sha256=sequence_sha))
    if candidate=='c22':
        comparison=json.loads((docs/'c22-byte-comparison.json').read_bytes())
        assert comparison['row20_row41_paths_unchanged'] and comparison['native_binary_unchanged']
        migration=dict(from_source=c21source,to_source=source,unchanged_daily_items=[r['name'] for r in rows if r['source_window']=='w20'],
            reason='c22 changes row26-specific mapping and its limit display only; shared helpers byte-identical;20/41 retested on c22',
            comparison_sha256=sha((docs/'c22-byte-comparison.json').read_bytes()),qualification_granted=False)
        (stage/'checks/c21-to-c22-daily-migration.json').write_text(json.dumps(migration,indent=2)+'\n')
    (stage/'screenshot-ready.json').write_text(json.dumps(dict(items=rows,qualification_granted=False),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    from dcatpfi_tools.b3_registry import cfe_text
    (stage/'b3.cfe').write_text(cfe_text(),encoding='utf8',newline='\n')
    assert (stage/'b3.cfe').read_bytes()==raw('w20','b3.cfe')
    for n in ('rc1-screenshot-manual.md','public-name-proposal-67.md','public-name-proposal-67.json','decisions-20261206-rc1.md','candidate-git-byte-proof.json','c19-shared-byte-comparison.json','c20-byte-comparison.json','c21-byte-comparison.json','c22-byte-comparison.json','c20-eight-results.md','c21-daily-results.md','c22-producer-source-review.json','rc2-generic-parameters-design.md'):
        shutil.copyfile(docs/n,stage/'docs'/n)
    for n in ('review_row26.py','verify_bundle.py','daily_selected_executor.py','infer_sequence.py'):shutil.copyfile(root/'experiments/b3_release_20261206'/n,stage/'tools'/n)
    # The original launch commands are retained for reproducibility, not executed.
    final_window='w21' if candidate=='c22' else 'w20'
    for n in ('launch.sh','launch.json','window-state.json','pre-close-audit.json'):(stage/'checks'/('final-'+n)).write_bytes(raw(final_window,n))
    release=dict(version='B.3-text-rc1',candidate=candidate,source_commit=expected[candidate],source_manifest_sha256=source,
        ready_count=len(rows),public_names=65,qualification_granted=False,latest_switched=False,
        scope='TEXT_DAILY_SCREENSHOTS',deferred=['B8','8K','communication','vision','acceptance registration','rc2 parameters'],
        closed_windows=list(archives),native_sha256='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274')
    (stage/'release.json').write_text(json.dumps(release,indent=2)+'\n')
    preparation=stage/'PREPARATION.json'
    if preparation.exists():preparation.unlink()
    for a in archives.values():a.close()
    for n in ('manifest.json','SHA256SUMS'):
        p=stage/n
        if p.exists():p.unlink()
    manifest={p.relative_to(stage).as_posix():sha(p.read_bytes()) for p in sorted(stage.rglob('*')) if p.is_file()}
    (stage/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    sums=dict(manifest,**{'manifest.json':sha((stage/'manifest.json').read_bytes())})
    (stage/'SHA256SUMS').write_text(''.join(h+'  '+n+'\n' for n,h in sorted(sums.items())),newline='\n')
    release_dir.mkdir(parents=True,exist_ok=False);dest=release_dir/'blue-b3-text-rc1.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(stage.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    for n in ('release.json','manifest.json','SHA256SUMS','screenshot-ready.json'):shutil.copyfile(stage/n,release_dir/n)
    return dict(zip=str(dest),zip_sha256=sha(dest.read_bytes()),bytes=dest.stat().st_size,**release)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('candidate',choices=('c21','c22'));p.add_argument('stage');p.add_argument('release_dir');a=p.parse_args()
    print(json.dumps(build(a.candidate,a.stage,a.release_dir)))
