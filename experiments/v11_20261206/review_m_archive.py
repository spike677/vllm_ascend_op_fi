"""Review immutable M originals independently of executor completion flags."""
import argparse, datetime, hashlib, json, pathlib, re, tarfile

ZERO = ('active_hooks','kv_leases','method_pins','snapshots','native_regions',
        'hccl_state','hccl_buffer_bytes','pending')

def sha(raw): return hashlib.sha256(raw).hexdigest()

def ranks(rows):
    assert len(rows)==2 and {r['rank'] for r in rows}=={0,1}
    assert all(r.get('ok',True) is True for r in rows)
    return sorted(rows,key=lambda r:r['rank'])

def audit(value):
    for r in ranks(value['ranks']):
        v=r['value'];assert v['owner'] is None and v['recovery_required'] is False
        assert all(type(v[k]) is int and v[k]==0 for k in ZERO)

def review(archive,source_manifest):
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers();names=[m.name for m in members]
        assert len(set(names))==len(names)
        assert all(m.isfile() and '..' not in pathlib.PurePosixPath(m.name).parts for m in members)
        prefix=names[0].split('/')[0]+'/'
        raw=lambda n:tar.extractfile(prefix+n).read()
        load=lambda n:json.loads(raw(n))
        manifest=load('SHA256SUMS.json')
        assert set(names)=={prefix+n for n in set(manifest)|{'SHA256SUMS.json','controller.log'}}
        for n,h in manifest.items(): assert sha(raw(n))==h,n
        source=json.loads(source_manifest.read_bytes());source_sha=sha(source_manifest.read_bytes())
        state=load('window-state.json');plan=load('plan.json');installed=load('installed-identity.json');config=load('window-config.json')
        assert state['phase']=='WINDOW_CLOSED' and state['executor_returncode']==0
        assert state['final_cleanup_proven'] and state['isolation_removed']
        assert state['source_manifest_sha256']==plan['source_manifest_sha256']==installed['source_manifest_sha256']==config['source_manifest_sha256']==source_sha
        for module,v in installed['installed'].items():
            assert '/site-packages/' in v['path']
            key=v['path'].split('/site-packages/',1)[1]
            if key.startswith('demoncat/'):key='src/'+key
            assert source[key]==v['sha256'],module
        for n,h in plan['tool_manifest'].items():assert sha(raw('tools-r3/'+n))==h,n
        cleanup=load('controller-cleanup.json');assert cleanup['proven']
        audit(cleanup['before']);audit(cleanup['after'])
        executor=load('executor-state.json');assert executor['phase']=='COMPLETED' and executor['active'] is False
        queue=load(plan['output']+'/queue-state.json')
        assert set(queue['items'])=={r['name'] for r in plan['items']}
        for entry in queue['items'].values():
            assert entry['status']=='COMPLETE'
            for n,h in entry['files'].items():assert sha(raw(plan['output']+'/'+n))==h
        def cli(path,label,verb):
            v=load(path+'/'+label+'.json');proc=load(path+'/'+label+'-process.json')
            original=v['original'].split('/'+prefix,1)[1]
            assert sha(raw(original))==v['sha256'] and load(original)==v['response']
            assert proc['returncode']==v['returncode']==v['response']['exit_code']
            assert proc['command']==v['command'] and proc['command'][5:7]==['dcatpfi-b3-registry',verb]
            assert not raw(path+'/'+label+'.stderr').strip()
            return v['response']
        def output(path,label):
            response=load(path+'/'+label+'.json');e=load(path+'/'+label+'-evidence.json')['response']
            req=response['request'];rid='cmpl-'+req['request_id']
            pair=[];ids=[]
            for r in ranks(e['ranks']):
                requests=r['value']['requests'];assert len(requests)==1
                name,steps=next(iter(requests.items()))
                assert re.fullmatch(re.escape(rid)+r'-0-[0-9a-f]{8}',name)
                assert steps and all(s['request_row_join'] and re.fullmatch('[0-9a-f]{64}',s['logits_sha256']) for s in steps)
                pair.append(steps);ids.append(name)
            assert ids[0]==ids[1] and pair[0]==pair[1]
            body=response['response'];choices=[{k:c.get(k) for k in ('index','text','finish_reason','token_ids')} for c in body.get('choices',[])]
            return dict(choices=choices,logits=pair[0],nonfinite=any(s[k] for s in pair[0] for k in ('nan','posinf','neginf')))
        catalogue=cli(plan['output'],'list','list');public=catalogue['public_catalogue']
        assert len(public)==65
        internal={n for v in public.values() for n in v['internal_names']};assert len(internal)==67
        env_states={}
        for r in ranks(catalogue['ranks']):
            for name in internal:
                e=r['value']['recipes'][name]['environment']
                assert e['state'] in ('validated','available_unvalidated','unavailable','unknown') and re.fullmatch('[0-9a-f]{64}',e['environment_sha256'])
                env_states[e['state']]=env_states.get(e['state'],0)+1
        lines=raw(plan['output']+'/list.stdout').decode().splitlines()
        assert all(sum(line.startswith(n+'  ') for line in lines)==1 for n in public)
        summaries=[];owners=set();generations=set()
        for item in plan['items']:
            name=item['name'];path=plan['output']+'/'+name.replace('.','_')
            shown=cli(path,'show','show');assert shown['exit_code']==0
            audit(load(path+'/before-audit.json')['response'])
            warm,base,repeat,restored=[output(path,s) for s in ('warmup','baseline','baseline-repeat','restored-business')]
            assert not any(v['nonfinite'] for v in (warm,base,repeat,restored)) and base==repeat==restored
            injected=cli(path,'inject','enable');v=injected['verification']
            clean_seconds=None;counts=[]
            if item['negative']:
                assert injected['exit_code']==4 and injected['automatic_clean'] and injected['recovery_proven'] and injected['service_healthy']
                assert not injected.get('recovery_required') and injected['code'].startswith(('M2_ZERO_HIT','M2_CONSUMER_NOT_OBSERVED:'))
                assert v['baseline']['output']==v['restored']['output'] and v['baseline']['output_sha256']==v['restored']['output_sha256']
                audit(v['audit'])
            else:
                assert injected['exit_code']==0 and v['status']=='HIT_AND_CONSUMER_PROVEN' and not v['qualification_granted']
                assert v['owner'] not in owners and v['generation'] not in generations
                owners.add(v['owner']);generations.add(v['generation'])
                expected=8 if item['internal_name']=='b3.row10.batch_scale_crowding' else 1
                assert len(v['fault']['request_ids'])==expected and len(set(v['fault']['request_ids']))==expected
                assert v['validation_manifest_sha256']==sha(raw('validation.json'))
                for r in ranks(v['ranks']):
                    assert r['frames']>0 and r['requests']==sorted(v['fault']['request_ids'])
                    assert r['targets'] and len({t['name'] for t in r['targets']})==len(r['targets'])
                    assert all(t['applied']>0 and t['consumed']>0 and t['failed']==0 for t in r['targets'])
                    counts.append(dict(rank=r['rank'],targets=len(r['targets']),applied=sum(t['applied'] for t in r['targets']),consumed=sum(t['consumed'] for t in r['targets']),frames=r['frames'],requests=len(r['requests'])))
                current=cli(path,'query','status')
                for r,proof in zip(ranks(current['ranks']),ranks(v['ranks'])):
                    s=r['value'];assert (s['owner'],s['generation'],s['recipe_sha256'])==(v['owner'],v['generation'],v['recipe_sha256'])
                    assert not s['failure'] and not s['audit']['recovery_required']
                    assert [t['name'] for t in s['targets']]==[t['name'] for t in proof['targets']]
                    assert all(t['failed']==0 and t['applied']>=p['applied'] and t['consumed']>=p['consumed'] for t,p in zip(s['targets'],proof['targets']))
                cleaned=cli(path,'clean','disable');assert cleaned['exit_code']==0 and cleaned['service_healthy']
                clean_seconds=load(path+'/clean-process.json')['seconds']
            audit(load(path+'/audit.json')['response'])
            report=load(path+'/review.json');assert report['readiness']['ready'] and not report['readiness']['recovery_required']
            summaries.append(dict(name=name,status='PASSED',negative=item['negative'],inject_code=injected['exit_code'],
                inject_seconds=load(path+'/inject-process.json')['seconds'],clean_seconds=clean_seconds,
                output_changed=v.get('output_changed'),counts=counts,full_logits_and_answer_restored=True,final_audit_zero=True))
        duration=(datetime.datetime.fromisoformat(state['ended_utc'])-datetime.datetime.fromtimestamp(state['cards_taken_epoch'],datetime.timezone.utc)).total_seconds()
        return dict(status='PASSED',window=prefix.rstrip('/'),candidate=config['candidate_name'],public_names=65,internal_recipes=67,
            catalogue_rank_states=env_states,positive_passed=sum(not r['negative'] for r in summaries),negative_passed=sum(r['negative'] for r in summaries),items=summaries,
            reviewer_sha256=sha(pathlib.Path(__file__).read_bytes()),
            source_manifest_sha256=source_sha,verified_files=len(manifest),original_manifest_sha256=sha(raw('SHA256SUMS.json')),
            archive_sha256=sha(archive.read_bytes()),window_seconds=duration,final_cleanup_proven=True,isolation_removed=True,
            evidence_scope='Runtime verified current-owner frame joins; archived receipts retain per-rank targets, counts, request IDs and output hashes. Full raw internal M2 frame pages were not separately archived, so this review does not claim independent replay of those pages.',
            qualification_granted=False,elf_rules_verified=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=pathlib.Path);p.add_argument('source_manifest',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args()
    result=review(a.archive,a.source_manifest);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='items'},ensure_ascii=False,indent=2))
