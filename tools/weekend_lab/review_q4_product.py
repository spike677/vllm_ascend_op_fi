"""Recheck unedited installed-provider evidence, including both active calls."""
import sys,json,math
from archive import BASE,sha
from independent_weekend_matrix import P
from p3_live_checks import audit_members
import q4_product as gdn
import q4_qsa_trial as qsa


def by_rank(rows):
    assert sorted(r['rank'] for r in rows)==[0,1] and all(r['ok'] for r in rows)
    assert all(r['rank']==r['value']['rank'] for r in rows)
    return {r['rank']:r['value'] for r in rows}


def review(label):
    root=BASE/('dcat-blue-'+label)
    def read(key):return json.loads((root/(key+'.json')).read_bytes())
    sums=read('SHA256SUMS')
    for file,h in sums.items():assert sha((root/file).read_bytes())==h,file
    assert read('state')['closed'] is True
    manifest=(root/'candidate.sha256').read_text()
    assert read('installed-identity')['source_manifest_sha256']==manifest
    script=(root/'launch.sh').read_text()
    assert 'dcatpfi_tools.b3_serve' in script and 'blue_server' not in script and 'PYTHONPATH=/evidence' not in script
    names=read('validation')['recipes']
    identities=by_rank(read('identity')['results'])
    audit_members(read('before-audit'),(0,1))
    result={}
    for trial in (gdn,qsa):
        for component,name in trial.NAMES.items():
            if name not in names:continue
            outcome=result[name]=dict(status='NOT_RUN')
            missing=[r['recipes'][name].get('reason') for r in identities.values() if not r['recipes'][name]['supported']]
            if missing:
                outcome.update(status='REFUSED_BEFORE_ARM',reasons=missing)
                continue
            def get(action):return read(component+'-'+action)
            if component+'-enable.json' not in sums:continue
            enabled=get('enable')
            if enabled['exit_code']!=0:
                outcome.update(status='FAILED',reason=enabled.get('code'),auto_clean=enabled.get('automatic_clean'),
                    recovery_proven=enabled.get('recovery_proven'),failures=[r['value'].get('failure')
                        for r in enabled.get('trial_statuses') or [] if r['ok']])
                continue
            status=get('status')
            clean=get('clean')
            assert clean['exit_code']==status['exit_code']==0 and clean['recovery_proven']
            assert clean['health_check']['passed'] and clean['recovery_mode']=='STATE_RESET'
            reset=clean['state_recovery']
            assert reset['prefix_cache_reset'] and reset['mode']=='STATE_RESET'
            audit_members(get('audit'),(0,1))
            trial.verify(status,component)
            trial.verify(dict(ranks=[dict(row,value=row['value']['final']) for row in clean['ranks']]),component)
            on,active,off,workers=map(by_rank,(enabled['ranks'],status['ranks'],clean['ranks'],reset['workers']))
            ranks=[]
            for rank,r in sorted(active.items()):
                a=on[rank]
                assert a['recipe_sha256']==r['recipe_sha256']==identities[rank]['recipes'][name]['recipe_sha256']
                assert a['owner']==r['owner'] and a['generation']==r['generation']
                assert set(a['requests'])==set(enabled['verification']['fault']['request_ids'])
                assert r['requests'][:1]==a['requests'] and len(a['requests'])==1
                assert a['frame_count']==4 and r['targets']==off[rank]['final']['targets']
                assert off[rank]['restored'] and off[rank]['final']['state_events']==r['state_events']
                worker=workers[rank]
                assert worker['boot_id']==identities[rank]['boot_id'] and worker['request_state_resolved']
                ev=worker['evidence']
                assert ev['all_views_zero_verified'] and ev['mode']=='STATE_RESET'
                target,=r['targets']
                ranks.append(dict(rank=rank,applied=target['applied'],consumed=target['consumed'],
                    changed=sum(e['changed_elements'] for e in target['effect']),failed=target['failed'],
                    same_worker=True,all_views_zero=True,events=r['state_events']))
            def choice(k):
                c,=read(k)['choices']
                scores=c['logprobs']['token_logprobs']
                assert len(scores)==4 and all(math.isfinite(x) for x in scores)
                return c
            plain=[choice('plain'+str(i)) for i in range(3)]
            stable=plain[0]==plain[1]==plain[2]
            active_choice=choice(component+'-fault')
            health=choice(component+'-health')
            assert not stable or health==plain[0]
            outcome.update(status='PASSED_ROLE_TRIAL',ranks=ranks,stable=stable,restored_choices_exact=health==plain[0],
                text_changed=active_choice['text']!=plain[0]['text'],baseline=plain[0]['text'],
                fault=active_choice['text'],health=health['text'],choices_changed=active_choice!=plain[0],
                recovery_method='STATE_RESET',audit='CLEAN',bitwise_proven=clean['health_check'].get('bitwise_proven'))
    assert set(result)==set(names)
    out=dict(label=label,controller_phase=read("state")["phase"],manifest=manifest,sha256=sha((root/'SHA256SUMS.json').read_bytes()),files=sums,
             rows=result,qualification_granted=False)
    (P/(label+'-review.json')).write_bytes((json.dumps(out,indent=2)+'\n').encode())
    print({k:v['status'] for k,v in result.items()})
if __name__=='__main__':review(sys.argv[1])
