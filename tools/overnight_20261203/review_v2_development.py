"""Replay private V2 single-cycle evidence; never creates qualification."""
import argparse,hashlib,json,os,tarfile
from pathlib import Path
from review_range import archived_snapshots,norm


def native_path(path):
    return Path(chr(92)*2+'?'+chr(92)+str(path.resolve())) if os.name=='nt' else path


def digest(path):return hashlib.sha256(native_path(path).read_bytes()).hexdigest()


def review(root):
    service=root/'service';document=json.loads((service/'service.json').read_bytes())
    window=json.loads((root/'window.json').read_bytes())
    assert window.get('ended_at') and window['isolation_removed'] is True
    assert document['status']=='DEVELOPMENT_COMPLETE_PENDING_REVIEW'
    assert document['qualification_granted'] is False and document['registration_created'] is False
    assert sorted(r['rank'] for r in document['installed_workers'])==[0,1]
    for row in document['installed_workers']:
        assert row['status']=='INSTALLED_WHEEL_IMPORTS_PROVEN' and row['site']=='/opt/dcat-kit-site'
        assert row['origins'] and all(x['path'].startswith('/opt/dcat-kit-site/') for x in row['origins'].values())
    assert sorted(r['rank'] for r in document['configuration'])==[0,1]
    assert all(r['ep'] is False and r['status']=='V2_DEVELOPMENT_CONFIGURED' for r in document['configuration'])
    result=[]
    for case in document['cases']:
        name=case['mechanism'];assert case['status']=='DEVELOPMENT_COLLECTED'
        assert case['enable']['exit_code']==case['clean']['exit_code']==case['query']['exit_code']==0
        assert norm(case['off'])==norm(case['baseline']) and norm(case['health'])==norm(case['baseline_health'])
        changed=norm(case['fault'])!=norm(case['baseline'])
        assert changed==case['interface_changed']
        effect_fields={k:case['fault']['choices'][0].get(k)!=case['baseline']['choices'][0].get(k)
                       for k in ('text','token_ids','logprobs','finish_reason')}
        query=case['query']['result'];owner=query['owner']
        assert query['counts']['complete'] is True and query['completed_requests']==1
        assert query['product_qualified'] is False and query['mode']=='PRODUCT_ACCEPTANCE_ONLY'
        assert query['recovery_required'] is False and query['first_failure'] is None
        assert sorted(r['rank'] for r in query['ranks'])==[0,1]
        assert sorted(r['rank'] for r in case['audit'])==[0,1]
        assert all(all(r[k]==0 for k in ('leases','owners','bindings','wrappers')) for r in case['audit'])
        assert len(case['permit_removed'])==2 and all(r['status']=='PERMIT_REMOVED' and r['leases']==r['owners']==0 for r in case['permit_removed'])
        recovery=case['clean']['detach']['recovery']
        assert all(recovery[k] is True for k in ('bytes_restored','resources_zero','canary_exact','restored'))
        assert case['readiness']['ready'] is True and not case['readiness'].get('recovery_required')
        ref=case['clean']['detach']['evidence_archive']
        archive=service/Path(ref['path']).relative_to('/evidence')
        assert digest(archive)==ref['sha256'] and native_path(archive).stat().st_size==ref['bytes']
        with tarfile.open(native_path(archive)) as t:
            session=json.loads(t.extractfile('session.json').read())
            assert session['owner']==owner and session['mechanism']==name and session['active'] is False
            assert session['rank_count']==2 and session['records']==ref['records']==18
        snapshots=archived_snapshots(native_path(archive));ranks=[]
        for rank,records in snapshots.items():
            assert len(records)==1 and '_request_evidence' in records[0]
            e=records[0]['_request_evidence'];counts=e['coverage']
            reported=next(r['counters'] for r in query['ranks'] if r['rank']==rank)
            assert counts==reported and e['rank']==rank and e['observed_model_steps']==4
            assert e['completed'] is True and e['bytes_restored'] is True and not e['reasons']
            assert all(v==0 for v in e['resources'].values())
            assert e['request_id']==query['recent_requests'][0]['request_id']
            assert e['request_id'].startswith(case['fault']['id']+'-')
            assert e['range_facts']['max_tokens']==4 and e['range_facts']['request_count']==1
            sites=e['sites'];eligible=[s for s in sites if s['eligible']]
            assert len(sites)==counts['observed'] and len(eligible)==counts['eligible']
            assert 0<counts['applied']==counts['consumed']==counts['restored']==len(eligible)
            assert counts['failed']==0 and 0<=counts['changed']<=counts['applied']
            assert counts['changed']==sum(bool(s['changed']) for s in eligible)
            for s in eligible:
                assert s['consumed'] is True and s['restored'] is True
                assert s['before_sha256'] and s['before_sha256']==s['restored_sha256']
                region=s.get('rewritten_region')
                if region:assert region['owner']==owner and region['device']=='npu:'+str(rank)
            operators=sorted({s['consumer_operator'] for s in eligible if s.get('consumer_operator')})
            if name!='22.wrong_row':assert all(s.get('consumer_operator') for s in eligible)
            ranks.append(dict(rank=rank,counters=counts,changed_elements=e['changed_elements'],
                request_id=e['request_id'],steps=e['observed_model_steps'],consumer_operators=operators,
                eligible_site_count=len({s['site'] for s in eligible}),
                consumer_detail_note=('Serialized sites omit consumer_calls/operator; consumed=true is emitted only after the frozen MLA site verifies Q then KV real calls. This is a serialized-detail limitation, not raw named-call evidence.'
                                      if name=='22.wrong_row' else 'Named real consumer and restored region SHA present.')))
        result.append(dict(mechanism=name,status='DEVELOPMENT_SINGLE_CYCLE_REVIEWED',owner=owner,ranks=ranks,
            interface_changed=changed,interface_changed_fields=effect_fields,
            off_exact=True,health_exact=True,resources_zero=True,bytes_restored=True,
            archive_sha256=ref['sha256'],baseline_text=case['baseline']['choices'][0]['text'],
            fault_text=case['fault']['choices'][0]['text'],qualification_granted=False))
    assert [r['mechanism'] for r in result]==document['approval']['approved_development_mechanisms']
    return dict(status='DEVELOPMENT_SINGLE_CYCLES_REVIEWED',items=result,
                service_sha256=digest(service/'service.json'),window_sha256=digest(root/'window.json'),
                qualification_granted=False,registration_created=False,source_manifest_sha256=document['source_manifest_sha256'],
                limits='One owner and one cycle per mechanism, four generated tokens, TP2 EP off. No formal registration, TP4/V4/MC2 coverage, or full-logit baseline claim.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=review(a.root);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status=result['status'],cases=len(result['items']),qualification_granted=False)))
