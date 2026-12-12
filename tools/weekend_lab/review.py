"""Offline independent check. Never reissues a failed attempt."""
import sys,hashlib,json
from archive import BASE,ROOT,sha
import types
join_regression=__name__=='__main__' and len(sys.argv)==2 and sys.argv[1] in ('glm-qwen4-1212-join','v2lite-qwen4-1212-join')
revision,seal=(('p3-core-idle-f-20261212','868a93ddb67bcb6ee64d087642a58de7b76c97b778cf50b5790e689d2acd8ba2')
               if join_regression else ('p3-core-misdirect-effect-20261212','066ea045d627f3d537f6eddd10940bf46ce40b6455b256f1c98199abb5106a6e'))
candidate=ROOT/'.codex-tmp/contracts-candidates'/revision
source=candidate/'source'
manifest=candidate/'source-manifest.json'
assert sha(manifest.read_bytes())==seal
for f,h in json.loads(manifest.read_bytes()).items():assert sha((source/f).read_bytes())==h,f
for pkg in ('fault_injection','dcatpfi_tools'):
    assert pkg not in sys.modules
    module=types.ModuleType(pkg);module.__path__=[str(source/pkg)]
    sys.modules[pkg]=module
sys.path.insert(0,str(source))
from review_p3_live import review_cleanup,review_positions,output_effect
from p3_live_checks import audit_members
from independent_weekend_matrix import P,matrix
def load(p):return json.loads(p.read_bytes())
def automatic(root,x,n,members):
    # Exception receipts omit the request-state reset token. Recheck the
    # observable clean/output boundary without manufacturing a reset proof.
    from dcatpfi_tools.b3_window_recovery import calibrate,assess
    from dcatpfi_tools.b3_window_validation import identity
    from dcatpfi_tools.b3_validation_requests import ValidationRequests
    from p3_live_checks import physical_recovery
    v=x['verification'];c=v['cleanup']
    assert x['exit_code']==4 and x['service_healthy'] and x['recovery_proven']
    assert c['exit_code']==0 and sorted(r['rank'] for r in c['ranks'])==list(members)
    assert all(r['ok'] and r['value']['restored'] for r in c['ranks'])
    audit_members(v['audit']['ranks'],members)
    plan=ValidationRequests(root/'validation.json',sha((root/'validation.json').read_bytes()),None).plan(n)
    key=identity(plan,types.SimpleNamespace(members=members,catalogue=load(root/'bootstrap.json')['ranks']))
    envelope=v['calibration']
    assert calibrate(envelope['warmup'],envelope['baselines'],key,members)==envelope
    assert v['baseline']==envelope['baselines'][0]
    check=assess(v['restored'],envelope,key,members,phase='restored')
    assert check['passed']
    ranks=x['trial_statuses'] or [dict(rank=r['rank'],value=r['value']['final']) for r in c['ranks']]
    assert sorted(r['rank'] for r in ranks)==list(members)
    assert all(r['value']['recipe']['name']==n for r in ranks)
    physical_recovery(dict(exit_code=x['exit_code'],cleanup=c),ranks[0]['value']['recipe']['kind'],members)
    return [r['value'].get('failure') for r in ranks]

def sampling(root,n,x):
    from lab_sampler import FILES
    readers=set()
    details={}
    members=[0,1]
    ranks=x.get('inject',{}).get('ranks') or x.get('trial_statuses') or []
    for rank in members:
        f=root/('sampler-%d.jsonl'%rank)
        if not f.exists():continue
        first,*logs=map(json.loads,f.read_bytes().splitlines())
        assert first['source_ok'] and any(first['source'].endswith('/'+k) and first['sha']==v for k,v in FILES.items())
        hits=[e for e in logs if e.get('recipe')==n]
        if not hits:continue
        owner,=[r['value']['owner'] for r in ranks if r['rank']==rank]
        joined=[e for e in hits if e['joined']]
        for e in joined:
            assert e['consumer']==first['consumer'] and e['matched'] and e['input_ptr']>0
            assert len(e['sampled'])==len(e['request_ids'])==e['shape'][0]>0
            assert e['owner']==owner and e['request_ids'][0]
            if x['exit_code']==0:
                assert e['request_ids']==x['inject']['verification']['fault']['request_ids']
                assert not e['pending']
            readers.add(first['consumer'])
        details[str(rank)]=dict(sampled_tokens=[e['sampled'] for e in joined],calls=len(hits),joined=len(joined),sha256=sha(f.read_bytes()),impl=first['sha'])
    if x['exit_code']==0:
        assert len(details)==2 and details['0']['sampled_tokens']==details['1']['sampled_tokens']
    return sorted(readers),details

def review(label):
    root=BASE/('dcat-blue-'+label)
    hashes=load(root/'SHA256SUMS.json')
    assert load(root/'state.json')['closed']
    for path,h in hashes.items():assert sha((root/path).read_bytes())==h,path
    candidate=load(root/'installed-identity.json')
    assert candidate['source_manifest_sha256']==seal
    rows=[];members=(0,1)
    plan=load(root/'plan.json')
    if 'image' in plan:
        assert plan['image'] in load(root/'launch.json')
        assert plan['config_sha256']==load(root/'model-selection.json')['config_sha256']
    for item in plan['rows']:
        n=item['internal_name'];p=root/('trial-'+n+'.json')
        data=dict(internal_name=n,prediction=item.get('state','EXPECTED_OPEN'),outcome='NOT_OBSERVED')
        rows.append(data)
        if not p.exists():continue
        x=load(p)
        from role_trials import receipt_code
        data.update(receipt_sha256=hashes[p.name],code=receipt_code(x),outcome='UNRESOLVED')
        audit=root/('audit-'+n+'.json')
        if not audit.exists():
            data.update(recovery_required=x.get('recovery_required'),cleanup_error=x.get('cleanup_error'),reset=None)
            continue
        for v in load(audit).values():audit_members(v,members)
        positions=x.get('positions') or []
        data.update(changed=any(r['value_changed'] for r in positions),applied=sum(r['applied'] for r in positions),
            consumed=sum(r['consumed'] for r in positions),failed=sum(r['failed'] for r in positions),
            readers=sorted({op['operator'] for r in positions for op in r.get('operations',[]) if op['numeric_consumer']}),
            reset=False)
        assert not x.get('qualification_granted') and not x.get('cache_hit')
        if 'mode' not in plan and n.startswith('generic.logits.'):
            extra,data['sampling']=sampling(root,n,x)
            data['readers']=sorted(set(data['readers']).union(extra))
        data['per_rank']=[dict(rank=i,sites=sum(r['rank']==i for r in positions),
                    **{k:sum(r[k] for r in positions if r['rank']==i) for k in ('applied','consumed','failed')})
                    for i in members]
        if x.get('state_unchanged') is True and x['exit_code'] and not positions and not x.get('recovery_required'):
            data['outcome']='REFUSED_BEFORE_ARM';continue
        if x.get('automatic_clean'):
            causes=automatic(root,x,n,members)
            data.update(outcome='FAILED',rank_failure=causes,clean_audit_and_output=True,reset=None)
            continue
        if (x.get('cleanup') or {}).get('exit_code')!=0:continue
        ranks=x['inject']['ranks']
        assert sorted(r['rank'] for r in ranks)==[0,1]
        recipe=ranks[0]['value']['recipe'];assert recipe['name']==n
        kind=recipe['kind']
        review_cleanup(root,n,x,members,root/'bootstrap.json',kind)
        data.update(reset=True,outcome='FAILED',effect=output_effect(x)['status'])
        if x['exit_code']==0:
            review_positions(x,load(root/('binding-'+n+'.json')),kind,members)
            effect=output_effect(x)
            data.update(outcome='PASSED',changed_answers=effect.get('changed_answers'),
                        nonfinite=x['inject']['verification']['fault'].get('nonfinite'),
                        bitwise=x['cleanup']['health_check'].get('bitwise_proven'))
            if not data['readers']:
                boundary={'native_attention':'FIA → residual AddRMSNorm operator family',
                          'kv':'paged attention / KV lease ledger',
                          'weight':'lm_head local vocabulary projection' if n=='b3.row12.vocabulary_collapse' else 'parameter reader',
                          'communication':'TP2 all_reduce entry' if not n.endswith('.native') else 'HCCL all_reduce',
                          'sampling':'runner.sampler noise operand','native_kv':'FIA value cache'}
                data['reader_boundary']=boundary.get(kind,kind)
            if 'sampling' in data:
                data['sampling_boundary_proven']=all(data['sampling'].get(str(r['rank']),{}).get('joined')==r['consumed']>0 for r in data['per_rank'])
    out=dict(label=label,original_manifest=sha((root/'SHA256SUMS.json').read_bytes()),rows=rows,qualification_granted=False,
             mode=plan.get('mode','sampling'),forecast_sha=plan.get('frozen_sha256'))
    if plan.get('mode')=='--blue-holdout':
        out['first_attempt']=plan.get('is_first_attempt',True)
        if out['first_attempt']:out['score']=matrix(rows)
        else:out['previous_receipt_sha']=plan['previous_receipt_sha']
    (P/(label+'-review.json')).write_bytes((json.dumps(out,indent=2)+'\n').encode())
    from collections import Counter
    print(label,Counter(d['outcome'] for d in rows))
if __name__=='__main__':review(sys.argv[1])
