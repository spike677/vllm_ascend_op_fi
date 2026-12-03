"""Independent B.1 evidence check, including unchanged historical mathematics."""
import argparse,hashlib,json
from pathlib import Path

def load(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,reason):
    if not ok:raise ValueError(reason)

def checked(root,ref):
    path=Path(root)/ref['path']
    require(path.resolve().is_relative_to(Path(root).resolve()) and sha(path)==ref['sha256'],'B1_REFERENCE_SHA_OR_PATH')
    return load(path)

def check_control_calls(base):
    rows=[json.loads(line) for line in (Path(base)/'product-calls.jsonl').read_text().splitlines()]
    closed=[]
    for call in rows:
        if call['request'].get('action')!='disable':continue
        reply=call['response']
        require(reply.get('exit_code')==0,'B1_CONTROL_DISABLE_FAILED')
        status=reply['recovery']
        require(all(status.get('recovery',{}).get(k) is True for k in ('bytes_restored','resources_zero','canary_exact','restored')),'B1_THREE_PART_RECOVERY')
        if 'counts' in status:
            require(status['counts']['complete'] and sorted(r['rank'] for r in status['ranks'])==[0,1],'B1_REFERENCE_RANK_COUNTS')
            for r in status['ranks']:
                c=r['counters'];required=('observed','eligible','attempted','applied','changed','consumed','restored','failed')
                require(r['state']=='KNOWN' and all(type(c.get(k))is int and c[k]>=0 for k in required)
                    and c['observed']>=c['eligible'] and c['eligible']==c['attempted']==c['applied']==c['consumed']==c['restored']
                    and c['failed']==0 and c['changed']<=c['applied'],'B1_REFERENCE_COVERAGE')
                require(c['eligible']>0 or status.get('completed_requests')==0 or call['session']=='external.row12_lm_head_weight','B1_REFERENCE_ZERO_ELIGIBLE')
            require(reply['detach'].get('evidence_archive',{}).get('sha256'),'B1_REFERENCE_ARCHIVE_REQUIRED')
            closed.append(dict(mechanism=call['session'],ranks=status['ranks'],archive=reply['detach']['evidence_archive']));continue
        workers=status['cleanup']['disable']
        require(sorted(r['worker']['rank'] for r in workers)==[0,1],'B1_RECOVERY_RANKS')
        counts=[]
        for row in workers:
            required=('observed','eligible','attempted','applied','changed','consumed','restored','failed')
            provider=row['response']['provider_state']
            if 'coverage' in provider:coverage=provider['coverage']
            else:
                items=[r['coverage'] for q in status['requests'] for r in q['ranks'] if r['rank']==row['worker']['rank']]
                require(bool(items) and all(all(type(c.get(k)) is int and c[k]>=0 for k in required) for c in items),'B1_REQUEST_COVERAGE_FIELDS')
                coverage={k:sum(c[k] for c in items) for k in required}
            require(all(type(coverage.get(k)) is int and coverage[k]>=0 for k in required),'B1_COVERAGE_FIELDS')
            require(coverage['observed']>=coverage['eligible']>0 and coverage['failed']==0 and
                coverage['eligible']==coverage['attempted']==coverage['applied']==coverage['consumed']==coverage['restored']
                and coverage['changed']<=coverage['applied'],'B1_COVERAGE_OR_CONSUMER_RECOVERY')
            require(not row['response'].get('recovery_required'),'B1_RANK_RECOVERY_REQUIRED')
            counts.append(dict(rank=row['worker']['rank'],coverage=coverage))
        closed.append(dict(mechanism=call['session'],ranks=counts))
    require(len(closed)>=2,'B1_CONTROL_CLOSURES_MISSING')
    return closed

def check(root,registration):
    from dcat_smoke import validate_audit
    from dcatpfi_effect.comparison import exact_validation,historical_four_view
    root=Path(root);registration=Path(registration)
    summary=load(root/'summary.json')
    require(summary.get('status')=='WINDOW_COMPLETE_REQUIRES_INDEPENDENT_REVIEW' and summary.get('exit_code')==0 and summary.get('isolation_removed') is True,'B1_WINDOW_NOT_CLOSED')
    effects={r['mechanism']:r for r in load(registration/'49-effects.json')['items']}
    result=dict(status='B1_REVIEW_PENDING',scenarios=[],measurements=[],qualification_granted=False)
    expected={'normal':True,'unverified':False}
    for scenario,qualified in expected.items():
        base=root/'evidence'/scenario;report=load(base/'report.json');host=load(base/'host/result.json');ready=load(base/'ready.json')
        require(report.get('status')==host.get('status')=='PASSED','B1_REPORT_FAILED:'+scenario)
        complete=load(base/'host-complete.json');require(complete['host_result_sha256']==sha(base/'host/result.json'),'B1_HOST_RESULT_CHANGED')
        require(host['entry']=='/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat' and host['frontend_on_host'] is True,'B1_HOST_PATH_REQUIRED')
        for name,rows in ready['capabilities'].items():
            require(len(rows)==2 and all(r.get('product_qualified') is qualified and r.get('environment_status')==('VERIFIED_ENVIRONMENT' if qualified else 'UNVERIFIED_ENVIRONMENT') for r in rows),'B1_CAPABILITY_QUALIFICATION:'+name)
        require(len(host['smoke'])==2,'B1_TWO_SMOKES_REQUIRED')
        for row in host['smoke']:
            require(row['baseline']['choices']==row['off']['choices'] and row['off_choices_exact'] is True,'B1_OFF_NOT_EXACT')
            validate_audit(row['audit']['ranks']);require(all(v['permit_present'] is False for v in row['audit']['formal']),'B1_PERMIT_PRESENT')
        validate_audit(load(base/'final-audit.json'))
        for stage in ('formal_before','formal_after'):
            require(sorted(r['rank'] for r in report[stage])==[0,1] and all(r['permit_present'] is False for r in report[stage]),'B1_ALL_RANK_NO_PERMIT')
        for i,command in enumerate(host['commands']):
            allowed=command['expected'] if isinstance(command['expected'],list) else [command['expected']]
            require(command['exit_code'] in allowed and sha(base/f'host/{i}-stdout.txt')==command['stdout_sha256'] and sha(base/f'host/{i}-stderr.txt')==command['stderr_sha256'],'B1_CLI_ORIGINALS_CHANGED')
        result['scenarios'].append(dict(scenario=scenario,qualification=qualified,smokes=2,report_sha256=sha(base/'report.json'),host_sha256=sha(base/'host/result.json'),closures=check_control_calls(base)))
        if scenario!='normal':continue
        require([r['row'] for r in host['demos']]==[18,14,7] and all(r['exit_code']==0 for r in host['demos']),'B1_THREE_DEMOS_REQUIRED')
        for row in (18,14,7):
            directory=base/f'host/demo-row{row}'
            current=load(directory/'measurement-report.json')
            require(current['exit_code']==0 and current['result']['status']=='MEASURED','B1_MEASUREMENT_FAILED')
            value=current['result'];name=value['record']['mechanism']
            control=value['control_evidence']
            require(control.get('kind')=='ARCHIVED_ORIGINAL_CONTROL_TRACE','B1_MEASUREMENT_CONTROL_ARCHIVE_REQUIRED')
            trace=checked(base,control)
            require(trace['mechanism']==name and trace['owner']==value['record']['owner'] and not trace['cleanup'],'B1_MEASUREMENT_CONTROL_IDENTITY_OR_CLEANUP')
            old=checked(registration,effects[name]['historical_acceptance_scalar'])
            comparison=exact_validation(value['record'],historical_four_view(old))
            comparison['historical_original']=effects[name]['historical_acceptance_scalar']
            comparison['aggregate_scope']='P1_P4_ONLY; NOT_ORIGINAL_EIGHT_QUESTION_AGGREGATE'
            require(comparison['status']=='EXACT_MATCH','B1_HISTORICAL_MATH_DIFFERENT:'+name+':'+json.dumps(comparison))
            before=load(directory/'baseline.json');fault=load(directory/'fault.json');health=load(directory/'health.json')
            require(before['choices']==health['choices'],'B1_DEMO_HEALTH_NOT_EXACT')
            validate_audit(load(directory/'audit.json')['ranks'])
            result['measurements'].append(dict(row=row,mechanism=name,comparison=comparison,
                measurement_sha256=sha(directory/'measurement-report.json'),baseline=before['choices'][0]['text'],fault=fault['choices'][0]['text'],
                text_changed=before['choices'][0]['text']!=fault['choices'][0]['text'],summary=value['summary']))
    result['status']='B1_TECHNICAL_AND_MATH_VERIFIED_AWAIT_ANSWER_REVIEW'
    if (root/'evidence/normal/host/reference-stress.json').exists():
        from review_b1_reference import review
        result['reference_host']=review(root)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--registration',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result=check(a.root,a.registration);Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
