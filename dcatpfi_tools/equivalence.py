"""Same-environment final-release equivalence, using unchanged behavior fingerprints."""
from .records import canonical, hexsha
from .effect_consistency import fingerprint, process_keys, comparison_keys, alias_effect_issues
from .effect_recovery import review_recovery
from .service_baseline import expand, verify_closing

ENVIRONMENT_FIELDS = ('hardware_device_name','driver','firmware','cann','torch','torch_npu',
    'vllm','vllm_ascend','model_config_sha256','quant_model_description_sha256',
    'safetensors_index_sha256','tp','eager','profile','deployment_parameters','range')


def environment_key(value):
    if not isinstance(value,dict) or any(value.get(k) is None for k in ENVIRONMENT_FIELDS):
        raise ValueError('EQUIVALENCE_COMPLETE_PROFILE_ENVIRONMENT_REQUIRED')
    if not isinstance(value['safetensors_index_sha256'],dict) or not value['safetensors_index_sha256']:
        raise ValueError('EQUIVALENCE_WEIGHT_INDEX_REQUIRED')
    for key in ('model_config_sha256','quant_model_description_sha256'):
        if not hexsha(value[key]):
            raise ValueError('EQUIVALENCE_MODEL_SHA_REQUIRED:'+key)
    if any(not isinstance(name,str) or not name or not hexsha(sha)
           for name,sha in value['safetensors_index_sha256'].items()):
        raise ValueError('EQUIVALENCE_WEIGHT_INDEX_SHA_REQUIRED')
    for key in ('hardware_device_name','driver','firmware','cann','torch','torch_npu','vllm','vllm_ascend','profile'):
        if not isinstance(value[key],str) or not value[key].strip():
            raise ValueError('EQUIVALENCE_ENVIRONMENT_VALUE_REQUIRED:'+key)
    if type(value['tp']) is not int or value['tp']!=2 or value['eager'] is not True:
        raise ValueError('EQUIVALENCE_V1_TP2_EAGER_REQUIRED')
    for key in ('deployment_parameters','range'):
        if not isinstance(value[key],dict) or not value[key]:
            raise ValueError('EQUIVALENCE_DEPLOYMENT_FACTS_REQUIRED:'+key)
    from .frozen_identity import content_identity
    packages=('torch','torch-npu','vllm','vllm-ascend')
    content=value.get('package_content',{})
    check=content_identity(content,content,required=packages)
    if check['state']!='MATCH':
        raise ValueError('EQUIVALENCE_CONTENT_PENDING:'+','.join(check['missing']))
    key={k:value[k] for k in ENVIRONMENT_FIELDS if k not in ('torch','torch_npu','vllm','vllm_ascend')}
    return canonical(dict(key,package_content=content))


def plan_final(entries, final_implementation_sha256):
    """Schedule from reviewed passes; this plan is never a qualification proof.

    A release is compared by identity, not date or lexicographic commit order.
    Every prior-release item needs its own equivalence run. RF items need only
    a class/environment representative, which may already be in that run set.
    """
    if not hexsha(final_implementation_sha256):
        raise ValueError('FINAL_RELEASE_IDENTITY_REQUIRED')
    groups={};seen=set();excluded=[]
    for entry in entries:
        if entry.get('status')!='PASSED':
            excluded.append(dict(mechanism=entry.get('mechanism'),status=entry.get('status')))
            continue
        if not hexsha(entry.get('implementation_sha256')):
            raise ValueError('PASS_RELEASE_IDENTITY_REQUIRED')
        if not isinstance(entry.get('mechanism'),str) or not entry['mechanism']:
            raise ValueError('PASS_MECHANISM_REQUIRED')
        if not isinstance(entry.get('class_id'),str) or not entry['class_id']:
            raise ValueError('PASS_CLASS_REQUIRED')
        if not isinstance(entry.get('review'),dict) or not entry['review'].get('path') or not hexsha(entry['review'].get('sha256')):
            raise ValueError('PASS_REVIEW_REFERENCE_REQUIRED')
        env=environment_key(entry.get('environment'))
        key=(entry['mechanism'],env)
        if key in seen:
            raise ValueError('DUPLICATE_PASS_FOR_DEPLOYMENT')
        seen.add(key)
        groups.setdefault((entry['class_id'],env),[]).append(entry)
    scheduled=[];group_rows=[]
    for (class_id,env),members in sorted(groups.items()):
        members=sorted(members,key=lambda e:e['mechanism'])
        prior=[e for e in members if e['implementation_sha256']!=final_implementation_sha256]
        selected=prior or members[:1]
        for entry in selected:
            scheduled.append(dict(mechanism=entry['mechanism'],class_id=class_id,
                environment=entry['environment'],acceptance_review=entry['review'],
                acceptance_implementation_sha256=entry['implementation_sha256'],
                purpose='PRIOR_RELEASE_EQUIVALENCE' if prior else 'RF_CROSS_PROCESS_REPRESENTATIVE',
                cycles=1,fresh_process=True))
        group_rows.append(dict(class_id=class_id,environment=members[0]['environment'],
            members=[e['mechanism'] for e in members],representative=selected[0]['mechanism']))
    def persistent(e):return e['class_id'].split('.')[0] in ('W','K')
    pilot=[]
    for candidates in (
        [e for e in scheduled if persistent(e) and
         e['mechanism'].startswith(('external.row2_','external.row14_'))],
        sorted([e for e in scheduled if not persistent(e) and e['class_id']!='C.comm'],
               key=lambda e:(not e['mechanism'].startswith('18.'),e['mechanism']))):
        if candidates:pilot.append(candidates[0])
    return dict(schema='dcat.final_equivalence.plan.v1',
        final_implementation_sha256=final_implementation_sha256,
        pilot=pilot,pilot_ready=len(pilot)==2,
        pilot_gate='EXACT_FINGERPRINTS_BEFORE_REMAINDER; MISMATCH_DIAGNOSE_LOG_FIX',
        runs=scheduled,groups=group_rows,excluded=excluded,qualification_granted=False)


def review_final(first, final, *, first_environment, final_environment,
                 semantic_identity, final_semantic_identity, service_closings=None, base=None):
    issues=[]
    try:
        if environment_key(first_environment)!=environment_key(final_environment):
            issues.append('EQUIVALENCE_ENVIRONMENT_CHANGED_FULL_PROFILE_REQUIRED')
    except ValueError as error:issues.append(str(error))
    if not hexsha(semantic_identity) or semantic_identity!=final_semantic_identity:
        issues.append('EQUIVALENCE_SEMANTICS_CHANGED_FULL_MECHANISM_REQUIRED')
    if first.get('mechanism')!=final.get('mechanism'):
        issues.append('EQUIVALENCE_MECHANISM_MISMATCH')
    if any(not hexsha(r.get('implementation_sha256')) for r in (first,final)):
        issues.append('EQUIVALENCE_RELEASE_IDENTITY_REQUIRED')
    if canonical(first.get('questions'))!=canonical(final.get('questions')) or canonical(first.get('sampling'))!=canonical(final.get('sampling')):
        issues.append('EQUIVALENCE_STIMULUS_MISMATCH')
    ids=[process_keys(r.get('worker_identity',[])) for r in (first,final)]
    if not all(ids) or set(ids[0])&set(ids[1]):
        issues.append('EQUIVALENCE_FRESH_PROCESS_REQUIRED')
    if 'service_baseline' in first or 'service_baseline' in final:
        try:
            if not isinstance(service_closings,list) or len(service_closings)!=2:
                raise ValueError('EQUIVALENCE_BOTH_CLOSINGS_REQUIRED')
            for r,closing in zip((first,final),service_closings):verify_closing(r,closing,base)
            first,final=expand(first,base),expand(final,base)
        except ValueError as error:
            issues.append(str(error))
            return dict(status='NOT_PASSED',issues=issues,qualification_granted=False)
    results=[fingerprint(r) for r in (first,final)]
    for r in (first,final):issues.extend(review_recovery(r)['issues'])
    for result in results:issues.extend(result['issues'])
    issues.extend(alias_effect_issues([first,final],results))
    for key in comparison_keys([first,final]):
        if results[0][key]!=results[1][key]:issues.append('EQUIVALENCE_FINGERPRINT_MISMATCH:'+key)
    return dict(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),
        first_fingerprint={k:results[0][k] for k in ('logits_sha256','hidden_sha256','hit_locations_sha256')},
        final_fingerprint={k:results[1][k] for k in ('logits_sha256','hidden_sha256','hit_locations_sha256')},
        qualification_granted=False)
