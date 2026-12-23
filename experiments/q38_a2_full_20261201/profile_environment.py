"""Join observed all-rank profile identity to host evidence, without defaults.

Old receipts without the capability body require an explicit, source-bound
range review. That inference remains labelled; it never becomes an observation.
"""
import argparse
import hashlib
import json
from pathlib import Path

from dcatpfi_tools.equivalence import environment_key
from dcatpfi_tools.records import canonical, load, hexsha


def facts(report, scalar, host, *, source_manifest, range_review=None):
    rows=report.get('configuration',report.get('actual_deployment_by_rank',[]))
    if sorted(r.get('rank',-1) for r in rows)!=[0,1]:
        raise ValueError('PROFILE_ALL_RANK_CONFIGURATION_REQUIRED')
    common=lambda v:{k:x for k,x in v.items() if k not in ('rank','hardware_logical_device')}
    deployments=[common(r['deployment']) for r in rows]
    if deployments[0]!=deployments[1]:raise ValueError('PROFILE_RANK_DEPLOYMENT_DRIFT')
    observed=deployments[0]
    workers=scalar.get('worker_identity',[])
    if sorted(w.get('rank',-1) for w in workers)!=[0,1]:
        raise ValueError('PROFILE_ALL_RANK_WORKER_IDENTITY_REQUIRED')
    if (report.get('profile')!=scalar.get('profile')
            or scalar.get('mechanism') not in report.get('configured_mechanisms',[])
            or report.get('implementation_sha256')!=scalar.get('implementation_sha256')):
        raise ValueError('PROFILE_RECEIPT_JOIN_MISMATCH')
    for field in ('implementation_sha256','deployment_sha256'):
        if not hexsha(scalar.get(field)):raise ValueError('PROFILE_RECEIPT_SHA_REQUIRED:'+field)
    cards=host.get('cards',{})
    if set(cards)!={'2','5'} or cards['2']!=cards['5']:
        raise ValueError('PROFILE_HOST_CARDS_CHANGED')
    versions=host['software']['versions']
    for field,pkg in (('torch','torch'),('torch_npu','torch-npu')):
        if observed[field]!=versions[pkg]:raise ValueError('PROFILE_SOFTWARE_DRIFT:'+field)
    for field,pkg in (('vllm_version','vllm'),('vllm_ascend_version','vllm-ascend')):
        if any(w.get(field)!=versions[pkg] for w in workers):
            raise ValueError('PROFILE_WORKER_SOFTWARE_DRIFT:'+field)
    cann=[]
    for text in host['software']['cann'].values():
        cann.extend(line.split('=',1)[1].strip() for line in text.splitlines() if line.startswith('version='))
    if len(set(cann))!=1 or observed['cann']!=[cann[0]]:
        raise ValueError('PROFILE_CANN_DRIFT')
    model=host['model_files']
    if (observed['model_config_sha256']!=model['config.json']
            or observed['quant_model_description_sha256']!=model['quant_model_description.json']
            or observed['safetensors_index_sha256']!={n:s for n,s in model.items() if n.endswith('.safetensors.index.json')}
            or observed.get('live_config_matches_file') is not True):
        raise ValueError('PROFILE_MODEL_DRIFT')
    capabilities=scalar.get('product_capabilities')
    if capabilities is not None:
        if (len(capabilities)!=2 or any(c.get('mechanism')!=scalar['mechanism']
                or c.get('registration_sha256')!=scalar['deployment_sha256'] for c in capabilities)
                or capabilities[0].get('range')!=capabilities[1].get('range')):
            raise ValueError('PROFILE_CAPABILITY_JOIN_MISMATCH')
        request_range=capabilities[0]['range']
        origin=dict(kind='OBSERVED_TWO_RANK_CAPABILITY_BODY')
        if all(c.get('mode')=='PRODUCT_REGISTERED' for c in capabilities):
            # Equivalence compares the SAME test workload, not admission policy.
            # Keep the observed service policy separately and label this inference.
            profiles={'text_1024_tokens4':(1024,1,4,None),'text_1024_batch8_tokens4':(1024,8,4,None),
                'text_8192_tokens4':(8192,1,4,None),'text_1024_tokens16':(1024,1,16,None),
                'vision_deterministic_64_tokens4':(1024,1,4,[1,4,4])}
            if scalar['profile'] not in profiles:raise ValueError('FORMAL_COMPARISON_PROFILE_NOT_REVIEWED')
            context,seqs,tokens,grid=profiles[scalar['profile']]
            if (observed['max_model_len']!=context or observed['max_num_seqs']!=seqs
                or scalar.get('sampling',{}).get('max_tokens')!=tokens
                or any(c.get('product_qualified') is not True for c in capabilities)):
                raise ValueError('FORMAL_COMPARISON_WORKLOAD_OR_SERVICE_CHANGED')
            service_policy=request_range
            request_range=dict(max_context=context,max_tokens=tokens,max_num_seqs=seqs,single_chunk=True,image_grid=grid)
            origin=dict(kind='PINNED_PROFILE_WORKLOAD_INFERENCE_NOT_SERVICE_POLICY',
                service_admission_range_observed=service_policy,sampling_observed=scalar['sampling'],
                note='Comparison scope from the fixed test profile; not a statement that service admission is limited. Exact questions, steps, hits, logits and hidden checked by the final equivalence gate.')

    else:
        r=range_review or {}
        if (r.get('status')!='SOURCE_REVIEWED_NOT_RUNTIME_OBSERVED'
                or r.get('source_manifest_sha256')!=report.get('source_manifest_sha256')
                or r.get('implementation_sha256')!=scalar['implementation_sha256']
                or r.get('profile')!=scalar['profile']
                or scalar['mechanism'] not in r.get('mechanisms',[]) or not r.get('reason')
                or not r.get('sources')):
            raise ValueError('PROFILE_EXPLICIT_SOURCE_BOUND_RANGE_REVIEW_REQUIRED')
        for source in r['sources']:
            actual=source_manifest.get(source.get('path'),{})
            if not hexsha(source.get('sha256')) or source.get('sha256')!=actual.get('sha256'):
                raise ValueError('PROFILE_RANGE_SOURCE_SHA_MISMATCH')
        request_range=r['range']
        origin=dict(kind='SOURCE_INFERENCE_NOT_RUNTIME_OBSERVED',review=r)
    if (set(request_range)!={'max_context','max_tokens','max_num_seqs','single_chunk','image_grid'}
            or any(type(request_range[k]) is not int or request_range[k]<=0 for k in ('max_context','max_tokens','max_num_seqs'))
            or request_range['single_chunk'] is not True):
        raise ValueError('PROFILE_COMPLETE_REQUEST_RANGE_REQUIRED')
    result=dict(schema='dcat.profile.environment.v1',qualification_granted=False,
        **{k:observed[k] for k in ('hardware_device_name','torch','torch_npu','model_config_sha256',
            'quant_model_description_sha256','safetensors_index_sha256','tp','eager')},
        driver=cards['2']['driver'],firmware=cards['2']['firmware'],cann=cann[0],
        vllm=versions['vllm'],vllm_ascend=versions['vllm-ascend'],profile=scalar['profile'],
        deployment_parameters={k:observed[k] for k in ('max_model_len','max_num_batched_tokens','max_num_seqs','dtype','pp','dp')},
        range=request_range,range_source=origin,image_digest=host['image_digest'],
        runtime_reported_versions={k:observed[k] for k in ('vllm','vllm_ascend')},
        implementation_sha256=scalar['implementation_sha256'],deployment_sha256=scalar['deployment_sha256'])
    # Keep historical observations without a content manifest unqualified.
    # The distribution versions and image digest are not package identities.
    content=host['software'].get('package_content',{})
    if type(content) is not dict:
        raise ValueError('PROFILE_PACKAGE_CONTENT')
    result['package_content']=dict(content)
    environment_key(result)
    return result


def build(directory, scalar_name, host_environment, range_review=None):
    directory=Path(directory);mapping=load(directory/'sources.json')['files']
    refs=[]
    def collected(name):
        entry=mapping[name];p=directory/entry['local'];data=p.read_bytes()
        if hashlib.sha256(data).hexdigest()!=entry['sha256']:
            raise ValueError('PROFILE_ORIGINAL_SHA_MISMATCH:'+name)
        refs.append(dict(path=str(p),sha256=entry['sha256']))
        return json.loads(data)
    def local(path):
        path=Path(path);data=path.read_bytes()
        refs.append(dict(path=str(path),sha256=hashlib.sha256(data).hexdigest()))
        return json.loads(data)
    manifest=collected('source_manifest.json')
    report=local(directory/'window-report-snapshot.json')
    if report['source_manifest_sha256']!=mapping['source_manifest.json']['sha256']:
        raise ValueError('PROFILE_SOURCE_MANIFEST_JOIN_MISMATCH')
    result=facts(report,collected(scalar_name),local(host_environment),source_manifest=manifest,
        range_review=local(range_review) if range_review else None)
    result['originals']=refs
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('directory','scalar-name','host-environment','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--range-review');args=vars(p.parse_args());output=Path(args.pop('output'))
    result=build(**args)
    with output.open('xb') as f:f.write(canonical(result)+b'\n')
    print(json.dumps(dict(output=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),qualification_granted=False)))
