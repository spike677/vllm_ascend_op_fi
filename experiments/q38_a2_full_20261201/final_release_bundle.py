"""Join unchanged acceptance originals to an independently collected RF run.

This tool never supplies a missing observation or grants qualification without
the existing L3 release-chain gate. A prior-release item needs its own RF run.
"""
import argparse
import copy
import json
from pathlib import Path

from acceptance_bundle import archive
from dcatpfi_tools.records import load, hexsha, verify_evidence
from dcatpfi_tools.equivalence import environment_key


def copy_objects(source, destination):
    source = Path(source)
    for path in sorted((source / 'originals').iterdir()):
        if not path.is_file() or not hexsha(path.name):
            raise ValueError('ACCEPTANCE_CONTENT_ADDRESS_REQUIRED')
        archive(path, destination, path.name)


def representative(*, acceptance, acceptance_environment, representative_bundle, output):
    """RF acceptance may reuse an already verified RF class/deployment run.

    Keep this item's own targets and three-cycle originals. Never substitute
    the representative's hits or use this route for prior-release acceptance.
    """
    acceptance, representative_bundle, output=map(Path,(acceptance,representative_bundle,output))
    if output.exists():raise ValueError('NEW_FINAL_BUNDLE_DIRECTORY_REQUIRED')
    own=load(acceptance/'acceptance-record.json')
    rep=load(representative_bundle/'final-record.json')
    verify_evidence(own,acceptance,_acceptance_only=True)
    verify_evidence(rep,representative_bundle)
    if own['implementation_sha256']!=rep['implementation_sha256']:
        raise ValueError('REPRESENTATIVE_PRIOR_RELEASE_NEEDS_OWN_RUN')
    chain=load(representative_bundle/rep['release_chain']['path'])
    source=load(representative_bundle/chain['acceptance_record']['path'])
    if source['implementation_sha256']!=rep['implementation_sha256'] or chain.get('representative_acceptance_record'):
        raise ValueError('REPRESENTATIVE_ACCEPTANCE_ON_RF_REQUIRED')
    if own['class_id']!=source['class_id']:
        raise ValueError('REPRESENTATIVE_SAME_CLASS_REQUIRED')
    env=load(acceptance_environment)
    rep_env=load(representative_bundle/chain['final_environment']['path'])
    if environment_key(env)!=environment_key(rep_env):
        raise ValueError('REPRESENTATIVE_SAME_ENVIRONMENT_REQUIRED')
    for key in ('implementation_sha256','deployment_sha256'):
        if env.get(key)!=own[key] or own[key]!=rep[key]:
            raise ValueError('REPRESENTATIVE_EXACT_DEPLOYMENT_IDENTITY_REQUIRED:'+key)
    output.mkdir(parents=True)
    copy_objects(acceptance,output);copy_objects(representative_bundle,output)
    def save(name,value):
        path=output/name
        with path.open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
        return archive(path,output)
    joined=dict(chain,acceptance_record=archive(acceptance/'acceptance-record.json',output),
        acceptance_environment=archive(acceptance_environment,output),
        final_environment=archive(acceptance_environment,output),
        representative_acceptance_record=chain['acceptance_record'],
        representative_environment=chain['acceptance_environment'])
    final=dict(own,qualification_granted=False,release_chain=save('release-chain.json',joined))
    verify_evidence(final,output)
    ref=save('final-record.json',final)
    return dict(status='FINAL_RELEASE_REPRESENTATIVE_CHAIN_VERIFIED',mechanism=own['mechanism'],
        representative=source['mechanism'],record=ref,qualification_granted=False,l3_registration_still_required=True)


def build(*, acceptance, final_directory, final_effect, before_environment,
          final_environment, semantic_review, source_comparison, output):
    acceptance, final_directory, output = map(Path, (acceptance, final_directory, output))
    if output.exists():
        raise ValueError('NEW_FINAL_BUNDLE_DIRECTORY_REQUIRED')
    old = load(acceptance / 'acceptance-record.json')
    verify_evidence(old, acceptance, _acceptance_only=True)
    before, after = load(before_environment), load(final_environment)
    if environment_key(before) != environment_key(after):
        raise ValueError('FINAL_BUNDLE_ENVIRONMENT_CHANGED')
    for key in ('implementation_sha256', 'deployment_sha256'):
        if before.get(key) != old[key] or not hexsha(after.get(key)):
            raise ValueError('FINAL_BUNDLE_ENVIRONMENT_IDENTITY:' + key)
    semantics, comparison = load(semantic_review), load(source_comparison)
    for value in (semantics, comparison):
        if (value.get('before_implementation_sha256') != old['implementation_sha256']
                or value.get('after_implementation_sha256') != after['implementation_sha256']):
            raise ValueError('FINAL_BUNDLE_SOURCE_REVIEW_IDENTITY')
    if semantics.get('mechanism') != old['mechanism'] or semantics.get('status') != 'UNCHANGED':
        raise ValueError('FINAL_BUNDLE_SEMANTIC_REVIEW_REQUIRED')
    mapping = load(final_directory / 'sources.json')['files']
    if final_effect not in mapping:
        raise ValueError('FINAL_BUNDLE_EFFECT_NOT_COLLECTED')
    output.mkdir(parents=True)
    copy_objects(acceptance, output)
    refs = {name: archive(final_directory / row['local'], output, row['sha256'])
            for name, row in mapping.items()}
    raw_ref = refs[final_effect]
    raw = load(output / raw_ref['path'])
    scopes = raw.get('scopes', [])
    if len(scopes) != 1 or raw.get('reopen_scope'):
        raise ValueError('FINAL_BUNDLE_ONE_FRESH_PROCESS_CYCLE_REQUIRED')
    scalar_ref = refs.get(Path(scopes[0]['effect_raw']['path']).name)
    if scalar_ref is None or scalar_ref['sha256'] != scopes[0]['effect_raw']['sha256']:
        raise ValueError('FINAL_BUNDLE_SCALAR_ORIGINAL_REQUIRED')
    scalar = load(output / scalar_ref['path'])
    if (scalar.get('mechanism') != old['mechanism'] or scalar.get('cycle_index') != 0
            or scalar.get('cross_process_only') is not True):
        raise ValueError('FINAL_BUNDLE_OWN_CROSS_PROCESS_RUN_REQUIRED')
    targets = sorted({hit['site'] for worker in scalar['workers']
        for phase in worker['phases'] if phase['phase'] == 'fault'
        for observation in phase.get('hit_observations', [])
        for hit in observation.get('hits', []) if hit.get('applied') is True
        and isinstance(hit.get('site'), str) and hit['site']})
    if targets != sorted(old['resolved_targets']):
        raise ValueError('FINAL_BUNDLE_ACTUAL_RF_TARGETS_CHANGED')

    def save(name, value):
        path = output / name
        with path.open('x', encoding='utf8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
        return archive(path, output)

    final = copy.deepcopy(old)
    final.update(implementation_sha256=after['implementation_sha256'],
                 deployment_sha256=after['deployment_sha256'], qualification_granted=False)
    from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import AUTO,policy
    protocol=policy(scalar.get('recovery_protocol',AUTO))
    if policy(scopes[0].get('recovery_protocol',AUTO))!=protocol:
        raise ValueError('FINAL_BUNDLE_RECOVERY_PROTOCOL_MISMATCH')
    final['recovery_protocol']=protocol
    final['census'] = save('rf-census.json', dict(schema='dcat.auto_target_census.frozen.v1',
        mechanism=old['mechanism'], implementation_sha256=final['implementation_sha256'],
        deployment_sha256=final['deployment_sha256'], mode=final['mode'],
        mechanisms=[dict(mechanism=old['mechanism'], resolved_targets=targets,
            resolved_target_count=len(targets), evidence=[scalar_ref],
            scope='ACTUAL_RF_FAULT_HIT_SITES')], qualification_granted=False))
    reviewed_semantics = dict(semantics, source_comparison=archive(source_comparison, output))
    final['release_chain'] = save('release-chain.json', dict(schema='dcat.release_chain.v1',
        acceptance_record=archive(acceptance / 'acceptance-record.json', output),
        acceptance_environment=archive(before_environment, output),
        final_environment=archive(final_environment, output), final_cycle=scalar_ref,
        final_product_effect_raw=raw_ref, final_service_closing=raw.get('service_closing'),
        semantic_review=save('semantic-review.json', reviewed_semantics)))
    # Original source/owner/rank/consumer/recovery/negative/fingerprint gates all run.
    verify_evidence(final, output)
    record_ref = save('final-record.json', final)
    return dict(status='FINAL_RELEASE_CHAIN_VERIFIED', mechanism=old['mechanism'],
                record=record_ref, implementation_sha256=final['implementation_sha256'],
                qualification_granted=False, l3_registration_still_required=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('acceptance', 'final-directory', 'final-effect', 'before-environment',
                 'final-environment', 'semantic-review', 'source-comparison', 'output'):
        parser.add_argument('--' + name, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
