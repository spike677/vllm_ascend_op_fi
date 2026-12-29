"""Recheck original acceptance plus fresh-process final-release evidence.

No old artifact is relabeled as RF. Each link retains its implementation and
deployment hashes. A representative is allowed only for acceptance on RF.
"""
from pathlib import Path
from .records import Refusal,load,sha_file,hexsha,verify_evidence
from .consistency_gate import verify_scopes
from .equivalence import environment_key,review_final
from .deployment_metadata import verify_census,effect_absent


def verify(record,base):
    base=Path(base)
    if effect_absent(record):raise Refusal('E0_CANNOT_REGISTER_FORMAL_PASS')
    verify_census(record,base)
    def original(ref):
        if not isinstance(ref,dict) or not ref.get('path') or not hexsha(ref.get('sha256')):
            raise Refusal('RELEASE_CHAIN_ORIGINAL_REQUIRED')
        path=Path(ref['path']);path=path if path.is_absolute() else base/path
        if not path.is_file() or sha_file(path)!=ref['sha256']:
            raise Refusal('RELEASE_CHAIN_ORIGINAL_SHA_MISMATCH')
        return load(path)
    def environment(ref,identity):
        value=original(ref)
        environment_key(value)
        for key in ('implementation_sha256','deployment_sha256'):
            if value.get(key)!=identity.get(key):raise Refusal('RELEASE_CHAIN_ENVIRONMENT_IDENTITY:'+key)
        return value
    chain=original(record.get('release_chain'))
    if chain.get('schema')!='dcat.release_chain.v1':raise Refusal('RELEASE_CHAIN_SCHEMA')
    acceptance=original(chain.get('acceptance_record'))
    for key in ('mechanism','class_id','mode','result','effect','review','admission','resolved_targets','expected_ranks'):
        if acceptance.get(key)!=record.get(key):raise Refusal('RELEASE_CHAIN_ACCEPTANCE_MISMATCH:'+key)
    # This invokes all existing census, owner, rank, negative, consumer,
    # recovery and three-cycle checks. Only the old cross-process proof is
    # replaced by the checked final-release link below.
    verify_evidence(acceptance,base,_acceptance_only=True)
    old_env=environment(chain.get('acceptance_environment'),acceptance)
    final_env=environment(chain.get('final_environment'),record)
    if environment_key(old_env)!=environment_key(final_env):
        raise Refusal('RELEASE_CHAIN_ENVIRONMENT_CHANGED_FULL_PROFILE_REQUIRED')
    source=acceptance;source_env=old_env
    if chain.get('representative_acceptance_record') is not None:
        if acceptance['implementation_sha256']!=record['implementation_sha256']:
            raise Refusal('RELEASE_CHAIN_PRIOR_RELEASE_NEEDS_OWN_FINAL_RUN')
        source=original(chain['representative_acceptance_record'])
        if (source.get('class_id')!=record['class_id']
                or source.get('implementation_sha256')!=record['implementation_sha256']):
            raise Refusal('RELEASE_CHAIN_REPRESENTATIVE_CLASS_OR_RELEASE')
        metadata=load(Path(__file__).with_name('metadata.json'))['mechanisms']
        classes={m['mechanism']:m['class_id'] for m in metadata}
        if classes.get(source.get('mechanism'))!=record['class_id']:
            raise Refusal('RELEASE_CHAIN_REPRESENTATIVE_METADATA_CLASS')
        verify_evidence(source,base,_acceptance_only=True)
        source_env=environment(chain.get('representative_environment'),source)
        if environment_key(source_env)!=environment_key(final_env):
            raise Refusal('RELEASE_CHAIN_REPRESENTATIVE_DEPLOYMENT')
    bundle=original(source.get('consistency'))
    first=original(bundle['cycles'][0]);final=original(chain.get('final_cycle'))
    if (final.get('mechanism')!=source['mechanism']
            or final.get('implementation_sha256')!=record['implementation_sha256']
            or final.get('deployment_sha256')!=record['deployment_sha256']
            or final.get('cycle_index')!=0):
        raise Refusal('RELEASE_CHAIN_FINAL_CYCLE_IDENTITY')
    final_raw=original(chain.get('final_product_effect_raw'))
    if 'service_baseline' in final and final_raw.get('service_closing')!=chain.get('final_service_closing'):
        raise Refusal('RELEASE_CHAIN_FINAL_CLOSING_MISMATCH')
    final_identity=dict(record,mechanism=source['mechanism'])
    verify_scopes(final_identity,[final],final_raw,[chain['final_cycle']],base=base)
    semantics=original(chain.get('semantic_review'))
    if (semantics.get('mechanism')!=source['mechanism'] or semantics.get('status')!='UNCHANGED'
            or semantics.get('before_implementation_sha256')!=source['implementation_sha256']
            or semantics.get('after_implementation_sha256')!=record['implementation_sha256']):
        raise Refusal('RELEASE_CHAIN_SEMANTIC_REVIEW_IDENTITY')
    original(semantics.get('source_comparison'))
    result=review_final(first,final,first_environment=source_env,final_environment=final_env,
        semantic_identity=semantics.get('before_semantics_sha256'),
        final_semantic_identity=semantics.get('after_semantics_sha256'),
        service_closings=[bundle.get('service_closing'),chain.get('final_service_closing')],base=base)
    if result['status']!='PASSED':raise Refusal('RELEASE_CHAIN_FINAL_NOT_PASSED:'+','.join(result['issues']))
    return dict(status='PASSED',acceptance_implementation_sha256=acceptance['implementation_sha256'],
        final_implementation_sha256=record['implementation_sha256'],representative=source['mechanism'],
        final_review=result,qualification_granted=False)
