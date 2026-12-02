"""Read-only v2 capabilities in the same product CLI shape as transient sites.

This neither installs a permit nor enables a provider. Names are explicit;
the reviewed Qwen weight and KV variants share this serial 1024/4 profile.
"""
NAMES = frozenset(('external.row21_param_perturb', 'external.row12_lm_head_weight',
                  'external.row2_faulty_requant', 'external.row2_param_perturb',
                  'external.row14_int8_token_post', 'external.row14_int8_head_post',
                  'external.row14_fp8_token_post', 'external.row14_fp8_head_post',
                  'external.row14_int8_token_pre_saturating', 'external.row14_int8_head_pre_saturating',
                  'external.row14_fp8_token_pre_saturating', 'external.row14_fp8_head_pre_saturating',
                  'external.row40_in_block', 'external.row40_cross_block'))


def capability(worker, spec):
    if spec.mechanism not in NAMES:
        return None
    from .external_provider import factory_sha256
    from .deployment_acceptance import observe_deployment
    from .deployment_authorization import authority_for
    from .external_persistent_runtime import ATTRIBUTE
    from .product_registration import digest, implementation_identity
    from .serving_context import require
    authority = authority_for(worker)
    require(authority is not None, 'EXTERNAL_V2_TRUSTED_DEPLOYMENT_REQUIRED')
    actual = observe_deployment(worker, worker.model_runner.model)
    specs = {}
    for name, (entry, model) in sorted(getattr(worker, ATTRIBUTE, {}).items()):
        require(model is worker.model_runner.model and actual == entry.expected_deployment,
                'EXTERNAL_V2_DEPLOYMENT_IDENTITY_MISMATCH')
        require(factory_sha256(entry.factory) == entry.source_sha256, 'EXTERNAL_V2_SOURCE_SHA_MISMATCH')
        specs[name] = dict(source_sha256=entry.source_sha256, region_kind=entry.region_kind)
    common = {k:v for k,v in actual.items() if k not in ('rank','hardware_logical_device')}
    sha = digest(dict(schema='demoncat.product.persistent.session.identity.v1',
        deployment=common, source=authority.source, specs=specs,
        implementation_sha256=implementation_identity(), mode='PRODUCT_ACCEPTANCE_ONLY'))
    result=dict(status='PRODUCT_CANDIDATE', mechanism=spec.mechanism,
        mode='PRODUCT_ACCEPTANCE_ONLY', product_qualified=False,
        registration_sha256=sha, admission_record_sha256=None, registration_issue=None,
        range=dict(max_context=1024,max_tokens=4,max_num_seqs=1,single_chunk=True,image_grid=None),
        named_variant=spec.mechanism, user_prompt_registry=False,
        external_provider=dict(source_sha256=spec.source_sha256,
            region_kind=spec.region_kind, qualification_granted=False))
    from .product_mechanism_identity import capability_binding
    identity=capability_binding(worker,spec.mechanism,request_range=result['range'])
    if identity is not None:
        result.update(mechanism_identity=identity,registration_sha256=identity['registration_sha256'],
                      deployment_sha256=identity['deployment_sha256'],session_sha256=sha)
    return result
