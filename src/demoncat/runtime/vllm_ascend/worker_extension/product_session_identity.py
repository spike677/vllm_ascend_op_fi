"""Deployment-wide session identity; never an admission or qualification grant."""
from .product_registration import digest, implementation_identity
from .deployment_acceptance import observe_deployment
from .deployment_authorization import authority_for


def session_identity(worker):
    authority = authority_for(worker)
    if authority is None:
        raise ValueError('TRUSTED_PRODUCT_DEPLOYMENT_AUTHORITY_REQUIRED')
    profiles = getattr(worker, '_demoncat_product_profiles', {})
    if not profiles:
        raise ValueError('PRODUCT_PROFILES_NOT_CONFIGURED')
    observed = observe_deployment(worker, worker.model_runner.model)
    # Device ordinal is rank-local. Hardware type, TP and all other observed
    # deployment fields remain in the common digest and are compared by host.
    common = {k: v for k, v in observed.items()
              if k not in ('hardware_logical_device', 'rank')}
    from .external_provider import external_site
    specs = {}
    for name, profile in sorted(profiles.items()):
        external = external_site(worker, profile['mechanism'], validate=True)
        specs[name] = dict(profile=profile,
            external_source_sha256=external.source_sha256 if external else None)
    return digest(dict(schema='demoncat.product.session.identity.v1',
        source=authority.source, deployment=common, profiles=specs,
        implementation_sha256=implementation_identity()))
