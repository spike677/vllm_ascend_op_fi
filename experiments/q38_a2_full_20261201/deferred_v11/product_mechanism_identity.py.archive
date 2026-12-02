"""Trusted per-mechanism identity context; no admission or permit grant.

Only deployment bootstrap can install the source policy. A request cannot
choose a source root, Native file, release identity or closure member.
"""
from copy import deepcopy
from dataclasses import dataclass

from dcatpfi_tools.mechanism_identity import (
    InstalledSources, binding_identity, build_from_reader,
)
from .deployment_authorization import authority_for
from .product_registration import observe_identity, validate_identity, sha

ATTRIBUTE = '_demoncat_mechanism_identity_context'


@dataclass(frozen=True)
class IdentityContext:
    authority: object
    policy: dict
    sources: InstalledSources
    release_sha256: str


def install(worker, *, authority, operator, policy, sources, release_sha256):
    if (authority is None or authority_for(worker) is not authority
            or authority.authorize_operator(operator, 'mechanism_identity.install') is not True):
        raise PermissionError('MECHANISM_IDENTITY_TRUSTED_BOOTSTRAP_REQUIRED')
    if hasattr(worker, ATTRIBUTE):
        raise ValueError('MECHANISM_IDENTITY_CONTEXT_ALREADY_INSTALLED')
    runtime = vars(worker).get('_demoncat_worker_fault_runtime')
    if runtime is not None and (vars(runtime).get('_leases') or vars(runtime).get('_tenants')):
        raise ValueError('MECHANISM_IDENTITY_INSTALL_BEFORE_ATTACH_REQUIRED')
    if type(sources) is not InstalledSources or not sha(release_sha256):
        raise ValueError('MECHANISM_IDENTITY_EXPLICIT_SOURCES_AND_RELEASE_REQUIRED')
    if policy.get('schema') != 'dcat.closure.policy.v1' or not policy.get('mechanisms'):
        raise ValueError('MECHANISM_IDENTITY_REVIEWED_POLICY_REQUIRED')
    # A private copy prevents later mutation of the caller's policy object.
    setattr(worker, ATTRIBUTE, IdentityContext(authority, deepcopy(policy), sources, release_sha256))


def capability_binding(worker, mechanism, *, request_range, native_library=None):
    context = vars(worker).get(ATTRIBUTE)
    if context is None:
        # Historical non-migrated deployments retain their old identity protocol.
        # A v1 closure deployment's entry census must require the new protocol.
        return None
    if type(context) is not IdentityContext or authority_for(worker) is not context.authority:
        raise ValueError('MECHANISM_IDENTITY_AUTHORITY_CHANGED')
    actual = observe_identity(worker, mechanism, native_library)
    actual['request_range'] = deepcopy(request_range)
    validate_identity(actual, expected_request_range=request_range)
    facts = {k:v for k,v in actual.items()
             if k not in ('rank', 'hardware_logical_device', 'implementation_sha256')}
    closure = build_from_reader(mechanism, context.policy, context.sources)
    return binding_identity(closure, facts, mode='product', variant=mechanism,
                            parameter_range=request_range, release_sha256=context.release_sha256)
