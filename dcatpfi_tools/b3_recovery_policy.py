"""Deployment policy: framework defaults, explicit deployment overrides."""
POLICIES=frozenset(('state_reset_only','rebuild_once'))

def select(framework_profile=None,deployment=None):
    profile=framework_profile or {};deployment=deployment or {}
    default=profile.get('recovery_policy_default','state_reset_only')
    override=deployment.get('recovery_policy')
    selected=default if override is None else override
    if default not in POLICIES or selected not in POLICIES:
        raise ValueError('INVALID_DEPLOYMENT_RECOVERY_POLICY')
    return dict(mode=selected,source='deployment' if override is not None else 'framework_profile' if 'recovery_policy_default' in profile else 'unknown_deployment_default',
                automatic_rebuild=selected=='rebuild_once')
