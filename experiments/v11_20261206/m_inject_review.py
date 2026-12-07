"""Independent criteria for M representative inject receipts."""
def registry_arguments(verb, name=None):
    action={'list':'list','show':'show','inject':'enable','query':'status','clean':'disable'}[verb]
    if verb in ('show','inject','clean') and not name:
        raise ValueError('M_REGISTRY_NAME_REQUIRED')
    return [action]+([name] if name else [])

def review_catalogue(result, stdout):
    public=result['public_catalogue'];ranks=result['ranks']
    if len(public)!=65 or len(ranks)!=2 or {r['rank'] for r in ranks}!={0,1}:
        raise ValueError('M3_CATALOGUE_OR_RANKS_MISSING')
    internal={n for row in public.values() for n in row['internal_names']}
    if len(internal)!=67:raise ValueError('M3_INTERNAL_RECIPES_MISSING')
    states={}
    for r in ranks:
        if not r['ok'] or not internal.issubset(r['value']['recipes']):raise ValueError('M3_RECIPES_MISSING')
        for name in internal:
            env=r['value']['recipes'][name]['environment']
            if env['state'] not in ('validated','available_unvalidated','unavailable','unknown') or len(env['environment_sha256'])!=64:
                raise ValueError('M3_STATE_OR_IDENTITY_MISSING')
            states[env['state']]=states.get(env['state'],0)+1
    lines=stdout.splitlines()
    for name in public:
        if sum(s.startswith(name+'  ') for s in lines)!=1:raise ValueError('M3_DISPLAY_NAME_MISSING:'+name)
    return dict(status='PASSED',public_names=65,internal_names=67,rank_states=states,qualification_granted=False)

def review_inject(result,negative):
    evidence=result.get('verification',{})
    if negative:
        if not (result.get('exit_code')==4 and result.get('automatic_clean') is True
                and result.get('recovery_proven') is True and result.get('service_healthy') is True
                and not result.get('recovery_required')
                and evidence.get('baseline',{}).get('output_sha256')
                and evidence['baseline']['output_sha256']==evidence.get('restored',{}).get('output_sha256')):
            raise ValueError('M_NEGATIVE_CLEAN_RECOVERY_NOT_PROVEN')
        reason=str(result.get('code',''))
        if not (reason=='M2_ZERO_HIT' or reason.startswith(('M2_ZERO_HIT:','M2_CONSUMER_NOT_OBSERVED:'))):
            raise ValueError('M_NEGATIVE_UNEXPECTED_REASON:'+str(result.get('code')))
    elif not (result.get('exit_code')==0 and evidence.get('status')=='HIT_AND_CONSUMER_PROVEN'):
        raise ValueError('M_INJECT_HIT_CONSUMPTION_NOT_PROVEN:'+str(result.get('code')))
    return True

def review_baseline(cold, baseline, repeated):
    """Match the existing executor: finite cold request, two stable warm requests."""
    if any(row['nonfinite'] for row in (cold, baseline, repeated)):
        raise ValueError('M_BASELINE_NONFINITE')
    if not baseline['hashes'] or baseline['hashes'] != repeated['hashes'] or baseline['choices'] != repeated['choices']:
        raise ValueError('M_BASELINE_UNSTABLE')
    return dict(status='PASSED', cold_finite=True, post_warmup_bitwise_equal=True,
                cold_bitwise_equal=cold['hashes']==baseline['hashes'] and cold['choices']==baseline['choices'])

