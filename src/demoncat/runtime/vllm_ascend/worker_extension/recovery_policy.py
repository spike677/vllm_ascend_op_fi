"""Trusted deployment policy separating byte recovery from measured recovery.

No CLI selection and no permission grant. Registration always requires a measured
proof bound to this owner, generation, deployment and complete rank set.
"""
AUTO='AUTOMATIC_CANARY_V1'
MEASURED='MEASUREMENT_RECOVERY_V2'

def policy(value=AUTO):
    if value not in (AUTO,MEASURED):raise ValueError('PRODUCT_RECOVERY_PROTOCOL_UNKNOWN')
    return value

def from_ranks(rows):
    values={policy(r.get('recovery_protocol',AUTO)) for r in rows}
    if len(values)!=1:raise ValueError('PRODUCT_RECOVERY_PROTOCOL_RANK_MISMATCH')
    return values.pop()

def core_recovered(receipt,protocol):
    policy(protocol)
    return (all(receipt.get(k) is True for k in ('bytes_restored','resources_zero','restored'))
            and (protocol==MEASURED or receipt.get('canary_exact') is True))

def registration_recovery(receipt,proof,*,owner,generation,deployment_sha256,ranks):
    """Strict all-rank, current-cycle validation; daily core recovery is insufficient."""
    if not core_recovered(receipt,MEASURED):raise ValueError('REGISTRATION_CORE_RECOVERY_REQUIRED')
    if not isinstance(proof,dict):raise ValueError('REGISTRATION_MEASURED_RECOVERY_REQUIRED')
    expected=dict(owner=owner,generation=generation,deployment_sha256=deployment_sha256)
    if any(proof.get(k)!=v for k,v in expected.items()):raise ValueError('REGISTRATION_RECOVERY_IDENTITY_MISMATCH')
    rows=proof.get('ranks')
    if (not isinstance(rows,list) or not ranks or any(type(r) is not int for r in ranks)
        or len(set(ranks))!=len(ranks) or len(rows)!=len(ranks)
        or any(not isinstance(r,dict) or type(r.get('rank')) is not int for r in rows)
        or sorted(r['rank'] for r in rows)!=sorted(ranks)):
        raise ValueError('REGISTRATION_RECOVERY_RANK_SET_MISMATCH')
    for r in rows:
        before=r.get('baseline');after=r.get('after_clean')
        if not isinstance(before,dict) or not before or before!=after:
            raise ValueError('REGISTRATION_RECOVERY_NOT_EXACT')
        for key in ('hidden_sha256','logits_sha256'):
            values=before.get(key)
            if (not isinstance(values,list) or not values or any(type(v) is not str or len(v)!=64
                    or any(c not in '0123456789abcdef' for c in v) for v in values)):
                raise ValueError('REGISTRATION_RECOVERY_FINGERPRINT_REQUIRED')
        if r.get('fresh_request_after_clean') is not True or r.get('all_finite') is not True:
            raise ValueError('REGISTRATION_RECOVERY_FRESH_FINITE_REQUEST_REQUIRED')
    return True
