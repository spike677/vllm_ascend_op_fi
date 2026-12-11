"""Pure control identity checks, before any selected recipe may write."""


def validate(runtime,contract,*,digest):
    required={'call_id','mode','recipe_sha256','members','boot_ids'}
    if not isinstance(contract,dict) or set(contract)!=required:
        raise ValueError('B3_CONTROL_CONTRACT_FIELDS')
    if (not isinstance(contract['call_id'],str) or len(contract['call_id'])!=32 or
            any(c not in '0123456789abcdef' for c in contract['call_id'])):
        raise ValueError('B3_CONTROL_CALL_ID')
    if contract['mode']!=runtime.mode or contract['recipe_sha256']!=digest:
        raise ValueError('B3_CONTROL_MODE_OR_RECIPE_CHANGED')
    from .control_topology import control_members
    members=control_members(runtime)
    if contract['members']!=list(members) or set(contract['boot_ids'])!={str(r) for r in members}:
        raise ValueError('B3_CONTROL_GROUP_CHANGED')
    if contract['boot_ids'][str(runtime.rank)]!=runtime.boot_id:
        raise ValueError('B3_WORKER_BOOT_CHANGED_REBOOTSTRAP_REQUIRED')
    return dict(call_id=contract['call_id'],boot_id=runtime.boot_id,mode=runtime.mode,recipe_sha256=digest)
