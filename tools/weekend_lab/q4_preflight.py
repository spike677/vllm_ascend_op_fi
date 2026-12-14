"""Controller-only checks on the exact deployed Worker target list and refusal proof."""
def weight_block(name,targets):
    if name.startswith(('b3.row2.weight_', 'generic.weight.')):
        if not targets or any(t.get('weight_dtype')!='torch.int8' for t in targets):
            return 'B3_WEIGHT_LAYOUT'
    return None

def checked_refusal(reply,rc):
    if rc!=4 or reply['exit_code']!=4 or reply.get('service_healthy') is not True or reply.get('scheduler_paused') is not False:
        return False
    rows=reply.get('ranks',[])
    if sorted(r.get('rank',-1) for r in rows)!=[0,1]:return False
    if reply.get('recovery_proven') is True:return True
    if reply.get('state_unchanged') is not True:return False
    for r in rows:
        a=r.get('audit',{})
        if r.get('ok') is not False or a.get('rank')!=r['rank'] or a.get('owner',1) is not None or a.get('recovery_required') is not False:
            return False
        if any(a.get(k)!=0 for k in ('active_hooks','kv_leases','method_pins','snapshots','native_regions','hccl_state','hccl_buffer_bytes','pending')):
            return False
    return True
