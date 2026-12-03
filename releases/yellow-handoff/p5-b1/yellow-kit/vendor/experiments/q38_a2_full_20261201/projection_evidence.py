"""Reject incomplete same-return evidence; never promotes older receipts."""
import hashlib
import math
import struct


def require(ok, code):
    if not ok:raise ValueError(code)


def bf16_sha(value):
    require(type(value) in (int,float) and math.isfinite(value),'PAIRED_CELL_NOT_FINITE')
    raw=struct.pack('<f',value)
    require(raw[:2]==b'\0\0','PAIRED_CELL_NOT_BF16_REPRESENTABLE')
    return hashlib.sha256(raw[2:]).hexdigest()


def check_site(site, mechanism, device):
    r=site.get('rewritten_region',{})
    require(all(type(r.get(k)) is int and r[k]>0 for k in
        ('object_id','storage_id','storage_address','storage_bytes','lease_token','generation')),
        'ACTUAL_REGION_IDENTITY_MISSING')
    require(type(r.get('byte_start')) is int and type(r.get('byte_end')) is int
        and 0<=r['byte_start']<r['byte_end']<=r['storage_bytes'], 'REGION_BYTE_RANGE_INVALID')
    require(r.get('shape')==[1] and r.get('stride')==[1] and r.get('dtype')=='torch.bfloat16'
        and r['byte_end']-r['byte_start']==2 and r.get('device')==device
        and isinstance(r.get('owner'),str) and r['owner'], 'PROJECTION_REGION_LAYOUT_OR_OWNER_INVALID')
    require(site.get('consumed') is True and site.get('restored') is True
        and site.get('before_sha256')==site.get('restored_sha256'), 'REGION_RECOVERY_UNPROVEN')
    require(site.get('changed_elements') in (0,1)
        and site['changed_elements']==int(site.get('after_sha256')!=site.get('before_sha256')),
        'REGION_CHANGE_CONTRADICTION')
    require(isinstance(site.get('after_sha256'),str) and len(site['after_sha256'])==64,
        'REWRITTEN_VALUE_DIGEST_MISSING')
    if mechanism=='39.matmul_range':
        p=site.get('paired_operator_output',{})
        shape=site.get('shape');stride=site.get('stride')
        require(isinstance(shape,list) and len(shape)==2 and all(type(n) is int and n>0 for n in shape)
            and isinstance(stride,list) and len(stride)==2 and site.get('dtype')=='torch.bfloat16',
            'ACTUAL_PRODUCER_LAYOUT_MISSING')
        require(p.get('producer')=='torch_npu.npu_quant_matmul'
            and p.get('scope')=='SELECTED_CELL_OF_SAME_REAL_RETURN'
            and p.get('source')=='ACTUAL_CAPTURED_QMM_OPERANDS_AND_ACTUAL_RETURN'
            and p.get('index')==[shape[0]-1,0], 'PAIRED_REAL_RETURN_UNPROVEN')
        require(bf16_sha(p.get('native_value'))==site['before_sha256']
            and bf16_sha(p.get('replacement_value'))==site['after_sha256'], 'PAIRED_CELL_BYTES_MISMATCH')
        ref=p.get('full_range_reference');tol=p.get('control_tolerance')
        require(type(ref) in (int,float) and math.isfinite(ref)
            and type(tol) in (int,float) and math.isfinite(tol) and tol>=0
            and abs(ref-p['native_value'])<=tol and site.get('full_range_control_passed') is True,
            'PAIRED_CONTROL_NOT_PROVEN')


def review(data):
    mechanism=data['mechanism']
    require(mechanism in ('39.output_proxy','39.matmul_range'),'PROJECTION_EVIDENCE_MECHANISM_UNSUPPORTED')
    checked=0
    for scope in data['scopes']:
        devices={w['rank']:'npu:'+str(w['observed_logical_device']) for w in scope['workers']}
        for request in scope['requests']:
            for rank in request['result']['ranks']:
                rows=[s for s in rank['sites'] if s['eligible']]
                require(len(rows)==rank['coverage']['eligible'],'PROJECTION_CALL_EVIDENCE_INCOMPLETE')
                for site in rows:check_site(site,mechanism,devices[rank['rank']]);checked+=1
    require(checked>0,'PROJECTION_REAL_CALLS_REQUIRED')
    return dict(checked_calls=checked,rewritten_regions_verified=True,
        paired_operator_output_verified=mechanism=='39.matmul_range',qualification_granted=False)
