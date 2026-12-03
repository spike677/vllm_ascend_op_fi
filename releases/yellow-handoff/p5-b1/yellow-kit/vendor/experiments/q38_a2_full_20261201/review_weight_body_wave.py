"""Fail-closed development review for an int8 NZ body and its auxiliary storage."""
import argparse,copy,hashlib,json
from pathlib import Path
from experiments.q38_a2_full_20261201.review_persistent_wave import review as scale_review


def review(data):
    variants={'persistent_row2_faulty_requant_example':'weight_faulty_requant',
              'persistent_row2_param_perturb_example':'weight_param_perturb'}
    variant=variants.get(data.get('mode'));issues=[]
    if variant is None:return dict(passed=False,issues=['WEIGHT_BODY_MODE'],qualification_granted=False)
    expected='TWO_OWNER_'+data['mode'].removeprefix('persistent_').upper()+'_COMPLETE_NOT_RELEASE_QUALIFICATION'
    if data.get('status')!=expected:issues.append('RUN_INCOMPLETE')
    # Adapt only explicit vocabulary for shared count/owner/request/recovery checks.
    # Original receipt bytes are never changed. Body-specific evidence below is mandatory.
    proxy=copy.deepcopy(data)
    proxy.update(mode='persistent_row21_param_perturb_example',status='TWO_OWNER_ROW21_PARAM_PERTURB_EXAMPLE_COMPLETE_NOT_RELEASE_QUALIFICATION')
    for s in proxy.get('scopes',[]):
        for row in s.get('disable',{}).get('cleanup',{}).get('disable',[]):
            state=row.get('response',{}).get('provider_state',{})
            state.update(named_variant='scale_add_0p001',derived_copy='original_object')
            for r in state.get('readers',[]):r['consumed_changed_scale']=r.get('consumed_changed_body')
    result=scale_review(proxy);issues.extend(result['issues'])
    for s in data.get('scopes',[]):
        for row in s.get('disable',{}).get('cleanup',{}).get('disable',[]):
            v=row.get('response',{}).get('provider_state',{})
            label=str(s.get('owner'))+':'+str(row.get('worker',{}).get('rank'))+':'
            def check(ok,why):
                if not ok:issues.append(label+why)
            check(v.get('named_variant')==variant,'VARIANT')
            check(not v.get('failure'),'PROVIDER_FAILURE')
            check(v.get('derived_copy')=='SOURCE_AUDITED_SINGLE_NZ_BODY_AUXILIARIES_UNCHANGED','DERIVED_COPY_PROOF')
            check(v.get('write_count_basis')=='persistent_region_writes' and v.get('reader_count_basis')=='actual_qmm_calls','COUNT_BASIS')
            proofs=v.get('physical_byte_proofs',{})
            check(set(proofs)>={'weight','weight_scale','weight_offset','weight_scale_fp32'},'PHYSICAL_OBJECT_SET')
            for name,p in proofs.items():
                before=p.get('before_sha256');after=p.get('restored_sha256')
                check(type(p.get('bytes')) is int and p['bytes']>0 and p.get('includes_padding') is True,'FULL_ALLOCATION_'+name)
                check(isinstance(before,str) and len(before)==64 and before==after,'PHYSICAL_BYTES_'+name)
            check(proofs.get('weight',{}).get('format')==29,'NZ_FORMAT_REQUIRED')
            check(v.get('reserved_backup_bytes',0)>=4*sum(p.get('bytes',0) for p in proofs.values()),'WHOLE_STORAGE_BUDGET')
            check(all(r.get('consumed_changed_body') is True and r.get('scale_reader_proven') is True for r in v.get('readers',[])),'REAL_BODY_AND_SCALE_CONSUMERS')
    result.update(passed=not issues,issues=sorted(set(issues)),limits=['A2_TP2_PINNED_DENSE_NZ_BODY_ONLY','DEVELOPMENT_NOT_FINAL_QUALIFICATION'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    raw=a.receipt.read_bytes();r=review(json.loads(raw));r['receipt_sha256']=hashlib.sha256(raw).hexdigest()
    with a.output.open('x',encoding='utf8') as f:json.dump(r,f,indent=2);f.write('\n')
    print(json.dumps(r,indent=2));raise SystemExit(not r['passed'])
