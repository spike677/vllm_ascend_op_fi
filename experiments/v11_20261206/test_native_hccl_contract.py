import copy
import types
import unittest
from unittest.mock import patch
import torch
from test_collective_contract_observer import Group,distributed
from fault_injection.b3.collective_contract_observer import CollectiveObserver
from fault_injection.b3.collective_reference import reference
from fault_injection.b3.native_region_probe import digest
from fault_injection.b3.native_hccl_evidence import LIBRARY_SHA,validate_log
from fault_injection.b3.native_collective_contracts import review,NAME,agree
from fault_injection.b3.environment import fingerprint


def logs(fault,count=24):
    return [dict(pid=123,order=4,symbol='HcclAllReduce',phase=p,send='0x1234',count=count,
        state=2 if fault else 0,result=0) for p in
        (['quantized_before_real_hccl','entry','real_completed'] if fault else ['entry'])]


class FakeEvidence:
    def offset(self):return 0
    def collect(self,offset,before,*,fault):
        sha=digest(reference(before,'signed_zero'))
        return dict(log=logs(fault,before.numel()),library_sha256=LIBRARY_SHA,
            quantized_sha256=sha if fault else None,reference_sha256=sha if fault else None)
    def released(self):return dict(state=0,buffer_bytes=0,library_sha256=LIBRARY_SHA)


def report(fault):
    group=Group();original=group.all_reduce
    def wrapper(value):return original(value.clone() if fault else value)
    group.all_reduce=wrapper
    runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['p'],req_id_to_index={'p':0}))
    o=CollectiveObserver(torch.nn.Module(),runner,rank=0)
    o.configure(group,wrapper,original,group.device_communicator.all_reduce,distributed,fault,native=FakeEvidence())
    with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':3}),),{}):
        group.all_reduce(torch.arange(24,dtype=torch.bfloat16).reshape(3,8)-12)
    if o.errors:raise AssertionError(o.errors)
    r=dict(phase='fault' if fault else 'baseline',complete=True,errors=[],pages=[o.page(0,256)],
        context=dict(members=[0,1],group_name='tp:0'),recipe_name=NAME if fault else None,
        active_sites=['@tp'] if fault else [],counts={'@tp':[1,1,0]} if fault else None)
    return seal(r)


def seal(r):
    for p in r['pages']:p['sha256']=fingerprint({k:v for k,v in p.items() if k!='sha256'})
    r['sha256']=fingerprint({k:v for k,v in r.items() if k!='sha256'});return r


class NativeHCCLTests(unittest.TestCase):
    def test_baseline_and_fault_require_native_symbol_and_disarm(self):
        for fault in (False,True):self.assertEqual(len(review(report(fault))['calls']),1)
    def test_entry_variant_evidence_cannot_replace_native(self):
        r=report(True)
        for e in r['pages'][0]['events']:
            if e['kind']=='collective_native':e['kind']='entry_only'
        with self.assertRaisesRegex(ValueError,'SYMBOL_OR_DISARM'):review(seal(r))
    def test_foreign_elf_wrong_reference_and_live_state_refused(self):
        for mode in ('elf','reference','state'):
            r=report(True)
            for e in r['pages'][0]['events']:
                if e['kind']=='collective_native':
                    if mode=='elf':e['proof']['library_sha256']='0'*64
                    if mode=='reference':e['proof']['reference_sha256']='0'*64
                if e['kind']=='collective_native_released' and mode=='state':e['audit']['state']=3
            with self.subTest(mode=mode),self.assertRaises(ValueError):review(seal(r))
    def test_logs_require_same_real_call_and_completion(self):
        for mode in ('order','send','result','phase','count'):
            rows=logs(True);rows[-1][mode]={'order':5,'send':'0x5678','result':1,'phase':'entry','count':25}[mode]
            with self.subTest(mode=mode),self.assertRaises(ValueError):validate_log(rows,fault=True,count=24)
    def test_missing_rank_and_peer_refusal_never_start_private_collective(self):
        r=types.SimpleNamespace(rank=0,group=types.SimpleNamespace(members=(0,1)))
        for exchange in (lambda x:[x],lambda x:[x,dict(x,rank=1,reason='refused')],
                lambda x:[x,dict(x,rank=1,sources='changed')]):
            r.exchange=exchange
            with self.assertRaisesRegex(ValueError,'ALL_RANK'):agree(r,dict(reason=None,sources='same'))
    def test_rank4_metadata_only_no_claim_of_device_validation(self):
        r=types.SimpleNamespace(rank=0,group=types.SimpleNamespace(members=(0,1,2,3)))
        r.exchange=lambda x:[dict(x,rank=n) for n in r.group.members]
        agree(r,dict(reason=None,sources='same'))


if __name__=='__main__':unittest.main()
