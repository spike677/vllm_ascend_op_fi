import copy
import sys
import types
import unittest

import torch

from fault_injection.b3.collective_contract_observer import CollectiveObserver
from fault_injection.b3.collective_contract_join import review_pages
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.vision import quant2


def distributed(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
    tensor.mul_(2)


class Communicator:
    def __init__(self, group): self.device_group = group
    def all_reduce(self, input_):
        distributed(input_, group=self.device_group)
        return input_


class Group:
    ranks = [0,1]
    unique_name = 'tp:0'
    use_custom_op_call = False
    def __init__(self):
        self.device_group = object(); self.device_communicator = Communicator(self.device_group)
    def all_reduce(self, input_):
        if self.use_custom_op_call:
            return torch.ops.vllm.all_reduce(input_,group_name=self.unique_name)
        return self.device_communicator.all_reduce(input_)


def setup(fault=False, mutate=False):
    group = Group(); original = group.all_reduce
    def wrapper(value):
        result = original(quant2(value,1) if fault else value)
        if mutate: value.add_(1)
        return result
    group.all_reduce = wrapper
    runner = types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['p'],req_id_to_index={'p':0}))
    observer = CollectiveObserver(torch.nn.Module(),runner,rank=0)
    observer.configure(group,wrapper,original,group.device_communicator.all_reduce,distributed,fault)
    return group,observer


def pages(o): return [o.page(0,256)]


class CollectiveObserverTests(unittest.TestCase):
    def exercise(self,fault=False,mutate=False):
        group,o = setup(fault,mutate);value=torch.arange(24,dtype=torch.bfloat16).reshape(3,8)-12;before=value.clone()
        with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':3}),),{}):
            result=group.all_reduce(value)
        return o,value,before,result

    def test_real_chain_reference_and_private_caller_preserved(self):
        for fault in (False,True):
            o,value,before,result=self.exercise(fault)
            self.assertEqual(o.errors,[])
            proof=review_pages(pages(o),fault)
            self.assertEqual(len(proof['calls']),1)
            self.assertTrue(torch.equal(result,(quant2(before,1) if fault else before)*2))
            if fault:self.assertTrue(torch.equal(value,before))
            self.assertIsNone(sys.getprofile())

    def test_baseline_local_unchanged_is_not_a_cross_rank_invariant(self):
        o,*_=self.exercise(False);original=review_pages(pages(o),False)
        modified=copy.deepcopy(pages(o))
        for event in modified[0]['events']:
            if event['kind']=='collective_end':event['caller_unchanged']=not event['caller_unchanged']
        modified[0]['sha256']=fingerprint({k:v for k,v in modified[0].items() if k!='sha256'})
        peer=review_pages(modified,False)
        self.assertEqual(original['frame_sha256'],peer['frame_sha256'])
        self.assertNotEqual(original['sha256'],peer['sha256'])
        o,*_=self.exercise(True);modified=copy.deepcopy(pages(o))
        for event in modified[0]['events']:
            if event['kind']=='collective_end':event['caller_unchanged']=False
        modified[0]['sha256']=fingerprint({k:v for k,v in modified[0].items() if k!='sha256'})
        with self.assertRaisesRegex(ValueError,'CALLER_NOT_RESTORED'):review_pages(modified,True)

    def test_caller_mutation_is_not_hidden(self):
        o,*_=self.exercise(True,True)
        self.assertTrue(any('CALLER_MUTATED' in x for x in o.errors))
        with self.assertRaises(ValueError):review_pages(pages(o),True)

    def test_missing_distributed_consumer_and_changed_group_refused(self):
        o,*_=self.exercise(True)
        for mode in ('missing','group'):
            modified=copy.deepcopy(pages(o))
            events=modified[0]['events']
            if mode=='missing':
                for e in events:
                    if e.get('method')=='distributed':e['method']='metadata_only'
            else:
                for e in events:
                    if e['kind']=='collective_begin':e['members']=[0,0]
            modified[0]['sha256']=fingerprint({k:v for k,v in modified[0].items() if k!='sha256'})
            with self.assertRaises(ValueError):review_pages(modified,True)

    def test_foreign_profiler_is_preserved_and_capture_refused(self):
        group,o=setup(); callback=lambda *args:None
        sys.setprofile(callback)
        try:
            with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':3}),),{}):
                group.all_reduce(torch.ones((3,8),dtype=torch.bfloat16))
            self.assertIs(sys.getprofile(),callback)
        finally:sys.setprofile(None)
        self.assertIn('COLLECTIVE_FOREIGN_PROFILER',o.errors)

    def test_custom_op_actual_group_options_and_deep_consumer(self):
        self.custom_case(False)

    def test_nested_custom_op_still_proves_exact_registered_function(self):
        self.custom_case(True)

    def custom_case(self,nested):
        group,o=setup(True);group.use_custom_op_call=True
        lib=torch.library.Library('vllm','FRAGMENT')
        try:
            lib.define('all_reduce(Tensor tensor, str group_name) -> Tensor')
            def implementation(tensor,group_name):
                self.assertEqual(group_name,group.unique_name)
                return group.device_communicator.all_reduce(tensor)
            lib.impl('all_reduce',implementation,'CPU')
            o.calls.codes[implementation.__code__] = 'custom'
            lib.define('collective_outer(Tensor x) -> Tensor')
            lib.impl('collective_outer',lambda x:group.all_reduce(x),'CPU')
            with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':3}),),{}):
                value=torch.arange(24,dtype=torch.bfloat16).reshape(3,8)
                (torch.ops.vllm.collective_outer if nested else group.all_reduce)(value)
        finally:lib._destroy()
        self.assertEqual(o.errors,[])
        proof=review_pages(pages(o),True)
        self.assertTrue(proof['calls'][0]['custom_op'])
        modified=copy.deepcopy(pages(o))
        for e in modified[0]['events']:
            if e.get('method')=='custom':e['method']='unobserved'
        modified[0]['sha256']=fingerprint({k:v for k,v in modified[0].items() if k!='sha256'})
        with self.assertRaisesRegex(ValueError,'REAL_CHAIN_INCOMPLETE'):review_pages(modified,True)


if __name__=='__main__':unittest.main()
