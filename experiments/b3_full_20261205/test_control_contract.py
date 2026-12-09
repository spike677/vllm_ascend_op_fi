import copy
import types
import unittest
from fault_injection.b3.control_contract import validate
from fault_injection.b3.group import Group
from fault_injection.b3.recipes import recipe
from demoncat.runtime.vllm_ascend.worker_extension.b3_extension import B3Extension


class Worker(B3Extension):
    def __init__(self):
        self.writes=0
        self.r=types.SimpleNamespace(mode='daily',rank=8,group=Group((8,10),0),boot_id='current',quarantined=False,
            recipe_sha256=None,audit=lambda:dict(owner=None,recovery_required=False))
        def enable(name,owner,generation,*,target_filter=None):self.writes+=1;return dict(owner=owner,generation=generation)
        self.r.enable=enable
    def _b3_runtime(self):return self.r


class ContractTests(unittest.TestCase):
    def contract(self):
        digest=recipe('b3.row18.norm_output')[1]
        return dict(call_id='1'*32,mode='daily',recipe_sha256=digest,members=[8,10],boot_ids={'8':'current','10':'other'})

    def test_changed_boot_mode_recipe_group_refused_before_write(self):
        worker=Worker();valid=self.contract()
        for key,value in (('boot_ids',{'8':'old','10':'other'}),('mode','acceptance'),('recipe_sha256','0'*64),
                          ('members',[0,1]),('call_id','bad')):
            bad=copy.deepcopy(valid);bad[key]=value
            result=worker.demoncat_b3('enable',dict(name='b3.row18.norm_output',owner='one',generation=1,contract=bad))
            self.assertFalse(result['ok']);self.assertEqual(worker.writes,0)
        result=worker.demoncat_b3('enable',dict(name='b3.row18.norm_output',owner='one',generation=1,contract=valid))
        self.assertTrue(result['ok']);self.assertEqual(worker.writes,1)
        self.assertEqual(result['contract']['boot_id'],'current')

    def test_missing_contract_and_unexpected_fields_are_not_legacy_aliases(self):
        worker=Worker()
        with self.assertRaisesRegex(ValueError,'FIELDS'):validate(worker.r,None,digest='0'*64)
        result=worker.demoncat_b3('enable',dict(name='b3.row18.norm_output',owner='one',generation=1,
            contract=self.contract(),factor=10))
        self.assertFalse(result['ok']);self.assertEqual(worker.writes,0)
