import copy
from pathlib import Path
import tempfile
import unittest

from tools.service_validation.collective_routes import classify, reviewed


class CollectiveRoute(unittest.TestCase):
    def setUp(self):
        self.members = [11,4,23,20,18,25,2,14]
        self.shape = [3,64]
        self.bf16 = dict(op='SUM', dtype='torch.bfloat16', group=self.members,
                         shape=self.shape, original=True)
        self.int8 = [dict(self.bf16, shape=[64], op='MAX', dtype='torch.float32', original=False),
                     dict(self.bf16, dtype='torch.int8', original=False)]

    def test_one_route_per_call(self):
        self.assertEqual(classify([self.bf16], self.members, self.shape, True), 'BF16_SUM_ARGUMENT')
        self.assertEqual(classify(self.int8, self.members, self.shape, False),
                         'FRAMEWORK_CHANNEL_MAX_INT8_SUM')
        for calls in (self.int8[:1], self.int8[1:], self.int8[::-1], self.int8+[self.bf16]):
            self.assertEqual(classify(calls,self.members,self.shape,False), 'UNRESOLVED')

    def test_not_tp_sum(self):
        for event in (dict(self.bf16,op='MAX'),dict(self.bf16,op='REDUCE_SCATTER'),
                      dict(self.bf16,dtype='torch.float16'),dict(self.bf16,original=False),
                      dict(self.bf16,shape=[2,96])):
            self.assertEqual(classify([event],self.members,self.shape,True),'UNRESOLVED')
        self.assertEqual(classify([self.bf16],self.members,self.shape,False),'UNRESOLVED')

    def test_wrong_group_and_nonparticipants(self):
        with self.assertRaisesRegex(ValueError,'MEMBERS'):
            classify([self.bf16],[11,11],self.shape,True)
        with self.assertRaisesRegex(ValueError,'OPERAND'):
            classify([self.bf16],self.members,[0,64],True)
        for members in (self.members[:-1], sorted(self.members)):
            calls=copy.deepcopy(self.int8)
            calls[1]['group']=members
            with self.assertRaisesRegex(ValueError,'GROUP'):
                classify(calls,self.members,self.shape,False)

    def test_reject_drift_before_parsing(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'source.py'
            p.write_bytes(b'not valid Python!')
            with self.assertRaisesRegex(ValueError,'UNREVIEWED_STACK_SOURCE'):
                reviewed(p.parent, {p.name:'0'*64}, p.name)
