"""Counterexamples for the identity of a measured TP operation."""
from hashlib import sha256
from copy import deepcopy
import unittest
from tools.service_validation.tp_profile_review import correlation


class Correlation(unittest.TestCase):
    def test_cross_boot_and_stream(self):
        key=('service','owner',1,'name')
        site='layer'
        identity=dict(boot='fresh',pid=77,tp=[0,1],rank=0)
        opened=dict(active_key=dict(key=list(key)), evidence=dict(site=site))
        send=dict(device='npu:0',ptr=64128,dtype='torch.bfloat16',shape=[4,5])
        event=dict(step=1,send=send,reader=9,published=9)
        comm=dict(collective_stream_id=100,communication_group='actual')
        p=dict(**identity,**send,thread=7,attempt=1,stopped=True,returned=True,error=None,
               before=comm,after=comm,begin_ns=1,return_ns=2,synchronized_ns=3,generation=1,elements=20,
               measurement_only=True,actual_symbol_proven=False,
               operation=sha256(repr((key,site)).encode()).hexdigest())
        self.assertEqual(correlation(p,identity,opened,event),'actual')
        for k,v in [('operation','e'*64),('generation',2),('attempt',2),('boot','old'),('pid',78),
                    ('tp',[1,0]),('rank',1),('elements',21),('ptr',64129),('stopped',False),
                    ('returned',False),('return_ns',5),('thread',0),('error','partial'),
                    ('after',dict(comm,collective_stream_id=101))]:
            with self.subTest(k=k),self.assertRaises(ValueError):
                correlation(dict(p,**{k:v}),identity,opened,deepcopy(event))
