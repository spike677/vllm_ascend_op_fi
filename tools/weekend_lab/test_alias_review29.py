"""Offline evidence must account for each changed write at its next reader."""
import unittest

from alias_review29 import q4_wave,q4_samples
from service_trial21 import ALIAS_NAME,ALIAS_WHEEL,ROLE_WHEEL,reviewed_scope,catalogue


class AliasProof(unittest.TestCase):
    def test_scope(self):
        current={'sha256':ALIAS_WHEEL}
        self.assertNotIn(ALIAS_NAME,catalogue({'sha256':ROLE_WHEEL}))
        self.assertIn(ALIAS_NAME,catalogue(current))
        with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
            reviewed_scope({'sha256':'912108cced6dbde30d8d4b985383640b1ff0ebe1e365e31481efd6ee51e72e18'},
                           dict(operation='roles',model='q4'))
        for op in ('roles','roles-measure','roles-load'):
            self.assertEqual(reviewed_scope(current,dict(operation=op,model='q4')),{ALIAS_NAME})
            with self.assertRaises(ValueError):
                reviewed_scope(current,dict(operation=op,model='v41'))

    def test_counting(self):
        d=dict(writes=6,reads=4,changed=6,retired=0)
        x=dict(role='alias',reader='causal_conv1d_update',mode='alias_lost_update',readback=d,
               attempts=dict(attempts=3,consumed=3,hits=2,skips=1,failed=0),missing=0,first_failure=None,
               awaiting_read=2,readers=6,batches={'2-single':3},phases={'decode':3,'prefill_only':1},steps=4)
        self.assertEqual(q4_wave(x,{}),d)
        for change in (dict(readback=dict(d,retired=1)),dict(readback=dict(d,reads=0,retired=4)),
                       dict(awaiting_read=0),dict(first_failure='BAD'),dict(steps=3),dict(readers=8)):
            with self.assertRaises(ValueError):
                q4_wave(dict(x,**change),{})
        with self.assertRaises(ValueError):
            q4_wave(x,x)

    def test_counterexamples(self):
        a,b='a'*64,'b'*64
        r=dict(mode='alias_lost_update',consumer='causal_conv1d_update',gain=1)
        edge=dict(request_slot=7,slot=4,original=a,private=b,consumed=a,from_position=1,position=2)
        sample={'1-single':dict(step=2,output=a,reads=[edge])}
        self.assertEqual(q4_samples(r,sample),sample)
        for delta in (dict(slot=0),dict(position=3),dict(private=a),dict(consumed=b)):
            with self.assertRaises(ValueError):
                q4_samples(r,{'1-single':dict(step=2,output=b,reads=[dict(edge,**delta)])})

class AliasAuthority(unittest.TestCase):
    def setUp(self):
        from fault_injection.b3 import service_gdn as g
        from service_trial21 import GDN_CORE
        self.group={str(i):dict(role='alias',site=g.SITE,method='Q4Alias',
            witness=str(i+1)*64,dispatch=dict(reader='causal_conv1d_update',
                sources=dict(g.SOURCES),native=dict(sha256=g.LAUNCHER),
                kernel_width=4,local=[1024,1024,2048],core=dict(GDN_CORE)),
            replica=dict(conv=[233,3,4096],ssm=[233,16,128,128],
                         conv_dtype='torch.bfloat16',ssm_dtype='torch.float32'),
            ownership=dict(layout='gdn_qkv_columns',
                           columns=[[i*n,(i+1)*n] for n in (1024,1024,2048)]))
                    for i in (0,1)}

    def test_installed_sources(self):
        from service_trial21 import alias_check
        alias_check(self.group,False)

    def test_unreviewed_patch_on_every_rank(self):
        from service_trial21 import alias_check
        for x in self.group.values():
            x['dispatch']['sources'][x['dispatch']['core']['patch']]='0'*64
        with self.assertRaisesRegex(ValueError,'ALIAS_DISPATCH'):
            alias_check(self.group,False)

    def test_foreign_core_on_one_rank(self):
        from service_trial21 import alias_check
        self.group['1']['dispatch']['core']['core']='other'
        with self.assertRaisesRegex(ValueError,'ALIAS_DISPATCH'):
            alias_check(self.group,False)

    def test_missing_rank(self):
        from service_trial21 import alias_check
        with self.assertRaisesRegex(ValueError,'ALIAS_MODEL'):
            alias_check({'0':self.group['0']},False)
