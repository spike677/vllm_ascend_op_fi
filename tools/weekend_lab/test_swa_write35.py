"""Controlled examples for a joint 512-wide SWA cache."""
from types import SimpleNamespace as Obj
import unittest

import torch

from fault_injection.b3.primitives import key_quant
from fault_injection.b3.service_swa_write import JointWrite


class Joint(unittest.TestCase):
    def setUp(self):
        self.pool=torch.full((5,2,128,1,512),-19,dtype=torch.bfloat16)
        self.cache=self.pool[:,1]
        self.old={}
        self.mode='misdirect_k'

    def step(self,pos,*,fresh=False,seq='a',prompt=1,drop=False):
        page=2+pos//128
        coords=[[page,pos%128]]
        state=dict(info=([Obj(sequence=seq,start=0,stop=1)],),shape=1,coords=coords,
                   proof=dict(lengths=[pos+1],live=[(pos//128,[page])],left=127))
        source=(torch.arange(512).reshape(1,-1)%11-pos).to(torch.bfloat16)
        idx=torch.tensor(coords)
        rule=Obj(mode=self.mode,gain=16 if self.mode=='key_post_int4' else 1)
        change=JointWrite(rule,self.cache,idx,source,state,[prompt],self.old,{seq} if fresh else set())
        change.seed()
        if not drop:
            self.cache[change.indices[:,0],change.indices[:,1],0]=change.payload
        self.assertEqual(idx.tolist(),coords)
        sample=change.joined(True)
        self.assertTrue((self.pool[:,0]==-19).all())
        self.old=change.records
        return change,sample

    def test_adjacent_read(self):
        self.step(4)
        current,edges=self.step(5)
        self.assertEqual(current.indices[0].tolist(),[2,4])
        self.assertFalse(edges)
        after,edges=self.step(6)
        self.assertEqual(after.counts['read_misdirected'],1)
        self.assertEqual(edges[0]['destination']['written'],edges[0]['normal'])
        self.assertEqual(edges[0]['destination']['normal'],edges[0]['written'])

    def test_rotate_suffix_only(self):
        self.mode='key_post_int4'
        self.step(4)
        after,edges=self.step(5)
        self.assertEqual(after.counts['read_quantized'],1)
        self.assertEqual(edges[0]['written'],edges[0]['reference'])
        self.assertEqual(edges[0]['prefix'],edges[0]['saved_prefix'])

    def test_owner_boundary_and_overwrite(self):
        self.step(4)
        self.assertFalse(self.step(5,seq='b')[0].seeds)
        self.assertFalse(self.step(6,seq='b',fresh=True)[0].seeds)
        self.step(126)
        self.assertFalse(self.step(127)[0].seeds)
        self.assertFalse(self.step(128)[0].seeds)
        self.assertFalse(self.step(129,prompt=130)[0].records)
        self.step(5)
        self.step(6)
        self.cache[2,5].zero_()
        with self.assertRaisesRegex(ValueError,'TEXT_JOINT_CHANGED'):
            self.step(7)

    def test_silent_discard(self):
        self.step(4)
        with self.assertRaisesRegex(ValueError,'TEXT_JOINT_CHANGED'):
            self.step(5,drop=True)

    def test_joint_value_effect_with_fixed_scores(self):
        # Query is orthogonal to the changed coordinates, with unequal scores.
        data=torch.zeros(2,512,dtype=torch.bfloat16)
        data[0,0]=1
        data[0,448]=16
        q=torch.zeros(512)
        q[0]=1
        altered=data.clone()
        altered[:,448:]=key_quant(data[:,None,448:],granularity='token',format='integer',gain=16)[0][:,0]
        scores=lambda x:torch.softmax(x.float()@q,dim=0)
        normal=scores(data)@data.float()
        self.assertTrue(torch.equal(scores(data),scores(altered)))
        self.assertTrue(torch.equal(normal,scores(altered)@data.float()))
        self.assertFalse(torch.equal(normal,scores(altered)@altered.float()))
        # Swapping both KV rows can preserve attention when both are visible.
        self.assertTrue(torch.allclose(normal,scores(data.flip(0))@data.flip(0).float()))
