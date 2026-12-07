import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.b3.rope import RopeMode
from fault_injection.b3.primitives import key_quant
from fault_injection.b3 import pre_rope_observer as mod
from fault_injection.b3.sampling_contract_observer import digest
import test_rope_contract_observer as fixture


class PreRopeObserverTests(unittest.TestCase):
    def run_case(self,baseline,corrupt=False):
        events=[];errors=[];site='layer.3.attn'
        o=NS(local=NS(depth=1,frame=1),handles=[],capture_error=errors.append)
        def append(event):event['sequence']=len(events);events.append(event)
        o.append=append
        r=NS(owner=None if baseline else 'owner',indices={site:0},pre_rope={},failure=None,
            counts=torch.zeros((1,3),dtype=torch.int64),recipe=dict(scale_source='pre',granularity='token',format='integer'))
        def writer(self,key,_site=site):
            if self.owner is not None:
                pair=self.pre_rope.pop(_site);pre=pair[1].reshape(3,1,2)
                if corrupt:pre=pre.clone()
                out,valid=key_quant(key.reshape(3,1,2),granularity='token',format='integer',pre_rope=pre)
                key=torch.where(valid,out,key.reshape(3,1,2))
            capture.writer_start(_site,key,11)
            return key
        r.kv_dispatchers=[(None,'writer',writer)]
        class Parent(torch.nn.Module):
            def __init__(self):
                super().__init__();self.rotary_emb=NS(cos_sin_cache=torch.randn(32,2,dtype=torch.bfloat16),mrope_section=[1,0,0],mrope_interleaved=True,rotary_dim=2)
                self.num_heads=2;self.num_kv_heads=1;self.head_dim=2;self.config=NS(rms_norm_eps=1e-5);self.attn_output_gate=True
            def actual(self,pos,x):
                result=fixture.OP(x,torch.ones(2,dtype=x.dtype),torch.ones(2,dtype=x.dtype),self.rotary_emb.cos_sin_cache[pos],2,1,2,1e-5,[1,0,0],True,2,has_gate=True)
                return writer(r,result[1])
            def forward(self,pos,x):
                if baseline:return self.actual(pos,x)
                with RopeMode(r,site,self,pos,pre=True):return self.actual(pos,x)
        parent=Parent();capture=mod.PreRopeCalls(o,r,{site:parent},baseline=baseline)
        capture.install_baseline_parents();fixture.CALLS.clear()
        x=torch.arange(36,dtype=torch.bfloat16).reshape(3,12);before=digest(x)
        with patch.object(mod,'FUSED',str(fixture.OP._schema)):
            try:
                sys.setprofile(capture.profile)
                result=parent(torch.tensor([3,4,5]).expand(3,-1),x)
            finally:
                sys.setprofile(None)
                for h in o.handles:h.remove()
        capture.close_frame()
        self.assertEqual(digest(x),before);self.assertEqual(len(fixture.CALLS),2)
        self.assertFalse(parent._forward_hooks);self.assertFalse(parent._forward_pre_hooks)
        return events,errors,result,capture

    def test_baseline_private_recompute_and_fault_observe_existing_recompute(self):
        for baseline in (True,False):
            events,errors,result,capture=self.run_case(baseline)
            self.assertEqual(errors,[])
            self.assertEqual([e['kind'] for e in events],['pre_rope_reference','pre_rope_writer'])
            self.assertEqual(events[1]['proof']['baseline'],baseline)
            self.assertEqual(events[1]['reference_sequence'],events[0]['sequence'])
            self.assertFalse(events[1]['proof']['real_cache_reader_proven'])
            self.assertFalse(capture.references);self.assertFalse(capture.pending)

    def test_foreign_reference_cannot_prove_writer(self):
        events,errors,_,_=self.run_case(False,corrupt=True)
        self.assertTrue(any('QUANT_INPUT_JOIN' in e for e in errors),errors)
        self.assertFalse(any(e['kind']=='pre_rope_writer' for e in events))
