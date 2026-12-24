"""Four Worker CPU rehearsal of both paired entries, with actual binding/undo."""
import inspect
import os
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from dcatpfi_tools import service_dedicated_worker as worker
from fault_injection.b3 import service_head_replica as h
from tools.service_validation import paired_q4,paired_text
from test_service_replicas import group
from test_head_replica import Runner,batch
import test_text_execution as entry


class TestHeadExecution(entry.Entry):
    def configure(self,c,*,declared=False):
        if declared:
            os.environ.pop('DCAT_DEDICATED_TASK',None)
        else:
            self.enterContext(patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-dp-head'))
        self.enterContext(patch.object(h,'runner_signature',lambda r,**kw:inspect.signature(r.execute_model)))
        self.enterContext(patch('fault_injection.b3.service_qsa_input._digest',lambda m:m.sha))
        self.enterContext(patch.object(torch.npu,'mem_get_info',return_value=(4<<30,8<<30),create=True))
        c.runners=[]
        c.inv=[]
        for x in c.ids:
            r=Runner(group(x['tp'],x['rank']),x['replica']['engine'])
            x['runtime']=h.deployment(r)
            c.runners.append(r)
            with patch.dict(sys.modules,r.loaded):
                c.inv.append(h.Inventory(r,x))
                self.assertFalse(c.inv[-1].errors)
        self.before=[r.head.weight.clone() for r in c.runners]
        return h.NAMES

    def local(self,rank,method,stage,data):
        w=self.hosts[rank]
        groups=w._dcat_service_identity['replica']
        loaded=w.model_runner.loaded
        state=loaded['vllm.distributed.parallel_state']
        for k in ('world','dp','ep'):
            setattr(state,'get_'+k+'_group',lambda axis=k:group(groups[axis],rank))
        with patch.dict(sys.modules,loaded):
            return entry.wire(getattr(w,method)(stage,entry.wire(data)))

    def replace_target(self):
        self.case.runners[2].processor._get_logits=lambda x:None

    @torch.inference_mode()
    def drive(self,i,key,data):
        self.assertEqual(data['max_tokens'],4)
        e=self.answers%2
        for step in range(4):
            for r in self.case.runners[e*2:e*2+2]:
                b=batch(e,slots=(31,),sequence=key)
                b.num_computed_prefill_tokens_np=[3 if step else 0]
                b.num_scheduled_tokens=[1 if step else 3]
                if step:
                    b.query_start_loc_np=[0,1]
                    b.logits_indices=torch.tensor([0])
                    b.positions=torch.tensor([2+step])
                with patch.dict(sys.modules,r.loaded):
                    r.sample(torch.ones(1,512,dtype=torch.bfloat16),b)
        return 3

    def test_entries(self):
        for name in self.names:
            for program in ('dcat','dcatpfi-registry'):
                for r in self.case.runners:
                    r.processor.sentinel=name==h.NONFINITE_NAME
                result=paired_text.execute_entry(self,**self.variant(name),program=program)
                self.assertTrue(result['triggered'] and result['state_restored'] and result['both_groups_consumed'])
                self.assertEqual(result['changed_all_workers'],name!=h.VOCAB_NAME)
                self.assertEqual(result['order_demonstrated'],True if name==h.ORDER_NAME else None)
                self.assertFalse(result['kernel_overflow_proven'] or self.blocked or self.paused)
                self.assertTrue(all(torch.equal(v,r.head.weight) for v,r in zip(self.before,self.case.runners)))
            review=paired_q4.review(self.doc,**self.variant(name))
            self.assertFalse(review['qualification_granted'])
        self.assertEqual(self.calls.count('applied'),4*len(self.names))

    def test_tp1_refused(self):
        with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-2x1'):
            with self.assertRaisesRegex(ValueError,'HEAD_GATHER_TOPOLOGY'):
                worker.scope()

    def test_tampered_owner_recovery(self):
        name=h.VOCAB_NAME
        obj=self.variant(name)
        paired_text.execute_entry(self,**obj,program='dcat')
        label='dcat-'+obj['public'].split('.')[-1]
        close=self.files[label+'-clean']['evidence']['applied']
        owner=next(w for w in close if w['final']['physical_recovery'])
        owner['final']['physical_recovery'][0]['bytes']+=2
        with self.assertRaisesRegex(ValueError,'HEAD_UNDO_BYTES'):
            paired_q4.cycle(self.doc,self.doc('startup'),self.doc('permit-scope'),variant=name,
                            public=obj['public'],program='dcat',owners=self.case.owners)
