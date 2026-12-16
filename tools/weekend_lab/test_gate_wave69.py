import unittest
from service_trial21 import gate_wave


def make_wave(active=1, calls=1, tp=2):
    rows=[calls if r<active else 0 for r in range(tp)]
    return {r:dict(role='shared_gate',mode='gate_precision',gain=1,path='A8_INT_FUSED',
                   reader='npu_dequant_swiglu_quant',tp=tp,member=r,readers=x,
                   layout='SHARED_EXPERT_DATA_PARALLEL_ONLY',membership_sha256='a'*64,
                   missing=0,first_failure=None,rejected=0,skipped={'EMPTY_SHARD':calls-x},
                   gate=dict(expected=list(rows),valid=x,changed=x,parts=x,empty=calls-x),
                   attempts=dict(attempts=calls,consumed=calls,hits=x,skips=calls-x,failed=0))
            for r,x in enumerate(rows)}


class ShardEvidence(unittest.TestCase):
    def test_shard_witness_and_reader_corruption(self):
        from gate_review69 import samples
        from test_gate_call69 import prepared
        import torch
        from copy import deepcopy
        p,s=prepared()
        p.live.hidden=2048
        s.hidden_states=torch.ones(2,p.live.hidden,dtype=torch.bfloat16)
        def mlp(item,_):
            p.activation(lambda t:t[:,:2],item.gate_up)
            return torch.zeros(2,2048,dtype=torch.bfloat16)
        p.finish_shared(mlp,s,None)
        recipe=dict(consumer="npu_swiglu",role="shared_gate",mode="gate_precision",gain=1)
        self.assertEqual(samples(recipe,p.live.examples,0)['1-multi']['valid_rows'],2)
        for path,value in (('post_source','other'),('member',1),('offset',1),('changed_rows',0)):
            rows=deepcopy(p.live.examples)
            rows['1-multi']['detail']['metrics'][path]=value
            with self.assertRaises(ValueError):
                samples(recipe,rows,0)

    def test_valid_fraction_repeated_and_tp8(self):
        for tp in (2,8):
            group=tuple(range(tp))
            before=dict.fromkeys(group,{})
            for calls in (1,2):
                a=make_wave(tp-1,calls,tp)
                result=gate_wave(a,before,micro=True,members=group)
                self.assertTrue(result['verified'])
                self.assertEqual(result['by_rank'][tp-1]['hits'],0)
                self.assertEqual(result['by_rank'][tp-1]['empty'],1)
                self.assertEqual(result['by_rank'][0]['changed'],1)
                before=a

    def test_missing_or_padding_only(self):
        for a in (make_wave(0), {0:make_wave(1)[0]}):
            with self.assertRaises(ValueError):
                gate_wave(a,{0:{},1:{}},micro=True)

    def test_no_forged_padding_consumption(self):
        for k in ('expected','valid','changed','parts','empty','reader','member','hits','layout','clock'):
            a=make_wave()
            r=a[1]
            if k=='expected':
                r['gate']['expected'][0]+=1
            elif k in r['gate']:
                r['gate'][k]+=1
            elif k=='hits':
                r['attempts'][k]+=1
            elif k=='clock':
                r['membership_sha256']='e'*64
            else:
                r[k]=0
            with self.assertRaises(ValueError,msg=k):
                gate_wave(a,{0:{},1:{}},micro=True)

    def test_unchanged_is_not_proven(self):
        a=make_wave()
        r=a[0]
        r['gate']['changed']=0
        r['attempts'].update(hits=0,skips=1)
        r['skipped']={'NO_OPERAND_CHANGE':1}
        self.assertFalse(gate_wave(a,{0:{},1:{}},micro=True)['verified'])
