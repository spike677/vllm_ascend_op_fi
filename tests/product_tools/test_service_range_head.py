"""CPU exercises use the normal binding and real PyTorch dispatch."""
from copy import deepcopy
from dataclasses import replace
import sys
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch
from fault_injection.b3.service_catalogue import CONTRACTS, RANGE_NAME, describe
from fault_injection.b3.service_matmul_head import Q4Range, RangeRead
from fault_injection.b3.service_matmul_call import reference
from fault_injection.b3.service_reduction_site import SITE, validate_group, local_partition
from fault_injection.b3.service_worker import Binding
from test_service_reduction_binding import Runner

SPEC=CONTRACTS[RANGE_NAME]


def read(x,w,valid,**kw):
    return RangeRead(x,w,member=0,valid=valid,gain=SPEC.gain,fmt=lambda t:2,
                     free=lambda:kw.get('space',4<<30))


class HeadRange(TestCase):
    def setUp(self):
        self.x=torch.ones(2,512,dtype=torch.bfloat16)
        self.w=torch.ones(8,512,dtype=torch.bfloat16)
        self.head=NS(weight=self.w,num_embeddings=8,org_vocab_size=8)

    def test_contract(self):
        self.assertEqual(describe(RANGE_NAME,'q4')['consumer'],'logits_processor._gather_logits')
        for x in (2,True,1.0):
            with self.assertRaisesRegex(ValueError,'SERVICE_INTENSITY' if type(x) is bool else 'SERVICE_RANGE_PARAMETER'):
                replace(SPEC,gain=x)

    @torch.inference_mode()
    def test_lifecycle(self):
        stamp=dict(service='isolated',owner='test',generation=1)
        members=[5,1]
        group=NS(rank_in_group=1,ranks=members)
        modules={'vllm.distributed.parallel_state':NS(get_tp_group=lambda:group),
                 'torch_npu':NS(get_npu_format=lambda t:2)}
        with patch.dict(sys.modules,modules),patch.object(
                torch,'npu',NS(mem_get_info=lambda:(4<<30,8<<30)),create=True):
            runner=Runner(members,1)
            x=self.x.clone()
            before=runner.head.weight.clone()
            base=runner.sample(x,runner.input_batch)
            binding=Binding(runner,runner.head,Q4Range,None,measure=True,role=SPEC.role)
            for phase in ('drained','applied'):
                binding.step(phase,dict(stamp,action='enable'),RANGE_NAME)
            self.assertTrue(torch.equal(runner.sample(x,runner.input_batch),base))
            runner.input_batch.num_scheduled_tokens=[1,4]
            runner.input_batch.query_start_loc_np=[0,1,5]
            runner.input_batch.positions=torch.tensor([0,2,3,4,5])
            runner.input_batch.logits_indices=torch.tensor([0,4])
            for _ in range(2):
                runner.sample(x,runner.input_batch)
            report=binding.snapshot()
            totals=report['cancellation']
            self.assertEqual(totals['partial_skips'],1)
            self.assertEqual(totals['received_rows'],4)
            self.assertEqual(totals['joined'],3)
            # Generic counters include the original gather on a skipped call.
            self.assertEqual(report['attempts']['consumed'],3)
            self.assertEqual(report['attempts']['hits'],2)
            self.assertEqual(report['attempts']['skips'],1)
            self.assertEqual(totals['operand_reads'],2)
            self.assertEqual(totals['zeros']+totals['finite_nonzero']+totals['nonfinite'],32)
            self.assertFalse(totals['accumulator_proven'] or totals['output_replaced'])
            proof=report['examples']['2']['read']
            self.assertTrue(proof['bits_verified'] and proof['operands_verified'])
            self.assertEqual(proof['local_sha256'],proof['received_sha256'])
            self.assertEqual(proof['start'],8)
            for phase in ('drained','applied'):
                end=binding.step(phase,dict(stamp,action='disable'),RANGE_NAME)
            self.assertTrue(end['idle_audit'] and torch.equal(before,runner.head.weight))
            self.assertTrue(torch.equal(x,self.x))
            self.assertTrue(torch.equal(runner.sample(x,runner.input_batch),base))

    @torch.inference_mode()
    def test_reader_disagrees(self):
        event=read(self.x,self.w,(0,1))
        with event:
            original=torch.nn.functional.linear(self.x,self.w)
        def altered(value):
            out=value.clone()
            out[0,0]=42
            return out
        joined=event.gather(altered,original)
        with self.assertRaisesRegex(ValueError,'RECEIVED_BITS'):
            event.review(joined,self.head,sample=False)

    @torch.inference_mode()
    def test_refusal_keeps_collective(self):
        for opts in ('partial','bias','budget','foreign'):
            with self.subTest(opts):
                event=read(self.x,self.w,(0,) if opts=='partial' else (0,1),
                           space=1024 if opts=='budget' else 4<<30)
                bias=torch.ones(8,dtype=self.x.dtype) if opts=='bias' else None
                with event:
                    value=torch.nn.functional.linear(self.x,self.w.clone() if opts=='foreign' else self.w,bias)
                self.assertTrue(torch.equal(value,torch.nn.functional.linear(self.x,self.w,bias)))
                joined=event.gather(lambda v:v.clone(),value)
                self.assertEqual(event.gathers,1)
                with self.assertRaisesRegex(ValueError,'RANGE_'):
                    event.review(joined,self.head,sample=False)

    @torch.inference_mode()
    def test_tiled_sliced_head(self):
        w=torch.ones(11,512,dtype=self.x.dtype)[2:10]
        event=read(self.x,w,(0,1),space=8200)
        with event:
            y=torch.nn.functional.linear(self.x,w)
        head=NS(weight=w,num_embeddings=8,org_vocab_size=8,tp_size=1)
        facts=event.review(event.gather(lambda out:out,y),head,sample=False)
        self.assertGreater(facts['tiles'],1)
        self.assertTrue(facts['bits_verified'] and facts['operands_verified'])
        self.assertTrue(bool((w==1).all()))

    def test_group(self):
        for ids in ((0,1),(7,4,2,1,3,5,6,0)):
            sites=[]
            for member in range(len(ids)):
                head=Runner(ids,member).head
                sites.append(dict(site=SITE,method='Q4Range',role=SPEC.role.key,
                    ownership=dict(partition=local_partition(head,ids,member)),
                    operands=Q4Range.operands(head),dispatch=dict(group=list(ids),hidden=512,
                    consumer=SPEC.role.reader('q4'),mode='STANDARD',storage_format=2,
                    gather='all_gather',weight_backing=8192,operator='aten.linear.default',
                    pattern='half',exponent=reference(512,1).exponent)))
            validate_group(sites,ids,SPEC)
            for site in sites:
                site['dispatch']['weight_backing']=513<<20
            validate_group(sites,ids,SPEC)
            for key,v in [('exponent',58),('operator','aten.mm.default'),('weight_backing',8191)]:
                altered=deepcopy(sites)
                for site in altered:
                    site['dispatch'][key]=v
                with self.assertRaisesRegex(ValueError,'RANGE_HEAD_SITE'):
                    validate_group(altered,ids,SPEC)
            with self.assertRaisesRegex(ValueError,'GROUP_SIZE'):
                validate_group(sites[:-1],ids,SPEC)
