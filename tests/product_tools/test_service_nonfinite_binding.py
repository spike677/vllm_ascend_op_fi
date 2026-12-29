"""CPU integration for the installed projection-output proxy, including compact tails."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import threading
import unittest

import torch

from fault_injection.b3.quant_squeeze_v2 import SqueezeV2
from fault_injection.b3.service_catalogue import CONTRACTS, NONFINITE_NAME, describe
from fault_injection.b3.service_nonfinite_call import SharedRead
from fault_injection.b3.service_nonfinite_group import validate_group
from fault_injection.b3.service_nonfinite_head import Q4Nonfinite
from fault_injection.b3.service_nonfinite_rows import terminal_rows
from fault_injection.b3.service_nonfinite_shared import V41Nonfinite
from fault_injection.b3.service_reduction_site import SITE, local_partition
from fault_injection.b3.service_worker import Binding
from test_service_reduction_binding import Runner

SPEC = CONTRACTS[NONFINITE_NAME]


def frame():
    return (dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=('y','x'),
                 token_row_ranges={'y':[0,6],'x':[6,9]}), {'x':3,'y':6})


def replay(*rows):
    return NS(sequence_parallel=False, num_padded_rows=None, num_actual_rows=len(rows)-1,
              rows=torch.tensor(rows))


class TailMapping(unittest.TestCase):
    def test_compaction_and_padding(self):
        self.assertEqual(terminal_rows(frame(), None, 10), ((5,8),(5,8),9))
        self.assertEqual(terminal_rows(frame(), replay(4,5,7,8,8), 5), ((1,3),(5,8),4))
        self.assertEqual(terminal_rows(frame(), replay(5,8,-1), 3), ((0,1),(5,8),2))

    def test_wrong_requests(self):
        for rows in ((5,7,0), (4,6,7,8,0), (8,5,0), (3,5,7,8,0), (4,5,5,7,8,0)):
            with self.assertRaisesRegex(ValueError, 'NONFINITE_REPLAY'):
                terminal_rows(frame(), replay(*rows), len(rows))
        with self.assertRaisesRegex(ValueError, 'MISSING_REPLAY'):
            terminal_rows(frame(), None, 7)

    def test_exclude_unknown_layout(self):
        for key, value in [('sequence_parallel',True),('num_padded_rows',4),
                           ('num_actual_rows',6),('rows',torch.ones(5))]:
            mapping = replay(4,5,7,8,0)
            setattr(mapping, key, value)
            with self.assertRaisesRegex(ValueError,'REPLAY_METADATA'):
                terminal_rows(frame(), mapping, 5)


class HeadBinding(unittest.TestCase):
    def test_contract(self):
        for v in (0, 2, True, 1.):
            with self.assertRaises(ValueError):
                replace(SPEC,gain=v)
        self.assertEqual(describe(NONFINITE_NAME,'q4')['consumer'],'logits_processor._gather_logits')
        self.assertEqual(describe(NONFINITE_NAME,'v41')['consumer'],'torch._foreach_add')

    def test_tp_continuity(self):
        for members in ([5,2], [2,0,7,3,5,1,4,6]):
            sites = []
            for member in range(len(members)):
                runner = Runner(members, member)
                head = runner.head
                group = NS(rank_in_group=member,ranks=members)
                with patch.dict(sys.modules,{'vllm.distributed.parallel_state':NS(get_tp_group=lambda:group)}):
                    part = local_partition(head,members,member)
                    sites.append(dict(role=SPEC.role.key,site=SITE,method='Q4Nonfinite',
                            ownership=dict(partition=part),operands=Q4Nonfinite.operands(head),
                            dispatch=dict(group=members,columns=1,feature=0,hidden=512,
                                          gather='all_gather',mode='STANDARD',storage_format=2,
                                          consumer=SPEC.role.reader('q4'))))
                    stamp = dict(service='isolated',owner='cpu',generation=1)
                    binding = Binding(runner,head,Q4Nonfinite,None,measure=True,role=SPEC.role)
                    x = torch.ones(2,512,dtype=torch.bfloat16)
                    before = runner.sample(x,runner.input_batch)
                    for phase in ('drained','applied'):
                        binding.step(phase,dict(stamp,action='enable'),NONFINITE_NAME)
                    for _ in range(2):
                        out = runner.sample(x,runner.input_batch)
                        self.assertEqual((out!=before).sum().item(),1)
                        self.assertTrue(torch.isposinf(out[0,member*8]))
                    self.assertEqual(binding.snapshot()['nonfinite']['received_rows'],2)
                    for phase in ('drained','applied'):
                        end = binding.step(phase,dict(stamp,action='disable'),NONFINITE_NAME)
                    self.assertTrue(end['idle_audit'])
                    self.assertTrue(torch.equal(before,runner.sample(x,runner.input_batch)))
            validate_group(sites,members,SPEC)
            sites[-1]['dispatch']['feature'] = 1
            with self.assertRaises(ValueError):
                validate_group(sites,members,SPEC)

class SharedConsumer(unittest.TestCase):
    def step(self, layout='TENSOR_PARALLEL', member=0, *, clone=False, preexisting=False, other=False, alternate=False, wrong=False, scaled=False, tail=None):
        live = SqueezeV2.__new__(SqueezeV2)
        mod = NS(weight=torch.ones(3,4,dtype=torch.int8),weight_scale=torch.ones(4))
        live._init_schedule(None,mod,None,SPEC,True)
        live.bound = lambda: True
        live.frame = frame()
        live.replay = replay(4,5,7,8,8)
        live.layout,live.member,live.members = layout,member,(2,5)
        live.thread = threading.get_ident()
        live.changed = live.joins = 0
        c = SharedRead(live)
        self.live = live
        source = torch.arange(20,dtype=torch.bfloat16).reshape(5,4)
        if preexisting:
            source[3,0] = float('inf')
        self.reference = source.clone()
        self.count = 0
        live.ctl = NS()
        live.origins, live.site = {}, 'terminal'
        live.alt = None
        live.domain = (None,None,None,None,3,None,4)
        owner = NS()
        replay_ctl = NS()
        replay_mod = NS(weight=mod.weight.clone(),weight_scale=mod.weight_scale.clone())
        ctx = NS(moe_layer_index=1, all_moe_layers=['source'], no_compile_layers={'source':owner})
        if alternate:
            live.alt = ('alias',NS(down_proj=replay_mod),owner,replay_ctl)
            if not wrong:
                mod = replay_mod
        def project(controller):
            t = source
            if layout!='TENSOR_PARALLEL':
                t = torch.cat([t,t.new_zeros(1,4)])[member*3:(member+1)*3]
            codes = torch.ones(len(t),3,dtype=torch.int8)
            out = c.qmm(lambda *a,**kw:t, codes, mod.weight, mod.weight_scale,
                        pertoken_scale=torch.ones(len(t)),bias=None)
            if layout=='TENSOR_PARALLEL':
                return out
            return source
        def add(x,y):
            self.count+=1
            return torch._foreach_add(x,y)
        def forward():
            with patch.dict(sys.modules,{'vllm.forward_context':NS(get_forward_context=lambda:ctx)}):
                y = c.shared(project.__get__(replay_ctl if alternate else live.ctl))
            y = c.reduce(lambda a:a.clone() if clone else a,y)
            if scaled:
                y[1,0] *= 2
                self.reference[1,0] *= 2
            if other:
                y = y.clone()
            if tail:
                live.reader = tail
                live.experts = NS(_plain_tail_add=True, _megamoe_shared_expert_fused=False,
                                  _explicit_muls_add=tail=='torch.ops.vllm.muls_add')
                def once(left, right, *, defer_add_input):
                    self.count += 1
                    self.assertIsNone(defer_add_input)
                    return left + right
                return c.tail(once, y, torch.ones_like(y), defer_add_input=None)
            return c.add(add,[y],[torch.ones_like(y)])[0]
        result = c.experts(forward)
        self.assertEqual(self.count,1)
        self.assertIsNone(live.pending)
        self.assertTrue(torch.equal(source,self.reference))
        return result

    def test_direct_and_scaled_tail_preserve_native_read(self):
        for name in ('Tensor.__add__', 'torch.ops.vllm.muls_add'):
            result = self.step(tail=name, clone=True)
            self.assertTrue(torch.isposinf(result[[1,3],0]).all())
            self.assertEqual(self.live.joins, 1)
            self.step(tail=name, other=True)
            self.assertEqual(self.live.joins, 0)

    def test_replay_producer(self):
        self.step(alternate=True)
        self.assertEqual(self.live.joins,1)
        self.assertEqual(set(self.live.origins),{'alias/compact'})
        self.step(alternate=True,wrong=True)
        self.assertEqual(self.live.first_failure,'NONFINITE_SHARED_SOURCE')
        self.assertEqual(self.live.joins,0)
        self.step(scaled=True)
        self.assertEqual(self.live.first_failure,'NONFINITE_POST_REDUCTION_SCALE')
        self.assertEqual(self.live.joins,0)

    def test_qmm_to_sum(self):
        for mode in ('TENSOR_PARALLEL','SHARED_EXPERT_DATA_PARALLEL_ONLY'):
            for member in (0,1):
                result = self.step(mode,member)
                expected = self.reference+1
                expected[[1,3],0] = float('inf')
                self.assertTrue(torch.equal(expected,result))
                self.assertEqual(self.live.changed,2)
                self.assertEqual(self.live.stats.counts['consumed'],1)
                proof = self.live.examples['2-multi']['read']
                self.assertEqual(proof['logical'],[5,8])
                self.assertEqual(proof['valid'],[1,3])
                self.assertTrue(proof['output_inf'])
                if mode!='TENSOR_PARALLEL':
                    self.assertEqual(proof['local'],[1] if member==0 else [0])

    def test_new_reduction_storage(self):
        self.step(clone=True)
        self.assertEqual(self.live.changed,2)
        self.assertFalse(self.live.examples['2-multi']['read']['same_address'])

    def test_missing_link_and_preexisting(self):
        for negative in (dict(other=True),dict(preexisting=True)):
            result = self.step(**negative)
            self.assertTrue(torch.equal(result,self.reference+1))
            self.assertEqual(self.live.stats.counts['failed'],1)
            self.assertEqual(self.live.stats.counts['hits'],0)

class TerminalBinding(unittest.TestCase):
    def test_group_and_restore(self):
        members = [7,2,8,4,1,5,0,3]
        layout = 'SHARED_EXPERT_DATA_PARALLEL_ONLY'
        down = NS(weight=torch.ones((3,4),dtype=torch.int8), weight_scale=torch.ones(4))
        targets = []
        for member in range(8):
            operands = V41Nonfinite.operands(down)
            targets.append(dict(site='language_model.model.layers.39.mlp.shared_experts.down_proj',
                       method='V41Nonfinite',role=SPEC.role.key,
                       ownership=dict(layout=layout,member=member,members=members),
                       dispatch=dict(layout=layout,path='A8_INT_FUSED',layer=39,depth=40,
                                     intermediate=3,hidden=4,columns=1,consumer='torch._foreach_add'),
                       operands=operands,replica=operands))
        validate_group(targets,members,SPEC)
        targets[-1]['operands']['weight']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'SHARED_WEIGHT|REPLICA'):
            validate_group(targets,members,SPEC)
        with self.assertRaisesRegex(ValueError,'MEMBERS'):
            validate_group(targets[:-1],members,SPEC)

        ctl = NS(moe_config=NS(tp_group=NS(rank_in_group=0,ranks=members)),forward=lambda:None,
                 parallel_mode=lambda:NS(name=layout),_select_mlp_path=lambda:NS(name='A8_INT_FUSED'))
        run = NS(forward=lambda:None,_maybe_reduce_shared_expert_output=lambda x:x)
        runner = NS(execute_model=lambda:None,_prepare_inputs=lambda:None)
        ops = NS(npu_quant_matmul=lambda:None)
        domain = ('site',NS(down_proj=down),run,ctl,3,None,4)
        before = [o.__dict__.copy() for o in (ctl,run,runner,ops)]
        add = torch._foreach_add
        with patch('fault_injection.b3.service_nonfinite_shared.terminal',return_value=domain):
            binding=Binding(runner,down,V41Nonfinite,ops,measure=True,role=SPEC.role)
            for action in ('enable','disable'):
                for phase in ('drained','applied'):
                    end=binding.step(phase,dict(service='A',owner='cpu',generation=1,action=action),
                                     NONFINITE_NAME)
                if action=='enable':
                    self.assertIsNot(add,torch._foreach_add)
                    x = torch.ones(1)
                    self.assertEqual(torch._foreach_add([x],[x])[0].item(),2)
        self.assertTrue(end['idle_audit'])
        self.assertIs(add,torch._foreach_add)
        for obj, state in zip((ctl,run,runner,ops),before):
            self.assertEqual(obj.__dict__,state)
