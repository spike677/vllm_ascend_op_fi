"""Compare genuine route receipts with independently reconstructed local int8 slots."""
from copy import deepcopy
from types import SimpleNamespace as Box
from unittest import TestCase
from unittest.mock import patch
import json
import os

import torch

from dcatpfi_tools.service_ep_inputs import Session
from dcatpfi_tools.service_ep_temporary import LayerSession
from dcatpfi_tools.service_projection_measurement import PROFILE, MODES, select, install_session
from dcatpfi_tools.service_routed_measurement import RoutedSamples, picks
from fault_injection.b3.service_catalogue import CONTRACTS
from test_v1_routed_packets import RoutedInput, Span, operands, spec
from tools.service_validation.routed_numeric import candidate, validated


def consume(site, packet):
    gate = packet.out
    m = site.module
    down = torch.zeros_like(gate.hidden_states)
    unit = gate.dynamic_scale.clone()
    common = dict(group_list=gate.group_list, group_list_type=1)
    packet.apply(lambda **kw: (down,unit), (), dict(x=gate.hidden_states,x_scale=gate.dynamic_scale,
        weight=[m.w13_weight], weight_scale=[m.w13_weight_scale], dequant_mode=0,
        weight_assist_matrix=[m.w13_scale_bias], **common), True, lambda:42)
    packet.apply(lambda **kw: [torch.zeros((6,4),dtype=torch.bfloat16)], (),
        dict(x=[down],weight=[m.w2_weight],bias=[m.w2_scale_bias], scale=[m.w2_weight_scale],
             per_token_scale=[unit],group_type=0,split_item=2,output_dtype=torch.bfloat16,**common),
        False, lambda:42)


class ActualSlots(TestCase):
    join = (1,0,0,'direct','experts0')

    def sample(self, mode, split=False, replay=False):
        site, proof, token, raw = operands()
        origins = [(0,i) for i in range(3)]
        if split:
            proof['spans'] = (Span('a',0,1),Span('b',2,3))
            token.hidden_states[1] = float('nan')
            raw.dynamic_scale[1] = float('nan')
            origins = [(0,0),None,(1,0)]
        packet = RoutedInput(spec(mode),site,proof,token,raw,42,set(),domain=(2,4,origins))
        monitor = RoutedSamples(spec(mode),5,replay=replay)
        monitor.observe(packet,token,raw,proof,origins,*self.join)
        self.assertIsNone(monitor.error)
        self.assertEqual(monitor.report()['samples'],[])
        consume(site,packet)
        monitor.received(packet,*self.join)
        self.assertIsNone(monitor.error)
        trace = dict(ids=token.topk_ids.tolist(),expanded=raw.combine_metadata.expanded_row_idx.tolist(),
                     reads=packet.events)
        link = dict(path='experts0',logical=0,physical=0,mapping='direct',width=4)
        predicted = {}
        for engine, start, counts in ([(0,0,[1]),(1,2,[1])] if split else [(0,0,[1,2])]):
            item = candidate(trace, {2,3}, engine,start,counts,link,1,mode,replay=replay)
            if item:
                predicted[(0,0,'direct',engine)] = item
        scope = monitor.report()
        validated(scope, predicted, ['experts0'],mode,5,replay=replay)
        return scope, predicted

    def test_fixed_scale_route_uses_physical_codes_and_logical_input(self):
        from dcatpfi_tools.service_projection_measurement import FIXED_MODES, FIXED
        for mode in FIXED_MODES:
            for split in (False,True):
                scope, _ = self.sample(mode,split)
                self.assertEqual(scope['schema'],FIXED)
                self.assertTrue(scope['samples'])
                for v in scope['samples']:
                    self.assertEqual(v['scale_changes'],0)
                    self.assertEqual(v['cpu_code_difference'],0)
                    self.assertIn('fixed',v)

    def test_replay_only_for_qwen_w13(self):
        from dcatpfi_tools.service_projection_measurement import ROUTE_FIXED
        task = 'q4-ep-stack'
        profile = dict(model='q4',protocol=task,operation='dedicated-visual',
                       measurement=ROUTE_FIXED,api_count=1)
        self.assertEqual([CONTRACTS[n].mode for n in select(profile,task,CONTRACTS)],
                         ['requant','floor_fixed'])
        for bad in ('v41-batched-routed','v41-batched-shared','q4-dp-queries'):
            with self.assertRaises(ValueError):
                select(dict(profile,protocol=bad),bad,CONTRACTS)
        with self.assertRaises(ValueError):
            RoutedSamples(spec('shared_int8'),1,replay=True)
        for mode in ('requant','floor_fixed'):
            for split in (False,True):
                scope,predicted = self.sample(mode,split,replay=True)
                self.assertEqual(scope['schema'],ROUTE_FIXED)
                self.assertEqual([p['fixed_replay']['packed_rows'] for p in scope['samples']],
                                 [[1],[1]] if split else [[1,2]])
                self.assertTrue(all(p['fixed_replay']['compared']=={} for p in scope['samples']))
                with self.assertRaisesRegex(ValueError,'ROUTE_SCOPE'):
                    validated(scope,predicted,['experts0'],mode,5)
                data = deepcopy(scope)
                data['samples'][0]['fixed_replay']['packed_rows'][0] += 1
                with self.assertRaisesRegex(ValueError,'ROUTE_SLOT'):
                    validated(data,predicted,['experts0'],mode,5,replay=True)

    def test_changed_decision_can_be_due_to_quotient_or_guard(self):
        from dcatpfi_tools.service_routed_measurement import compare_fixed
        s = torch.ones((1,1))
        a = torch.tensor([[2]],dtype=torch.int8)
        used = torch.tensor([[1]],dtype=torch.int8)
        # The quotient crosses a half boundary. The original code now passes the guard.
        for wrong_near,stage in ((False,'division'),(True,'guard')):
            x = torch.tensor([[1.49999988]])
            ratio = x if wrong_near else torch.tensor([[1.5]])
            mask, counts = compare_fixed('floor_fixed',1,x,s,a,used,ratio,
                                         a.float(),ratio.floor(),used)
            self.assertEqual(mask.tolist(),[[True]])
            self.assertEqual(counts[stage],1)
            self.assertEqual(counts['guard_changed'],int(not wrong_near))
            self.assertEqual(counts['unresolved'],0)

    def test_fixed_gain_replay_separates_arithmetic_stages(self):
        from dcatpfi_tools.service_routed_measurement import compare_fixed
        x = torch.tensor([[1.49999988, 1.25, 1.25, 1.5]]) / 256
        s = torch.ones((1,1))
        old = torch.zeros_like(x,dtype=torch.int8)
        used = torch.tensor([[2,2,2,1]],dtype=torch.int8)
        ratio = torch.tensor([[1.5,1.25,1.25,1.49]])
        values = torch.tensor([[2.,2.,1.,2.]])
        mask, counts = compare_fixed('requant',256,x,s,old,used,ratio,values,values,used)
        self.assertTrue(mask.all())
        self.assertEqual([counts[key] for key in ('division','rounding','conversion','mixed')],[1]*4)
        self.assertEqual(counts['guard'],0)
        self.assertEqual(counts['device_tie'],1)

    def test_rejects_wrong_gate_or_weight_profile_before_build(self):
        from tools.service_validation.build_dedicated import stage
        for other in (dict(),dict(shared_batched=True,model='v41',tokenizer_root='unused'),
                      dict(ep_stack=True,api_count=2),
                      dict(ep_stack=True,api_count=1,quant_fixed=True),
                      dict(ep_stack=True,api_count=1,stack_shared_only=True)):
            with self.assertRaisesRegex(ValueError,'ROUTE_FIXED_PROFILE'):
                stage(None,None,route_fixed=True,**other)

    def test_changed_code_missing_reproduction_keeps_slot_and_position(self):
        from dcatpfi_tools.service_routed_measurement import replay_routes
        from tools.service_validation.projection_numeric import check_route_fixed
        x = torch.tensor([[1.0,2.0],[3.,4.],[float('nan'),0]],dtype=torch.bfloat16)
        s = torch.tensor([2.,float('nan'),2.,2.])
        raw = torch.tensor([[2,2],[0,0],[0,1],[2,2]],dtype=torch.int8)
        altered = raw.clone()
        altered[2,1] = 0
        batch = Box(slots=(2,0,3),origins=(0,1,1),spans=(Span('a',0,3),))
        replay = replay_routes(batch,'floor_fixed',1,x,(raw,s),Box(pair=(altered,s)),
                               [(0,0,2,7)],dict(cpu_code_difference=1))
        self.assertEqual(replay['coordinates'],[[0,1]])
        self.assertEqual(replay['packed_rows'],[3])
        self.assertEqual(replay['compared']['unresolved'],1)
        item = dict(fixed_replay=replay, sampled=[0],cpu_code_difference=1,
                    elements=2,routed=dict(members=[0],width=2))
        check_route_fixed(item,'floor_fixed')
        for bad in ([[0,2]],[[1,1]],[],[[False,1]]):
            with self.assertRaisesRegex(ValueError,'W13_COORDINATES'):
                check_route_fixed(dict(item,fixed_replay=dict(replay,coordinates=bad)), 'floor_fixed')
        replay['compared']['division']=1
        with self.assertRaisesRegex(ValueError,'W13_REPLAY_COUNTS'):
            check_route_fixed(item,'floor_fixed')

    def test_slot_inverse_and_dual_grouped_reads(self):
        for mode in MODES:
            scope,_ = self.sample(mode)
            item, = scope['samples']
            self.assertEqual(item['sampled'],[0,1])
            self.assertEqual(item['routed']['slots'],[2,1])
            self.assertEqual(item['routed']['experts'],[3,2])
            self.assertEqual(item['elements'],8)
            self.assertTrue(item['device_scale_equal'])
            self.assertEqual(item['cpu_code_difference'],0)

    def test_no_cross_engine_share_or_dummy_statistics(self):
        for mode in MODES:
            samples = self.sample(mode,True)[0]['samples']
            self.assertEqual([s['routed']['slots'] for s in samples],
                             [] if mode=='shared_int8' else [[2],[0]])

    def test_only_one_request_has_a_local_destination(self):
        batch = Box(slots=[4,2],origins=[2,2],experts=[3,2],total=6)
        spans = (Span('a',0,1), Span('b',1,3))
        dom, = picks(batch,spans,[(0,0),(0,1),(0,2)])
        self.assertEqual(dom[4],[(1,2,2,2)])
        with self.assertRaisesRegex(ValueError,'PADDING'):
            list(picks(batch,spans,[(0,0),(0,1),None]))

    def test_replay_rejects_substitution_or_omission(self):
        scope, expected = self.sample('shared_int8')
        for key,value in [('generation',6),('error','failed'),('pending',1),('samples',[]),
                          ('samples',scope['samples']*2)]:
            with self.assertRaises(ValueError):
                validated(dict(scope,**{key:value}), expected,['experts0'],'shared_int8',5)
        for key,value in [('slots',[0,1]),('engine',1),('experts',[2,3]),('members',[1,0]),
                          ('step',2),('sampled',[1,2])]:
            copy = deepcopy(scope)
            row = copy['samples'][0]
            target = row if key in row and key!='members' else row['routed']
            target[key] = value
            with self.assertRaisesRegex(ValueError,'ROUTE_SLOT'):
                validated(copy,expected,['experts0'],'shared_int8',5)

    def test_no_delivery_without_reader(self):
        site, proof, token, raw = operands()
        packet = RoutedInput(spec('saturation'),site,proof,token,raw,42,set())
        monitor = RoutedSamples(spec('saturation'),5)
        monitor.observe(packet,token,raw,proof,[(0,i) for i in range(3)],*self.join)
        monitor.received(packet,*self.join)
        self.assertTrue(monitor.error)
        self.assertEqual(monitor.report()['samples'],[])

    def test_only_fresh_isolated_sessions(self):
        for model,task,cls in [('q4','q4-ep-stack',LayerSession),('v41','v41-batched-routed',Session)]:
            profile = dict(model=model,protocol=task,operation='dedicated-visual',measurement=PROFILE)
            if model=='q4':
                profile['api_count'] = 1
            name = select(profile,task,CONTRACTS)[0]
            session = object.__new__(cls)
            session.__dict__.update(module=Box(scope=Box(name=name)), spec=spec(CONTRACTS[name].mode),
                steps=0,active=False,proofs=[],batch_axis=Box(),dispatch=Box(events={}),
                route_observer=None,inv=Box(identity=dict(plugin=False,measure=False)))
            with patch.dict(os.environ,DCAT_DEDICATED_TASK=task,DCAT_QUANT_SAMPLE='isolated'), \
                 patch('pathlib.Path.read_bytes',return_value=json.dumps(profile).encode()):
                install_session(session,5)
                self.assertEqual(session.route_observer.generation,5)
                with self.assertRaisesRegex(ValueError,'ROUTED_ISOLATION'):
                    install_session(session,5)
