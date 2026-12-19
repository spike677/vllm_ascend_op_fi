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

    def sample(self, mode, split=False):
        site, proof, token, raw = operands()
        origins = [(0,i) for i in range(3)]
        if split:
            proof['spans'] = (Span('a',0,1),Span('b',2,3))
            token.hidden_states[1] = float('nan')
            raw.dynamic_scale[1] = float('nan')
            origins = [(0,0),None,(1,0)]
        packet = RoutedInput(spec(mode),site,proof,token,raw,42,set(),domain=(2,4,origins))
        monitor = RoutedSamples(spec(mode),5)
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
            item = candidate(trace, {2,3}, engine,start,counts,link,1,mode)
            if item:
                predicted[(0,0,'direct',engine)] = item
        scope = monitor.report()
        validated(scope, predicted, ['experts0'],mode,5)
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
