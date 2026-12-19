"""The FFN diagnostic follows the real shared adapter through both operands."""
from copy import deepcopy
import json
import os
from pathlib import Path
from unittest import TestCase, mock

import test_shared_inputs as fixture
from dcatpfi_tools import service_projection_measurement as sample
from fault_injection.b3.service_catalogue import CONTRACTS
from tools.service_validation.projection_numeric import validate
from tools.service_validation.projection_sample_report import aggregate

TASK = 'v41-batched-shared'
PROFILE = dict(protocol=TASK, model='v41', operation='dedicated-visual', measurement=sample.PROFILE)


class GateEvidence(TestCase):
    def setUp(self):
        self.fixture = fixture.SharedInputs()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.enterContext(mock.patch.dict(os.environ, DCAT_DEDICATED_TASK=TASK,
                                          DCAT_QUANT_SAMPLE='isolated'))

    def test_isolated_gate_gain_and_one_request_at_a_time(self):
        with mock.patch.dict(PROFILE,measurement=sample.GATE_GAIN):
            names=sample.select(PROFILE,TASK,CONTRACTS)
            self.assertEqual([CONTRACTS[n].mode for n in names],['requant'])
            for task in ('v41-batched-queries','v41-batched-routed','q4-dp-queries'):
                with self.assertRaisesRegex(ValueError,'MEASURE_PROTOCOL'):
                    sample.select(dict(PROFILE,protocol=task),task,CONTRACTS)
            measured,paths,dispatch=self.recorded('requant')
        plain,_,_=self.recorded('requant',measured=False)
        for field in ('events','changed_rows','physical_reads','first_shared'):
            self.assertEqual(plain[field],measured[field])
        def accept(report):
            return validate(report,paths,1,'requant',gate_dispatch=dispatch,gain_replay=True)
        receipt=accept(measured)
        self.assertEqual(len(receipt['samples']),4)
        self.assertEqual(receipt['unobserved'],[])
        for p in receipt['samples']:
            self.assertEqual(p['rounding']['replay_code_delta'],0)
            self.assertEqual(p['rounding']['valid_rows'],p['rows'][0])
        with self.assertRaisesRegex(ValueError,'NUMERIC_SCOPE'):
            validate(measured,paths,1,'requant',gate_dispatch=dispatch)
        for key,bad in [('valid_rows',1),('replay_code_delta',-1)]:
            broken=deepcopy(measured)
            broken['numeric_sample']['samples'][0]['rounding'][key]=bad
            with self.assertRaises(ValueError):
                accept(broken)
        altered=deepcopy(measured)
        del altered['numeric_sample']['samples'][0]['rounding']
        with self.assertRaisesRegex(ValueError,'ROUNDING_SCOPE'):
            accept(altered)
        cycle=dict(producer_mode='requant',public='test',affected=['gate'],unavailable=['down'],
                   program='dcat',generation=1,version='test',qualification_granted=False,
                   states_restored=True,readers=[],hits=[],restored_equal=[],changed=[],
                   binding_coverage=len(paths),numeric=[dict(rank=i,**receipt) for i in range(2)])
        root=dict(measurement_only=True,qualification_granted=False,partial_scope=True,
                  protocol=TASK,dual_pass=[],cycles=[cycle],scope={},wheel='',run='',implementation='',
                  archive='',fixed_scale=True,gate_gain_replay=True)
        result=aggregate(root)['cycles'][0]
        self.assertEqual(result['sampled']['arithmetic_replay']['unresolved'],0)
        for invalid in (dict(fixed_scale=False),dict(protocol='v41-batched-routed'),
                        dict(gate_gain_replay=False)):
            with self.assertRaises(ValueError):
                aggregate(dict(root,**invalid))

    def test_exact_gate_arithmetic_uses_valid_rows_only(self):
        import torch
        from fault_injection.b3.quant_squeeze import Span
        from fault_injection.b3.primitives import activation_quant
        x=torch.tensor([[.5,1.5,-1.5,129.],[-.5,-1.5,7.,-129.],[float('nan')]*4])
        s=torch.full((3,1),256.)
        q,_=activation_quant(x[:2],s[:2],'requant',gain=256)
        used=torch.cat([q,torch.zeros(1,4,dtype=q.dtype)])
        span=(Span('a',0,2),)
        data=sample.replay_gate_gain(x,used,s,span,256)
        self.assertEqual((data['reference_ties'],data['valid_rows']), (3,2))
        self.assertEqual(data['replay_code_delta'],0)
        used[0,1]=0
        data=sample.replay_gate_gain(x,used,s,span,256)
        self.assertEqual((data['unresolved'],data['replay_code_delta']),(1,1))
        with self.assertRaisesRegex(ValueError,'GAIN_DOMAIN'):
            sample.replay_gate_gain(x,used,s,span+span,256)

    def test_fixed_gate_samples_and_hidden_downstream(self):
        for mode in sample.FIXED_MODES:
            with mock.patch.dict(PROFILE,measurement=sample.FIXED):
                report, paths, dispatch = self.recorded(mode)
            packets = validate(report,paths,1,mode,gate_dispatch=dispatch)['samples']
            self.assertGreater(len(packets),0)
            self.assertTrue(all('shared_gate' in p and 'fixed' in p and p['scale_changes']==0 for p in packets))

    def recorded(self, mode, *, measured=True):
        a = self.fixture.simulated(capacity=8)
        binding, close = self.fixture.arm(a, mode)
        try:
            d = binding.live.dispatch
            if measured:
                with mock.patch.object(Path, 'read_bytes', return_value=json.dumps(PROFILE).encode()):
                    sample.install(d, 1)
                    with self.assertRaisesRegex(ValueError, 'ISOLATION'):
                        sample.install(d, 1)
            for _ in range(2):
                a.runner.execute_model(a.schedule)
            r = binding.snapshot()
            self.assertIsNone(r['first_failure'])
            self.assertEqual(r['events']['joins'], 8)
            return r, set(d.modules), binding.live.module.facts['dispatch']
        finally:
            close()

    def test_select_only_three_modes_in_dedicated_profile(self):
        names = sample.select(PROFILE, TASK, CONTRACTS)
        self.assertEqual([CONTRACTS[n].mode for n in names], list(sample.MODES))
        for attr in ({'measurement':sample.ROUNDING}, {'model':'q4'}, {'exercise':'direct'}):
            with self.assertRaisesRegex(ValueError, 'MEASURE_PROTOCOL'):
                sample.select(dict(PROFILE, **attr), TASK, CONTRACTS)

    def test_measurement_does_not_change_reads_or_invent_fused_inputs(self):
        cycles = []
        for mode in sample.MODES:
            r, paths, dispatch = self.recorded(mode)
            plain, _, _ = self.recorded(mode, measured=False)
            self.assertNotIn('numeric_sample', plain)
            for field in ('events','changed_rows','physical_reads','first_shared'):
                self.assertEqual(plain[field], r[field])
            receipt = validate(r,paths,1,mode,gate_dispatch=dispatch)
            self.assertEqual(receipt['unobserved'], [])
            self.assertEqual(len(receipt['samples']),4)
            for p in receipt['samples']:
                self.assertEqual(p['sampled'], [0,2])
                self.assertEqual(p['step'],1)
                self.assertEqual('rounding' in p, mode=='shared_int8')
                self.assertTrue(p['consumers'][0].endswith('gate_up_proj'))
                self.assertTrue(p['shared_gate']['down'].endswith('down_proj'))
            cycles.append(dict(producer_mode=mode, public=mode, affected=['gate'],
                               unavailable=['down'], program='dcat', generation=1, version='test',
                               qualification_granted=False, states_restored=True, readers=[], hits=[],
                               restored_equal=[], changed=[], binding_coverage=len(paths),
                               numeric=[dict(rank=i, **receipt) for i in range(2)]))
        out = aggregate(dict(measurement_only=True, qualification_granted=False, partial_scope=True,
                             protocol=TASK, dual_pass=[], cycles=cycles, scope={}, wheel='', run='',
                             implementation='', archive=''))
        for cycle in out['cycles']:
            self.assertEqual(cycle['selected_paths_per_worker'],4)
            self.assertEqual(cycle['linked_downstream_paths_per_worker'],4)
            self.assertEqual(cycle['sampled']['worker_packets'],8)

    def test_missing_duplicate_stale_and_misdirected(self):
        r, paths, dispatch = self.recorded('shared_int8')
        def reject(report):
            with self.assertRaises(ValueError):
                validate(report,paths,1,'shared_int8',gate_dispatch=dispatch)
        for key,value in [('sampled',[0,1]),('step',2),('rows',[2]),('members',1),
                          ('shared_gate.physical',3),('shared_gate.mapping','replay_cursor'),
                          ('shared_gate.width',1280),('shared_gate.down','not-the-reader')]:
            bad = deepcopy(r)
            sample_row = bad['numeric_sample']['samples'][0]
            obj = sample_row['shared_gate'] if '.' in key else sample_row
            obj[key.split('.')[-1]] = value
            reject(bad)
        for method in ('remove','duplicate','no_join','bad_readback'):
            bad = deepcopy(r)
            samples = bad['numeric_sample']['samples']
            if method == 'remove':
                samples.pop()
            elif method == 'duplicate':
                samples.append(samples[0])
            elif method == 'no_join':
                bad['events']['joins'] -= 1
            else:
                bad['first_shared']['0/0/direct']['consumed'] = False
            reject(bad)

    def test_replay_and_direct_calls_share_one_gate_without_sharing_a_sample(self):
        from types import SimpleNamespace as NS
        from collections import Counter
        import torch
        from fault_injection.b3.quant_squeeze import Span
        from fault_injection.b3.service_worker import RECIPES
        spec = next(RECIPES[k] for k,v in CONTRACTS.items() if v.mode == 'saturation')
        obs = sample.GateSamples(spec, 1)
        gate, down = object(), object()
        pair = NS(gate=gate, down=down, layer=0)
        d = NS(paths={id(gate):'gate',id(down):'down'},events=Counter())
        records = []
        for logical, mapping, rows in ((0,'direct',3),(3,'replay_cursor',2)):
            x = torch.ones(rows,4)
            q, s = x.to(torch.int8), torch.ones(rows)
            spans = (Span('a',0,rows),)
            c = NS(role=logical,physical=pair,rows=rows,hidden=4,spans=spans,q=q,s=s*spec.gain)
            obs.observe_gate(x,(q,s),c,mapping,d)
            records.append(dict(logical=logical, physical=0, mapping=mapping, consumed=True,
                                valid=rows, executed=rows, rows=rows, dequant_scale='fp32_swiglu',
                                join='torch._foreach_add[0][0]'))
        self.assertFalse(obs.report()['samples'])
        bad = deepcopy(obs)
        bad.close_gates(records[:1],1)
        self.assertTrue(bad.report()['error'])
        self.assertFalse(bad.report()['samples'])
        obs.close_gates(records,1)
        self.assertEqual([p['rows'] for p in obs.report()['samples']],[[3],[2]])
        self.assertEqual([p['shared_gate']['logical'] for p in obs.report()['samples']],[0,3])

    def test_failed_observer_never_publishes_or_breaks_forward(self):
        for method in ('numbers','replay_division'):
            with mock.patch.object(sample,method,side_effect=ValueError('diagnostic')):
                r, paths, dispatch = self.recorded('shared_int8')
            self.assertIn('diagnostic',r['numeric_sample']['error'])
            self.assertEqual(r['numeric_sample']['samples'],[])
            with self.assertRaisesRegex(ValueError,'SCOPE'):
                validate(r,paths,1,'shared_int8',gate_dispatch=dispatch)
