"""Isolated measurements must not change production or count a reader twice."""
from types import SimpleNamespace as NS
from unittest import TestCase, mock
import torch

from dcatpfi_tools import service_projection_measurement as sample
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_worker import RECIPES
from fault_injection.b3.quant_squeeze import Span
from tools.service_validation.projection_numeric import validate
from test_projection_events import dq, qmm
import test_projection_events as existing


class Diagnostic(TestCase):
    def test_endpoints_and_clip_are_distinct(self):
        x = torch.tensor([[127., 128., -128., -130., 1., 0.]])
        a = torch.tensor([[1, 2, -128, -1, 1, 0]], dtype=torch.int8)
        b = torch.tensor([[127,127,-128,-128,1,0]], dtype=torch.int8)
        s = torch.ones(1)
        row = sample.numbers(x,a,s,b,s,[Span('a',0,1)])
        self.assertEqual((row['new_endpoint'], row['new_clipped']), (3,2))
        self.assertEqual(row['cpu_code_difference'],0)

    def test_merges_are_not_pooled_across_tokens_or_padding(self):
        x = torch.tensor([[1.,2.,3.],[200.,300.,400.],[3.,3.,2.]])
        a = x.to(torch.int8)
        b = torch.tensor([[0,0,0],[0,0,0],[0,0,1]], dtype=torch.int8)
        spans = (Span('a',0,1), Span('b',2,3))
        row = sample.numbers(x,a,torch.ones(3),b,torch.full((3,),64.),spans)
        self.assertEqual((row['elements'],row['merged_pairs'],row['new_zero']),(6,3,5))
        self.assertEqual(row['cpu_code_difference'],1)

    def test_one_request_skipped_and_shared_peak_excludes_holes(self):
        spec = RECIPES['b3.row10.batch_scale_crowding']
        obs = sample.ProducerSamples(spec,9)
        x = torch.tensor([[0.1,0.2],[10000.,20000.],[1.,2.]])
        a,s = dq(x)
        spans = (Span('a',0,1),Span('b',2,3))
        from fault_injection.b3.service_projection_events import encode
        edges = (NS(path='main',rows=3),NS(path='index',rows=1))
        obs.observe(x,(a,s),spans[:1],edges,(a,s),1)
        self.assertFalse(obs.pending)
        result = encode(spec,x,(a,s),spans)[:2]
        obs.observe(x,(a,s),spans,edges,result,2)
        self.assertFalse(obs.report()['samples'])
        self.assertEqual(obs.report()['pending'],1)
        obs.close(dict(main=dict(physical=3), index=dict(physical=1)))
        record, = obs.report()['samples']
        self.assertEqual((record['sampled'],record['members'],record['requests_below_peak']),([0],2,1))
        self.assertTrue(record['device_scale_equal'])
        self.assertEqual(record['consumers'],['main','index'])
        self.assertEqual(record['step'],2)

    def trial(self, close=True, measured=True):
        d = existing.BoundRoutes().setup_route()
        if measured:
            d.measure = True
            d.observer = sample.ProducerSamples(d.spec,4)
        for _ in range(2):
            d.begin()
            x = torch.tensor([[.25,4.],[1.,2.]])
            for path in d.shared:
                m = d.modules[path]
                # The index reads the single live row. QKV also reads one padded row.
                a,s = d.produce(m,x,dq(x),(Span('a',0,1),),1,prepared=True,prefix=1)
                for obj,n in [(m,2),(d.modules[d.shared[path]],1)]:
                    if not close and n==1:
                        continue
                    d.consume(obj,1,qmm,a[:n],obj.weight,obj.weight_scale,pertoken_scale=s[:n])
            if not close:
                with self.assertRaisesRegex(ValueError,'UNCONSUMED'):
                    d.end()
                return d
            d.end()
        return d

    def test_short_index_must_not_omit_a_live_row(self):
        d = existing.BoundRoutes().setup_route()
        d.begin()
        x = torch.tensor([[.25,4.],[1.,2.]])
        with self.assertRaisesRegex(ValueError,'PREFIX_DOMAIN'):
            d.produce(d.modules[next(iter(d.shared))],x,dq(x),(Span('a',0,2),),1,
                      prepared=True,prefix=1)

    def test_only_after_both_readers_and_only_once(self):
        d = self.trial()
        report = d.report()
        result = validate(report,set(d.modules),4,'saturation')
        self.assertFalse(result['unobserved'])
        self.assertEqual(len(result['samples']),2)
        self.assertTrue(all(x['new_clipped'] and x['step']==1 for x in result['samples']))
        self.assertEqual(report['events']['readers'],8)
        self.assertFalse(self.trial(False).report()['numeric_sample']['samples'])
        plain = self.trial(measured=False).report()
        self.assertNotIn('numeric_sample',plain)
        self.assertEqual(plain['events'],report['events'])

    def test_refuse_malformed_receipts(self):
        d = self.trial()
        report = d.report()
        data = report['numeric_sample']
        for field, value in dict(generation=5, error='error', pending=1, measurement_only=False).items():
            with self.subTest(field=field), mock.patch.dict(data,{field:value}), self.assertRaises(ValueError):
                validate(report,set(d.modules),4,'saturation')
        for field, value in dict(sampled=[1], new_clipped=999, merged_pairs=99, consumers=['bad']).items():
            with self.subTest(field=field), mock.patch.dict(data['samples'][0],{field:value}), self.assertRaises(ValueError):
                validate(report,set(d.modules),4,'saturation')

    def test_bad_sample_never_invents_an_observation(self):
        d = self.trial()
        with mock.patch.object(sample,'numbers',side_effect=RuntimeError('copy')):
            d = self.trial()
        self.assertEqual(d.report()['events']['readers'],8)
        self.assertIn('copy', d.report()['numeric_sample']['error'])
        with self.assertRaisesRegex(ValueError,'SCOPE'):
            validate(d.report(),set(d.modules),4,'saturation')

    def fixed_packet(self, mode, values, old=None):
        from fault_injection.b3.service_projection_events import encode
        from tools.service_validation.projection_numeric import check_packet
        spec, = (s for s in RECIPES.values() if getattr(s, 'mode', None) == mode)
        spans = (Span('req',0,1),)
        x = torch.tensor([values], dtype=torch.float32)
        scale = torch.ones(1)
        q = x.round().clamp(-128,127).to(torch.int8) if old is None else torch.tensor([old], dtype=torch.int8)
        raw = (q,scale)
        result = encode(spec,x,raw,spans)[:2]
        self.assertIs(result[1], scale)
        obs = sample.ProducerSamples(spec,9)
        obs.observe(x,raw,spans,(NS(path='main',rows=1),),result,1)
        self.assertEqual(obs.report()['samples'],[])
        obs.close({'main':dict(physical=1)})
        self.assertEqual(obs.report()['schema'],sample.FIXED)
        row, = obs.report()['samples']
        check_packet(row,mode,False)
        return row

    def test_direction_excludes_endpoints_and_unmatched_original(self):
        m='floor_fixed'
        r=self.fixed_packet(m,[-.25,-.75,.75,-127.25,127.25,-.25],[0,-1,1,-127,127,7])
        d=r['fixed']
        self.assertEqual((d['nearest_matches'],d['held_outside_nearest'],d['interior']),(5,1,3))
        self.assertEqual((d['down_one'],d['negative_floor_not_trunc'],d['toward_positive']),(2,1,0))
        self.assertEqual((r['code_changes'],r['new_endpoint'],r['new_clipped']),(3,1,0))
        self.assertEqual(r['cpu_code_difference'],0)
        other=self.fixed_packet(m,[1.,-127.25,-129.])
        self.assertEqual(other['fixed']['down_one'],0)
        self.assertGreater(other['code_changes'],0)
        # An unmatched old code is held even if floor of the raw quotient
        # exceeds range. No endpoint appeared at the actual reader.
        held=self.fixed_packet(m,[-192.,150.],[0,3])
        self.assertEqual((held['code_changes'],held['new_clipped'],held['new_endpoint']),(0,0,0))

    def test_gain_at_fixed_scale_distinguishes_endpoint_and_clip(self):
        r=self.fixed_packet('requant',[1/256,-.125,127/256,1.,-1.,0.])
        self.assertEqual((r['new_clipped'],r['new_endpoint'],r['scale_changes']),(2,3,0))
        self.assertEqual((r['fixed']['gain_interior'],r['fixed']['gain_changes']),(2,5))
        self.assertEqual(r['cpu_code_difference'],0)
        x=torch.tensor([[.25]])
        with self.assertRaisesRegex(ValueError,'FIXED_INPUT'):
            sample.fixed_reference(x,x.to(torch.int8),torch.ones(1),x.to(torch.int8),
                                   torch.tensor([2.]),'requant',256)

    def test_fixed_bad_scale_gain_rule_and_receipt_rejected(self):
        from tools.service_validation.projection_numeric import check_packet
        for mode in sample.FIXED_MODES:
            r=self.fixed_packet(mode,[-.25, .25])
            for change in (dict(device_scale_equal=False),dict(scale_changes=1),dict(fixed={}),
                           dict(fixed=dict(r['fixed'],gain=1.0))):
                with self.assertRaises(ValueError):
                    check_packet({**r,**change},mode,False)
            with self.assertRaises(ValueError):
                check_packet(r,'saturation',False)
        for item in (dict(negative_floor_not_trunc=2),dict(toward_positive=1),dict(held_outside_nearest=1)):
            with self.assertRaises(ValueError):
                check_packet(dict(r,fixed=dict(r['fixed'],**item)),'floor_fixed',False)

    def test_fixed_selection_excludes_other_profiles(self):
        task='q4-dp-queries'
        profile=dict(protocol=task,model='q4',api_count=1,measurement=sample.FIXED,
                     operation='dedicated-visual')
        self.assertEqual([CONTRACTS[k].mode for k in sample.select(profile,task,CONTRACTS)],
                         list(sample.FIXED_MODES))
        for change in (dict(api_count=2),dict(measurement='unknown'),dict(exercise='scale')):
            with self.assertRaisesRegex(ValueError,'PROTOCOL'):
                sample.select({**profile,**change},task,CONTRACTS)

    def test_installed_selection_requires_exact_seal(self):
        task='q4-dp-queries'
        profile=dict(protocol=task,model='q4',api_count=1,measurement=sample.PROFILE,
                     operation='dedicated-visual')
        self.assertEqual(len(sample.select(profile,task,CONTRACTS)),3)
        for change in (dict(api_count=2),dict(model='v41'),dict(extra=True),dict(measurement=None)):
            with self.assertRaises(ValueError):
                sample.select({**profile,**change},task,CONTRACTS)
        import json
        d = existing.BoundRoutes().setup_route()
        d.identity.update(plugin=False,measure=False)
        with mock.patch.object(sample.Path,'read_bytes',return_value=json.dumps(profile).encode()), \
                mock.patch.dict(sample.os.environ,{'DCAT_DEDICATED_TASK':task,'DCAT_QUANT_SAMPLE':'isolated'}):
            sample.install(d,4)
            self.assertTrue(d.measure)
            with self.assertRaisesRegex(ValueError,'ISOLATION'):
                sample.install(d,4)
