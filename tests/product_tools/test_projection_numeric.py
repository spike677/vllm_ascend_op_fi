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
                a,s = d.produce(m,x,dq(x),(Span('a',0,2),),1,prepared=True,prefix=1)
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
