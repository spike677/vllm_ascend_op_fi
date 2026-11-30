import hashlib
import unittest
import torch
from fault_injection.engines.splitk_cast import reference, splitk_cast, partition_order, relative_max_error
from fault_injection.engines.quant_path31 import replace_scales, dequant_requant
from fault_injection.quant_rows_contract import QuantRowsOptions, MECHANISMS
from fault_injection.engines.region_lease import RegionLeases, exact
from fault_injection.sites.quant_call import WholeOutputConsumerMode


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class Arithmetic(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(3134)
        self.q = torch.randint(-127, 128, (7, 21), dtype=torch.int8, generator=gen)
        self.w = torch.randint(-127, 128, (21, 11), dtype=torch.int8, generator=gen)
        self.ps = torch.full((7,), .01)
        self.ws = torch.full((11,), .03)

    def test_requested_large_shape_and_fp32_control(self):
        gen = torch.Generator().manual_seed(3134)
        q = torch.randint(-127, 128, (201, 11008), dtype=torch.int8, generator=gen)
        w = torch.randint(-127, 128, (11008, 4096), dtype=torch.int8, generator=gen)
        ps = torch.rand((201,), generator=gen) * .001 + .001
        ws = torch.rand((4096,), generator=gen) * .001 + .001
        full = reference(q, w, ps, ws)
        faulty = splitk_cast(q, w, ps, ws)
        error = relative_max_error(faulty, full)
        print('ROWS34_FULL_SHAPE_FP32_OUTPUT_RELATIVE_MAX_ERROR', error, flush=True)
        self.assertGreater(error, 0)
        self.assertLess(error, 1e-3)
        self.assertTrue(exact(splitk_cast(q, w, ps, ws, splits=1, partial_dtype='fp32'), full))

    def test_uneven_partition_includes_each_key_once(self):
        for order in ('reverse', 'interleaved'):
            indices = [k for b in partition_order(4, order) for k in range(b * 21 // 4, (b + 1) * 21 // 4)]
            self.assertEqual(sorted(indices), list(range(21)))
            out = splitk_cast(self.q, self.w, self.ps, self.ws, partial_dtype='fp32', order=order)
            torch.testing.assert_close(out, reference(self.q, self.w, self.ps, self.ws), atol=1e-5, rtol=1e-6)

    def test_bad_arithmetic_options_refuse(self):
        for kw in (dict(order='unknown'), dict(splits=0), dict(splits=True), dict(splits=22), dict(partial_dtype='bf16')):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                splitk_cast(self.q, self.w, self.ps, self.ws, **kw)

    def test_scales_substitute_without_parameter_writes(self):
        tensors = [self.q, self.w, self.ps, self.ws]
        before = [sha(x) for x in tensors]
        normal = reference(*tensors)
        for mode in ('pertoken_stale', 'weight_scale_mismatch'):
            ps, ws = replace_scales(self.ps, self.ws, mode=mode, previous=self.ps * 2, other_weight=self.ws * 3)
            output = reference(self.q, self.w, ps, ws)
            self.assertGreater((output - normal).square().mean().item(), 0)
            self.assertEqual(before, [sha(x) for x in tensors])
            self.assertTrue(exact(reference(*tensors), normal))

    def test_scale_missing_or_wrong_donor(self):
        for donor in (None, torch.ones(8), torch.full((7,), float('nan')), torch.zeros(7)):
            with self.subTest(donor=donor), self.assertRaises(ValueError):
                replace_scales(self.ps, self.ws, mode='pertoken_stale', previous=donor)
        for mode in ('unknown', 'offset_drop'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                replace_scales(self.ps, self.ws, mode=mode)

    def test_requant_mse_saturation_and_off_bytes(self):
        tensors = [self.q, self.w, self.ps, self.ws]
        before = [sha(x) for x in tensors]
        normal = reference(*tensors)
        for source in ('input_scale', 'stale_previous_call'):
            out, info = dequant_requant(*tensors, scale_source=source, previous=self.ps * 2)
            self.assertGreater(info['mse'], 0)
            self.assertGreater(info['saturation_fraction'], 0)
            self.assertLessEqual(info['saturation_fraction'], 1)
            self.assertTrue(torch.isfinite(out).all().item())
            self.assertEqual(before, [sha(x) for x in tensors])
            self.assertTrue(exact(reference(*tensors), normal))

    def test_requant_unknown_or_invalid_scale(self):
        for kw in (dict(scale_source='unknown'), dict(scale_source='stale_previous_call'),
                   dict(strength=0), dict(strength=float('nan')), dict(strength=True)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                dequant_requant(self.q, self.w, self.ps, self.ws, **kw)

    def test_zero_scale_refuses(self):
        with self.assertRaises(ValueError):
            reference(self.q, self.w, self.ps * 0, self.ws)


class Boundaries(unittest.TestCase):
    def test_nonmatching_shape_and_occurrence(self):
        options = QuantRowsOptions('34.shape_splitk_cast', target_layers=('layer',), target_occurrence=2)
        output = torch.tensor([[1., -0., 3.]])
        original = sha(output)
        for layer, rows, occurrence in [('layer', 200, 2), ('other', 201, 2), ('layer', 201, 1)]:
            applied, reason = options.matches(layer, rows, occurrence)
            self.assertFalse(applied)
            self.assertTrue(reason)
            self.assertEqual(original, sha(output))
        self.assertEqual(options.matches('layer', 201, 2), (True, None))

    def test_unknown_variant_and_options(self):
        for name in ('31', '34', '31.fake', '34.fake'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                QuantRowsOptions(name)
        for kw in (dict(mode='offset_drop'), dict(target_occurrence=0), dict(target_count=0),
                   dict(token_count=True), dict(target_layers=['x']), dict(order='random')):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                QuantRowsOptions(MECHANISMS[0], **kw)

    def test_unqualified_deployment_refuses(self):
        from demoncat.runtime.vllm_ascend.worker_extension.ordinary_admission import ordinary_route_report
        for name in MECHANISMS:
            self.assertFalse(ordinary_route_report(name)['can_prepare'])

    def leases(self):
        return RegionLeases('test-owner', 1, stream=lambda: 'cpu-stream', complete=lambda stream: None)

    def test_full_region_consumer_and_exact_restore(self):
        leases = self.leases(); mode = WholeOutputConsumerMode(leases)
        value = torch.arange(12.).reshape(3, 4); original = value.clone()
        event = dict(request_ids=['request'], ordinal=1, forward=1, path='layer', q_sha256='cpu-fixture')
        with mode:
            mode.watch(value, event, replacement=lambda x: x + 7)
            output = value * 2
        self.assertTrue(exact(output, (original + 7) * 2))
        self.assertTrue(exact(value, original))
        self.assertTrue(event['consumed'] and event['restored'])
        self.assertEqual(leases.count(), 0)
        self.assertEqual(mode.pending, [])

    def test_partial_region_read_is_not_complete_consumption(self):
        leases = self.leases(); mode = WholeOutputConsumerMode(leases)
        value = torch.arange(12.).reshape(3, 4)
        # Read-only observation avoids creating a recovery lease in a rejected fixture.
        with self.assertRaisesRegex(RuntimeError, 'FULL_REGION_READ_UNPROVEN'):
            with mode:
                mode.watch(value, {}, inject=False)
                output = value[:1] * 2
        self.assertEqual(leases.count(), 0)

    def test_inplace_consumer_rejected_before_write(self):
        leases = self.leases(); mode = WholeOutputConsumerMode(leases)
        value = torch.arange(12.); original = value.clone()
        with self.assertRaisesRegex(RuntimeError, 'CONSUMER_WRITES_REGION'):
            with mode:
                mode.watch(value, {}, inject=False)
                value.add_(1)
        self.assertTrue(exact(value, original))




class ReceiptBudget(unittest.TestCase):
    def test_all_calls_accounted_without_repeating_ineligible_evidence(self):
        import json
        from demoncat.runtime.vllm_ascend.worker_extension.quant_rows_binding import request_effects
        events=[dict(site='layer'+str(i%84),shape=[201 if i<84 else 1,1024],ordinal=i+1,
                     eligible=i%84==40,reason=None if i%84==40 else 'LAYER_NOT_SELECTED',
                     applied=i%84==40,changed=int(i%84==40),consumed=i%84==40,restored=i%84==40)
                for i in range(336)]
        result=request_effects(events)
        self.assertEqual(result['observed'],336)
        self.assertEqual(result['eligible'],4)
        self.assertEqual(sum(x['observed'] for x in result['ineligible_groups'])+len(result['calls']),336)
        self.assertEqual([x['ordinal'] for x in result['calls']],[41,125,209,293])
        self.assertLess(len(json.dumps(result).encode()),40000)
        self.assertEqual(len(events),336)

    def test_qwen38_dictionary_encoding_preserves_every_observed_call(self):
        import json
        from demoncat.runtime.vllm_ascend.worker_extension.quant_rows_binding import compact_observation
        events=[dict(site='language_model.model.layers.'+str(i%304)+'.mlp.gate_up_proj',shape=[201 if i<304 else 1,17408],
                     ordinal=i+1,eligible=i%304==150,reason=None if i%304==150 else 'LAYER_NOT_SELECTED') for i in range(1216)]
        forwards=[{e['site']:1 for e in events[j:j+304]} for j in range(0,1216,304)]
        row=dict(actual_forward_calls=forwards,inapplicable_reasons=[])
        compact_observation(row,events);effect=row['quant_rows_effect'];names=effect['site_names']
        decoded=[{names[k]:v for k,v in f} for f in effect['forward_calls']]
        self.assertEqual(decoded,forwards)
        self.assertEqual(sum(g[3] for g in effect['ineligible_rows'])+len(effect['calls']),1216)
        self.assertEqual(sum(x['observed'] for x in row['inapplicable_reasons']),1212)
        self.assertLess(len(json.dumps(row).encode()),60000)

    def test_residual_shape_wrapper_is_not_value_consumer(self):
        library=torch.library.Library('vllm','FRAGMENT')
        library.define('maybe_chunk_residual(Tensor x, Tensor residual) -> Tensor')
        library.impl('maybe_chunk_residual',lambda x,residual:residual,'CPU')
        leases=RegionLeases('owner',1,stream=lambda:'cpu',complete=lambda stream:None)
        mode=WholeOutputConsumerMode(leases)
        value=torch.arange(12.).reshape(3,4);original=value.clone();residual=torch.ones_like(value)
        event=dict(request_ids=['r'],ordinal=1,forward=1,path='layer',q_sha256='fixture')
        with mode:
            mode.watch(value,event,replacement=lambda x:x+7)
            torch.ops.vllm.maybe_chunk_residual(value,residual)
            self.assertFalse(event.get('consumed',False))
            self.assertEqual(leases.count(),1)
            output=value*2
        self.assertTrue(exact(output,(original+7)*2))
        self.assertTrue(exact(value,original))
        self.assertTrue(event['consumed'] and event['restored'])
        self.assertEqual(leases.count(),0)


if __name__ == '__main__':
    unittest.main()
