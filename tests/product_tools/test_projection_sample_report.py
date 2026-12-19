from unittest import TestCase

from dcatpfi_tools.service_projection_measurement import MODES
from tools.service_validation.projection_sample_report import aggregate, counts


def packet(n=4, avg=0.25):
    return dict(consumers=['main', 'index'], code_changes=2, scale_changes=1,
                new_endpoint=2, new_clipped=1, new_zero=0, merged_pairs=1,
                elements=n, sampled=[0], members=2, device_scale_equal=True,
                cpu_code_difference=0, mae_before=0, mae_used=avg)


def review_fixture():
    cycles = [dict(program='dcat', public=k, producer_mode=k, generation=i,
                   qualification_granted=False, version='test', states_restored=True,
                   restored_equal=[False], changed=[True], readers=[8, 4], hits=[4, 2],
                   numeric=[dict(rank=0, samples=[packet()], unobserved=[]),
                            dict(rank=1, samples=[], unobserved=['main', 'index'])],
                   binding_coverage=2) for i, k in enumerate(MODES, 1)]
    return dict(cycles=cycles, protocol='test', scope={}, wheel='', implementation='',
                run='', archive='', partial_scope=True, measurement_only=True,
                qualification_granted=False, dual_pass=[])


class Samples(TestCase):
    def test_fixed_modes_cannot_be_mixed_or_counted_twice(self):
        import test_projection_numeric
        from dcatpfi_tools.service_projection_measurement import FIXED_MODES
        fact = test_projection_numeric.Diagnostic()
        report = review_fixture()
        report.update(fixed_scale=True,cycles=report['cycles'][:2])
        for cycle,mode in zip(report['cycles'],FIXED_MODES,strict=True):
            p=fact.fixed_packet(mode,[-.25,1/256])
            cycle.update(public=mode,producer_mode=mode)
            cycle['numeric'][0]['samples']=[dict(p,consumers=['main','index'])]
        result=aggregate(report)
        gain,down=(c['sampled'] for c in result['cycles'])
        self.assertTrue(result['fixed_scale'])
        self.assertEqual(gain['fixed']['gain_interior'],2)
        self.assertEqual(down['fixed']['negative_floor_not_trunc'],1)
        self.assertEqual(down['reader_edges'],2)
        self.assertEqual(down['elements'],2)
        with self.assertRaises(ValueError):
            aggregate(dict(report,fixed_scale=False))
        with self.assertRaises(ValueError):
            aggregate(dict(report,division_replay=True))
        with self.assertRaises(ValueError):
            aggregate(dict(report,cycles=report['cycles'][::-1]))
        with self.assertRaises(ValueError):
            counts([r['numeric'][0]['samples'][0] for r in report['cycles']])

    def test_weighted_errors_and_replicated_observations(self):
        report = counts([packet(), dict(packet(12, 0.75), device_scale_equal=False,
                                       cpu_code_difference=2)])
        self.assertEqual(report['mae_used'], 0.625)
        self.assertEqual((report['worker_packets'], report['reader_edges']), (2, 4))
        self.assertEqual((report['new_clipped'], report['new_endpoint']), (2, 4))
        self.assertEqual((report['scale_reference_mismatch_packets'],
                          report['cpu_code_difference']), (1, 2))

    def test_unobserved_is_unknown_and_restoration_independent(self):
        out = aggregate(review_fixture())
        self.assertFalse(out['qualification_granted'])
        cycle = out['cycles'][1]
        self.assertIsNone(cycle['workers'][1]['totals'])
        self.assertTrue(cycle['states_restored'])
        self.assertEqual(cycle['restored_equal'], [False])
        self.assertEqual(cycle['sampled']['merged_pairs'], 1)
        self.assertEqual(cycle['sampled']['prefix_only_packets'], 1)
        self.assertEqual(cycle['full_run_reads'], [8, 4])

    def test_repeated_packet_or_missing_reader_is_not_extra_evidence(self):
        for update in [dict(samples=[packet(), packet()]), dict(unobserved=['index']),
                       dict(samples=[dict(packet(), consumers=['main'])])]:
            raw = review_fixture()
            raw['cycles'][0]['numeric'][0].update(update)
            with self.assertRaisesRegex(ValueError, 'COVERAGE'):
                aggregate(raw)

    def test_peak_tie_does_not_establish_different_peaks(self):
        row = dict(packet(), requests_below_peak=0)
        result = counts([row, dict(row, requests_below_peak=1)])
        self.assertEqual(result['packets_with_lower_peak_request'], 1)
        self.assertEqual(result['packets_by_reader_count'], {'2': 2})
        with self.assertRaisesRegex(ValueError, 'MIXED_PEAK_DOMAIN'):
            counts([row, packet()])

    def test_arithmetic_receipts_cannot_be_mixed_with_ordinary_measurements(self):
        r = review_fixture()
        r['division_replay'] = True
        with self.assertRaisesRegex(ValueError, 'REPLAY_PROTOCOL'):
            aggregate(r)
        r['protocol'] = 'v41-batched-queries'
        with self.assertRaisesRegex(ValueError, 'MODES'):
            aggregate(r)
        r['cycles'] = [r['cycles'][1]]
        with self.assertRaisesRegex(ValueError, 'ROUNDING_COVERAGE'):
            aggregate(r)

    def test_no_cross_entry_or_rank_substitution(self):
        for update in [dict(program='dcatpfi-registry'), dict(states_restored=False),
                       dict(numeric=[dict(rank=0), dict(rank=0)])]:
            raw = review_fixture()
            raw['cycles'][0].update(update)
            with self.assertRaisesRegex(ValueError, 'WORKERS'):
                aggregate(raw)
