import copy
from pathlib import Path
import tempfile
import unittest

from tools.service_validation.field_readiness import (
    confirm_workers, matrix_rows, tracker, inspect_static,
)


class WindowScope(unittest.TestCase):
    def setUp(self):
        self.ranks = [4, 1]
        self.files = {'dcatpfi_tools/service_discovery.py': 'source'}
        self.install = dict(sha256='install', version='1')
        ranks = [dict(rank=r, pid=100+r) for r in self.ranks]
        self.mapped = dict(ranks=ranks)
        self.a = dict(plugin=False, calls_observed=False, qualification_granted=False, bindings=False,
                      members=self.ranks, identity=[], sites=[], status=[])
        for row in ranks:
            ref = dict(rank=row['rank'], boot='run' + str(row['rank']))
            self.a['identity'].append(dict(ref, pid=row['pid'], plugin=False, measure=False,
                                           tp=self.ranks, ep=None, eager=True,
                                           software=dict(self.install, loaded=dict(self.files))))
            self.a['sites'].append(dict(ref, ok=True))
            self.a['status'].append(dict(ref, ok=True, binding=None, trace=None,
                                         report=dict(idle=True, pins=0),
                                         encoder=dict(caches=dict(encoder_outputs=0), request_inputs=0)))
        self.b = dict(copy.deepcopy(self.a), phase='before_stop')

    def check(self):
        return confirm_workers(self.a, self.b, self.mapped, self.install, self.files)

    def test_cache_not_empty_is_separate(self):
        self.b['status'][0]['encoder']['caches']['encoder_outputs'] = 7
        proof = self.check()
        self.assertEqual([x['rank'] for x in proof], [4, 1])
        self.assertEqual(proof[0]['encoder_before_stop']['caches']['encoder_outputs'], 7)

    def test_missing_reordered_stale(self):
        self.b['sites'].reverse()
        with self.assertRaisesRegex(ValueError, 'ORDER_sites'):
            self.check()
        self.b['sites'].reverse()
        self.b['status'][0]['boot'] = 'restarted'
        with self.assertRaisesRegex(ValueError, 'BOOT'):
            self.check()
        self.b['status'].pop()
        with self.assertRaisesRegex(ValueError, 'ORDER_status'):
            self.check()

    def test_library_inventory_order_is_not_group_order(self):
        self.mapped['ranks'].reverse()
        self.assertEqual([r['rank'] for r in self.check()], self.ranks)
        self.mapped.update(tp=list(reversed(self.ranks)), ep=[])
        with self.assertRaisesRegex(ValueError, 'MAPPED_GROUP'):
            self.check()

    def test_ep_order_must_agree(self):
        for snapshot in (self.a,self.b):
            snapshot['identity'][0]['ep'] = [4, 1]
            snapshot['identity'][1]['ep'] = [1, 4]
        with self.assertRaisesRegex(ValueError, 'WORKER'):
            self.check()

    def test_pending_or_unreported(self):
        for cache in ({}, {'encoder_cache': 0}, {'encoder_cache': 2, '_pending_encoder_cache_copies': 1}):
            self.b['status'][1]['encoder'] = {'caches': cache}
            with self.assertRaisesRegex(ValueError, 'PENDING'):
                self.check()

    def test_request_input_count_is_not_a_boolean(self):
        for value in (1,False,None,0.0):
            self.b['status'][-1]['encoder']['request_inputs']=value
            with self.assertRaisesRegex(ValueError,'PENDING'):
                self.check()

    def test_lease_and_pid(self):
        self.b['status'][0]['report']['pins'] = 1
        with self.assertRaisesRegex(ValueError, 'IDLE'):
            self.check()
        self.mapped['ranks'][1]['pid'] += 1
        with self.assertRaisesRegex(ValueError, 'PROCESS_MAP'):
            self.check()

    def test_no_mixed_wheel(self):
        self.files['dcatpfi_tools/service_discovery.py'] = 'other'
        with self.assertRaisesRegex(ValueError, 'IMPLEMENTATION'):
            self.check()

    def test_shutdown_counts_not_warnings_warn_line(self):
        log = (b"UserWarning: resource_tracker: There appear to be 4 leaked shared_memory objects\n"
               b"warnings.warn('resource_tracker: There appear to be %d leaked objects')\n"
               b"UserWarning: resource_tracker: There appear to be 2 leaked semaphore objects")
        self.assertEqual(tracker(log), {'shared_memory': 4, 'semaphore': 2})

    def test_static_scope_and_count(self):
        flags = dict(plugin=False, control_started=False, trial=False, devices_used=False,
                     loaded_model=False, qualified=False, actual_field_parameters_verified=False,
                     actual_routing_proven=False, image='A3', wheel='signed', framework_plugins=[],
                     cfe=1, roles=dict(public={'a':'wrong'}, bound=False))
        with self.assertRaisesRegex(ValueError, 'ROLE_MAP'):
            inspect_static(flags, 'A3', 'signed', {'a':'correct'}, {}, False)
        with self.assertRaisesRegex(ValueError, 'STACK'):
            inspect_static(flags, 'A2', 'signed', {}, {}, False)
        flags['actual_routing_proven'] = True
        with self.assertRaisesRegex(ValueError, 'UNPROVEN_OFF'):
            inspect_static(flags, 'A3', 'signed', {}, {}, False)

    def test_variant_not_inherited_from_row(self):
        matrix = dict(rows=[dict(row=r, installed_closures=[]) for r in range(1,42)],
                      installed_summary=dict(variants=1, rows=[20]))
        matrix['rows'][19]['installed_closures'] = [dict(public='text',window='prior')]
        active = {name:dict(source=name, semantic=dict(name=name, row=20, semantic_version='1',
                                                      adapter_version='1', consumer='reader'),
                            profiles=dict(q4={})) for name in ('text', 'image')}
        row = matrix_rows(matrix,active,{'image':dict(matched=True)},'q4')[19]
        self.assertEqual([r['historical_windows'] for r in row['entries']], [['prior'], []])
        self.assertFalse(any(r['trial_proven_here'] for r in row['entries']))
        active['image']['semantic']['row'] = 42
        with self.assertRaisesRegex(ValueError, 'UNMAPPED'):
            matrix_rows(matrix,active,{},'q4')


class HistoricalGates(unittest.TestCase):
    def test_variant_union_does_not_qualify_a_wheel(self):
        from tools.service_validation.field_readiness import attach_history
        rows = [dict(row=7, entries=[dict(name='one'), dict(name='another'), dict(name='unseen')])]
        def observation(tag, name, grade):
            return dict(window=tag, public=name, deployment='d', mechanism=grade,
                        token_changed=True, text_changed=None)
        ledger = dict(a=('old','d',6,{'one','another'}),b=('new','d',7,{'one'}))
        old = [observation('a','one','partial'),observation('a','another','exact'),
               observation('b','one','partial')]
        matrix = dict(rows=[dict(row=7,installed_closures=old)])
        result = attach_history(matrix,rows, ledger)
        self.assertEqual(result['variants_without_seven_gate_window'],[dict(row=7,public='another')])
        self.assertEqual(result['historical_variant_grades'],{'partial':1,'exact':1})
        self.assertEqual(result['variants_with_a_seven_gate_window'],1)
        self.assertFalse(result['candidate_pass_inferred'])
        self.assertNotIn('prior_evidence',rows[0]['entries'][2])
        old[1]['deployment']='different'
        with self.assertRaisesRegex(ValueError,'OLD_WINDOW_SCOPE'):
            attach_history(matrix,rows, ledger)

    def test_stale_table(self):
        from tools.service_validation.field_readiness import history
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'summary.md'
            p.write_text('changed',encoding='utf8')
            ledger = dict(published=False,qualification_granted=False,
                          deployments=[dict(evidence={p.name:'0'*64})])
            with self.assertRaisesRegex(ValueError,'STALE_summary'):
                history(p.parent,'q4',{},ledger)

class InstalledExpertConfig(unittest.TestCase):
    def test_property_receipts_are_static_and_bound_to_source(self):
        from tools.service_validation.field_readiness import check_expert_config
        receipt = dict(synthetic=True, initialized_group=False, observed_dispatch=False,
                       framework='1'*64, adapter='2'*64, layouts=[
            dict(tp_size=1, dp_size=2, pcp_size=1, ep_size=2, sp_size=1, tp_rank=0,
                 pcp_rank=0, dp_rank=i, ep_rank=i, is_sequence_parallel=False,
                 all2all_backend='allgather_reducescatter') for i in range(2)])
        files = {'fault_injection/b3/service_moe.py': '2'*64}

        def review(r):
            return check_expert_config(r, 1, files, '1'*64)

        self.assertEqual(review(receipt), 2)
        layouts = receipt['layouts']
        for bad in (None, {}, dict(receipt, initialized_group=True),
                    dict(receipt, observed_dispatch=True), dict(receipt, synthetic=1),
                    dict(receipt, framework='3'*64), dict(receipt, adapter='4'*64),
                    dict(receipt, layouts=layouts[::-1]), dict(receipt, layouts=layouts[1:]),
                    dict(receipt, layouts=[dict(layouts[0], ep_rank=False), layouts[1]]),
                    dict(receipt, layouts=[layouts[0], dict(layouts[1], is_sequence_parallel=True)])):
            with self.subTest(receipt=bad), self.assertRaises(ValueError):
                review(bad)
        for width in (True, 2, 4, 8):
            with self.assertRaises(ValueError):
                check_expert_config(receipt, width, files, '1'*64)
        with self.assertRaises(ValueError):
            check_expert_config(receipt, 1, {}, '1'*64)

class ProbeLog(unittest.TestCase):
    def test_paired_and_historical_log_grammars_are_distinct(self):
        from tools.service_validation.field_readiness import paired_test_receipt, variant_test_receipt
        name = 'test_replica_switch.SwitchTests.test_example'
        software = '8'*64
        pair = dict(cases=[name], software=software)
        old = ('test_a (<run_path>.LocalVariant.test_a) ... ok\n'
               'Ran 1 tests in 0.011s\n\nOK\nLOCAL_VARIANTS_PASS 1\n')
        line = f'test_example ({name}) ... '
        timing = "Executing <Task pending name='Task-1'> took 0.121 seconds\n"
        end = f'Ran 1 tests in 0.283s\n\nOK\nPAIR_CPU_PASS 1 {software}\n'
        def raw(events):
            return (old+events+'Framework plugins []\n').encode()
        report = line+timing+'ok\n'+end
        self.assertEqual(paired_test_receipt(raw(report), [name], software)['slow_callbacks'], 1)
        self.assertEqual(variant_test_receipt(raw(report), ['test_a'], pair=pair)['passed'], ['test_a'])
        with self.assertRaisesRegex(ValueError,'TEST_SUMMARY'):
            variant_test_receipt(raw(report), ['test_a'])
        for event in ('', report*2, report.replace(' ... ', ' ... FAIL\n'),
                      report.replace('ok\n','skipped\n'), report.replace(software,'9'*64),
                      report.replace('test_example','test_other'), report+end,
                      report.replace('Ran 1','Ran 2'), report.replace('\nOK\n','\nOK (skipped=1)\n'),
                      line+'ok\n'+line+'ok\n'+end, line+timing+end):
            with self.subTest(event=event), self.assertRaises(ValueError):
                variant_test_receipt(raw(event), ['test_a'], pair=pair)

    def test_report_requires_one_run_with_the_same_inputs_and_result(self):
        from tools.service_validation.field_readiness import digest, reconcile_image_log
        raw = (b'static_image.py: OK\ntest_replica_variants.py: OK\ntp8_preflight21.py: OK\n'
               b'example.whl: OK\ntest_one (<run_path>.LocalVariant.test_one) ... ok\n'
               b'test_two (<run_path>.LocalVariant.test_two) ... ok\n'
               b'Ran 2 tests in 0.001s\n\nOK\nLOCAL_VARIANTS_PASS 2\nFramework plugins []\n'
               b'STATIC41 {"ep_rank": 0, "plugin": false}\n')
        proof = dict(archive=digest(raw), ep_rank=0, plugin=False, variant_tests=2,
                     torchcodec_missing=False, test_receipt=dict(passed=['test_one','test_two'], interleaved=False))

        def replay(content, record, v41=False):
            reconcile_image_log(content, record, 'example.whl', ['test_one','test_two'], v41=v41)

        replay(raw, proof)
        for record in (dict(proof, archive='wrong'), dict(proof, ep_rank=False),
                       dict(proof, plugin=True), dict(proof, variant_tests=3),
                       dict(proof, torchcodec_missing=True)):
            with self.assertRaises(ValueError):
                replay(raw, record)
        for log in (raw + b'STATIC41 {}\n', raw.replace(b'example.whl', b'other.whl')):
            with self.assertRaises(ValueError):
                replay(log, dict(proof, archive=digest(log)))
        with self.assertRaises(ValueError):
            replay(raw, proof, v41=True)
