"""The historical union must not transfer a semantic grade or a field grant."""
import unittest

from tools.service_validation.contract_trace import exact_rows, independent, old_projection, first_wave, evidence_counts


class ReviewedSelection(unittest.TestCase):
    def setUp(self):
        import hashlib
        import json
        self.window = dict(model='q4', protocol='split', source='run.json', review_sha='a',
                           wheel='w', software='s', archive_sha='raw')
        self.pair = dict(contract=dict(public='projection.test', version='2.0.0', row=9),
                         entries=[dict(program=op, readers=[3,4], reported_consumer='mm',
                                       state_restored=True, selection='x')
                                  for op in ('dcat','dcatpfi-registry')])
        payload = json.dumps(self.pair, ensure_ascii=False, sort_keys=True, separators=(',',':'))
        self.decision = dict(model='q4', protocol='split', source='run.json', report_sha256='a',
            wheel='w', implementation='s', archive='raw', public='projection.test', version='2.0.0',
            row=9, reader='mm', grade='部分机理一致', automatic_grant=False, scope='one site',
            basis='clip', counterexample='no new endpoint', invariants='same input',
            pair_sha256=hashlib.sha256(payload.encode()).hexdigest())

    def verify(self, **changes):
        from tools.service_validation.contract_trace import reviewed_selection
        return reviewed_selection(self.window,self.pair,{**self.decision,**changes})

    def test_grade_is_supplied_by_reviewer(self):
        self.assertEqual(self.verify()['grade'], '部分机理一致')
        self.assertEqual(self.verify(grade='证据不足')['grade'], '证据不足')
        for key in ('basis','counterexample','scope','invariants','grade'):
            with self.assertRaisesRegex(ValueError,'SELECTION_RATIONALE'):
                self.verify(**{key:''})

    def test_wrong_deployment_artifact_or_authority(self):
        for key in ('model','protocol','wheel','implementation','archive','version','public',
                    'report_sha256','source','row','automatic_grant'):
            with self.assertRaisesRegex(ValueError,'SELECTION_IDENTITY'):
                self.verify(**{key:'other'})

    def test_changed_reader_or_subset(self):
        self.pair['entries'][1]['selection']='other'
        with self.assertRaisesRegex(ValueError,'SELECTION_EVIDENCE'):
            self.verify()
        self.pair['entries'][1]['reported_consumer']='other'
        with self.assertRaisesRegex(ValueError,'SELECTION_READER'):
            self.verify()


class TraceChecks(unittest.TestCase):
    def setUp(self):
        self.names={'writer':{'row':40,'public':'kv.test','mode':'misdirect_kv',
                              'semantic_version':'3.1.0','consumer':'mla'}}
        self.report=dict(qualification_granted=False,archive='abc',wheel='whl',
                         both_and_persistent=2,cycles=[dict(
                             program=program,generation=g,variant='writer',public='kv.test',
                             hits=[3,4],persistent=True,both=True,changed=[False],text_changed=[False],
                             restored_equal=[True],states_restored=True,qualification_granted=False,
                             operation=[str(g)+'on',str(g)+'off'],address=dict(
                                 version='3.1.0',reader='mla',sites='attn',recovery='drain_no_prefix',
                                 kv_bytes_restored=False,waves=[[dict(rank=k,changed=1,later_reads=1)
                                                               for k in (0,1)]]))
                           for g,program in enumerate(('dcat','dcatpfi-registry'),1)])

    def collect(self):
        return list(independent(self.report,self.names,'qfixture.json'))

    def test_mismatched_read_is_not_a_receipt(self):
        self.report['cycles'][1]['address']['waves'][0][1]['later_reads']=0
        with self.assertRaisesRegex(ValueError,'ADDRESS_UNREAD'):
            self.collect()

    def test_both_entries_using_wrong_model_version(self):
        for row in self.report['cycles']:
            row['address']['version']='3.0.0'
        with self.assertRaisesRegex(ValueError,'ADDRESS_CONTRACT'):
            self.collect()

    def test_duplicate_member(self):
        self.report['cycles'][0]['address']['waves'][0][1]['rank']=0
        with self.assertRaisesRegex(ValueError,'ADDRESS_RANKS'):
            self.collect()

    def test_all_rows_once(self):
        records=[dict(row=x) for x in range(1,42)]
        self.assertEqual(len(exact_rows(records,'LEDGER')),41)
        for items in (records[:-1],records+[dict(row='1')]):
            with self.assertRaises(ValueError):
                exact_rows(items,'LEDGER')

    def test_independent_without_grading(self):
        (row,event),=self.collect()
        self.assertEqual(row,40)
        self.assertEqual(event['version'],'3.1.0')
        self.assertIsNone(event['recorded_grade'])

    def test_mixed_semantics(self):
        self.report['cycles'][0]['address']['version']='2.1.0'
        with self.assertRaisesRegex(ValueError,'SEMANTIC_VERSION_DRIFT'):
            self.collect()

    def test_second_rank_failed(self):
        self.report['cycles'][1]['hits'][1]=0
        with self.assertRaisesRegex(ValueError,'UNVERIFIED'):
            self.collect()

    def test_duplicated_operation(self):
        self.report['cycles'][1]['operation'][1]='1off'
        with self.assertRaisesRegex(ValueError,'ENTRY_PAIR'):
            self.collect()

    def test_refusal_is_not_recovery(self):
        item=dict(row=10,public='test',window='cap1',routes=[],limit=['one sequence'],observations=[])
        detail=dict(window='cap1',public='test',limited=True,routes=[],recovered=False)
        self.assertIsNone(old_projection(detail,dict(window='cap1',records=[item]),10))
        item['observations'].append(dict(route='dcat'))
        with self.assertRaisesRegex(ValueError,'HIDDEN_TRIAL'):
            old_projection(detail,dict(window='cap1',records=[item]),10)


class EvidenceSummary(unittest.TestCase):
    @staticmethod
    def wave(hits):
        return first_wave(dict(first_wave_hits=hits,program='dcat',
            choices=[dict(input='same',index=0,on_token_changed=True,off_token_changed=True,
                          on_text_changed=None,off_text_changed=False)]))

    def test_skip_and_missing_text(self):
        row=dict(row=10,legacy_installed=[],dedicated=[],selection_reviews=[
            dict(archive='a',public='x',recorded_grade=None,state_restored=True,
                 first_wave=[self.wave([0,0])])])
        summary=evidence_counts([row])
        self.assertEqual(summary['rows']['first_wave_without_hit_delta'],[10])
        self.assertEqual(summary['rows']['changed_token'],[])
        self.assertEqual(summary['rows']['changed_text'],[])
        self.assertEqual(summary['first_wave']['on_text_changed_unknown'],1)
        self.assertEqual(summary['rows']['projection_off_token_delta'],[10])
        self.assertEqual(summary['rows']['state_restored'],[10])
        self.assertEqual(summary['grade_records'],{})
        row['selection_reviews'][0]['first_wave'].append(self.wave([0,1]))
        self.assertEqual(evidence_counts([row])['rows']['changed_token'],[10])

    def test_grade_retained_per_archive(self):
        def item(archive,grade):
            return dict(archive=archive,public='same',recorded_grade=grade,state_restored=True,
                        effect=dict(token_changed=False,text_available=False,text_changed=None))
        old=[item('older','partial'),item('newer','full')]
        row=dict(row=40,legacy_installed=old,dedicated=[],selection_reviews=[])
        result=evidence_counts([row])
        self.assertEqual(result['grade_rows'],dict(full=[40],partial=[40]))
        self.assertEqual(result['rows']['state_restored'],[40])
        old.append(item('older','full'))
        with self.assertRaisesRegex(ValueError,'DUPLICATE_ARCHIVE_VARIANT'):
            evidence_counts([row])
        old.pop()
        old[0]['state_restored']=False
        with self.assertRaisesRegex(ValueError,'MISSING_RESTORE'):
            evidence_counts([row])

    def test_no_coercion_or_duplicate_choice(self):
        with self.assertRaisesRegex(ValueError,'FIRST_WAVE_HITS'):
            self.wave([True,False])
        unit=dict(input='same',index=0,on_token_changed=None,off_token_changed=False,
                  on_text_changed=None,off_text_changed=None)
        args=dict(first_wave_hits=[1],program='dcat')
        with self.assertRaisesRegex(ValueError,'UNKNOWN_EFFECT'):
            first_wave(dict(args,choices=[unit]))
        with self.assertRaisesRegex(ValueError,'DUPLICATE_CHOICE'):
            first_wave(dict(args,choices=[unit,unit]))
