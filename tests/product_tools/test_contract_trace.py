"""The historical union must not transfer a semantic grade or a field grant."""
import unittest

from tools.service_validation.contract_trace import exact_rows, independent, old_projection, first_wave, evidence_counts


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
