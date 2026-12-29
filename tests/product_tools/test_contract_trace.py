"""The historical union must not transfer a semantic grade or a field grant."""
import unittest

from tools.service_validation.contract_trace import exact_rows, independent, old_projection, first_wave, evidence_counts


class OperatorEvidence(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        import json
        from tools.service_validation import contract_trace as trace
        self.service=Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20'
        self.data=json.loads((self.service/trace.OPERATOR_CASES).read_bytes())
        self.source=trace.digest(self.service/'causal-inputs.json')

    def test_isolated_case_not_a_service_receipt(self):
        from tools.service_validation import contract_trace as trace
        report=trace.audit(self.service)
        self.assertEqual(report['files'][trace.OPERATOR_CASES],trace.OPERATOR_CASES_SHA)
        for key,model in report['scope_by_model'].items():
            rows=trace.exact_rows(model['rows'],key)
            linked=[n for n,r in rows.items() if r.get('operator_cases')]
            self.assertEqual(linked,[31] if key=='q4' else [])
            self.assertEqual('31-C' in trace.render(report,key),key=='q4')
            self.assertFalse(rows[31]['current_qualification'])
        model=report['scope_by_model']['q4']
        row=model['rows'][30]
        case,=row.pop('operator_cases')
        self.assertEqual(case['case_id'],'31-C')
        self.assertEqual([x['id'] for x in case['distinctions']],['31-A','31-B','F36'])
        self.assertNotIn(case['primitive_id'],row['installed_names'])
        self.assertEqual(model['summary']['evidence'],trace.evidence_counts(model['rows']))
        self.assertNotIn('31-C',trace.render(report,'q4'))
        for item in case['distinctions']:
            if 'related_receipt' in item:
                self.assertEqual(trace.digest(self.service/item['related_receipt']),item['receipt_sha256'])

    def test_no_promotion_or_reassignment(self):
        from tools.service_validation import contract_trace as trace
        case,=self.data['cases']
        for key,value in [('row',32),('public','quant.previous_token_scale'),
                          ('scope','w2_argument_proxy'),('operator_reproduced',False),
                          ('runtime_injectable',True),('service_reproduced',True),
                          ('service_recovery_proven',True),('field_verified',True),
                          ('qualification_granted',True),('historical_cause_proven',True)]:
            bad=dict(self.data,cases=[{**case,key:value}])
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'OPERATOR_CASE_SCOPE'):
                trace.operator_cases(bad,self.source)
        with self.assertRaisesRegex(ValueError,'OPERATOR_CASE_SOURCE'):
            trace.operator_cases(self.data,'different')
        with self.assertRaisesRegex(ValueError,'DUPLICATE_OPERATOR_CASE_ID'):
            trace.operator_cases(dict(self.data,cases=[case,case]),self.source)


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

class NumericLinks(unittest.TestCase):
    def setUp(self):
        from test_projection_sample_report import review_fixture
        from tools.service_validation.projection_sample_report import aggregate
        r=review_fixture()
        r.update(yellow_elf=False,boundary_pass=[],image='image',manifest='plan',model='weights',
                 archive='raw-m',run='run-m',release=dict(completed=3,removed=True,exit=0))
        w=dict(archive_sha='raw-old',run='old',api_count=1,protocol='test',manifest='plan',
               image='image',model_identity='weights',model='q4',selection=r['scope'],pairs=[],
               source='paired-review.json',review_sha='paired')
        for c in r['cycles']:
            mode=c['producer_mode']
            c.update(variant='example.'+mode,waves=[dict(hits=[0,0])])
            packet=c['numeric'][0]['samples'][0]
            if mode=='shared_int8':
                packet['requests_below_peak']=1
            w['pairs'].append(dict(contract=dict(row=9 if mode=='saturation' else 10,mode=mode,
                                   name=c['variant'],public=c['public'],version=c['version'])))
        self.report=r
        self.coverage=dict(windows=[w])
        self.summary=aggregate(r)

    def collect(self):
        from tools.service_validation.contract_trace import measured_cycles
        return list(measured_cycles(self.coverage,self.report,self.summary))

    def test_separate_observations_do_not_convert_to_paired_qualification(self):
        entries=self.collect()
        self.assertEqual([(model,n) for model,n,c in entries],[('q4',9),('q4',10),('q4',10)])
        for _,_,c in entries:
            self.assertEqual(c['first_wave_hits'],[0,0])
            self.assertTrue(c['states_restored'])
            self.assertEqual(c['restored_token_equal'],[False])
            self.assertEqual(c['sampled_paths'],[2,0])
            self.assertIsNone(c['grade'])
            self.assertFalse(c['qualification_granted'])
        self.assertEqual(entries[1][-1]['samples']['lower_peak_and_new_merge'],1)

    def test_no_collective_grant_if_merge_and_different_peaks_in_distinct_packets(self):
        from tools.service_validation.projection_sample_report import aggregate
        ranks=self.report['cycles'][1]['numeric']
        first,=ranks[0]['samples']
        ranks[1].update(samples=[dict(first,merged_pairs=0)],unobserved=[])
        first.update(requests_below_peak=0)
        self.summary=aggregate(self.report)
        counts=self.collect()[1][-1]['samples']
        self.assertEqual([counts[k] for k in ('packets_with_lower_peak_request','packets_with_new_merges',
                                              'lower_peak_and_new_merge')],[1,1,0])

    def test_deployment_or_version_substitution_and_duplicate_candidates(self):
        original=self.coverage['windows'][0]
        for field in ('model_identity','image','manifest','protocol','selection'):
            self.coverage['windows']=[dict(original,**{field:'other'})]
            with self.assertRaisesRegex(ValueError,'MEASURE_SOURCE_SCOPE'):
                self.collect()
        self.coverage['windows']=[original,original]
        with self.assertRaisesRegex(ValueError,'MEASURE_SOURCE_SCOPE'):
            self.collect()
        self.coverage['windows']=[original]
        original['pairs'][1]['contract']['version']='old'
        with self.assertRaisesRegex(ValueError,'MEASURE_SOURCE_SCOPE'):
            self.collect()

    def test_repeat_scope_uses_only_the_original_verified_receipt_per_generation(self):
        from tools.service_validation.contract_trace import measured_cycles
        previous={c['generation']:c for _,_,c in self.collect()}
        original,=self.coverage['windows']
        later=dict(original,source='later.json',review_sha='different',archive_sha='new',run='next')
        self.coverage['windows']=[later,original]
        def replay():
            return list(measured_cycles(self.coverage,self.report,self.summary,previous=previous))
        self.assertEqual([c['comparison'] for _,_,c in replay()],['paired-review.json']*3)
        original['review_sha']='mutated'
        with self.assertRaisesRegex(ValueError,'MEASURE_SOURCE_SCOPE'):
            replay()
        original['review_sha']='paired'
        previous[2]['run']='different'
        with self.assertRaisesRegex(ValueError,'MEASURE_LINEAGE_IDENTITY'):
            replay()
        previous.pop(2)
        with self.assertRaisesRegex(ValueError,'MEASURE_LINEAGE_GENERATIONS'):
            replay()

    def test_no_stale_value_or_reused_archive(self):
        self.coverage['windows'][0]['archive_sha']='raw-m'
        with self.assertRaisesRegex(ValueError,'MEASURE_CONTEXT'):
            self.collect()
        self.coverage['windows'][0]['archive_sha']='prior'
        self.summary['cycles'][2]['sampled']['new_clipped']+=1
        with self.assertRaisesRegex(ValueError,'MEASURE_RECOUNT'):
            self.collect()

    def test_reject_abnormal_exit(self):
        self.report['release']['exit']=1
        with self.assertRaisesRegex(ValueError,'MEASURE_RELEASE'):
            self.collect()

    def test_attach_uses_bound_files_without_overwriting_pair_or_grades(self):
        import json
        import tempfile
        from pathlib import Path
        from tools.service_validation.contract_trace import attach_measurements, digest
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            def save(name,value):
                path=folder/name
                path.write_text(json.dumps(value),encoding='utf-8')
                return digest(path)
            prior=save('coverage.json',self.coverage)
            self.summary['review_sha256']=save('sample-review.json',self.report)
            save('sample-numeric.json',self.summary)
            rows=[dict(row=n,selection_reviews=[]) for n in range(1,42)]
            for pair in self.coverage['windows'][0]['pairs']:
                item=pair['contract']
                rows[item['row']-1]['selection_reviews'].append(
                    dict(public=item['public'],version=item['version'],recorded_grade='historical',
                         source='paired-review.json',review_sha='paired'))
            bundle=dict(files={'coverage.json':prior},scope_by_model=dict(q4=dict(rows=rows)))
            def attach(*labels):
                attach_measurements(folder,bundle,'coverage.json',labels)
            with self.assertRaisesRegex(ValueError,'MEASURE_NAME'):
                attach('../other')
            with self.assertRaisesRegex(ValueError,'MEASURE_DUPLICATE'):
                attach('sample','sample')
            self.assertNotIn('measurements',rows[8])
            attach('sample')
            self.assertEqual(len(rows[9]['measurements']),2)
            self.assertEqual(rows[9]['selection_reviews'][0]['recorded_grade'],'historical')
            with self.assertRaisesRegex(ValueError,'MEASURE_REPEATED'):
                attach('sample')
            trace=save('prior.json',bundle)
            def repeat(expected):
                renewed=dict(files={'coverage.json':prior},scope_by_model=dict(q4=dict(rows=rows)))
                attach_measurements(folder,renewed,'coverage.json',['sample'],prior_trace=('prior.json',expected))
                return renewed
            with self.assertRaisesRegex(ValueError,'MEASURE_LINEAGE_SHA'):
                repeat('wrong')
            self.assertEqual(repeat(trace)['measurement_lineage']['sha256'],trace)
            save('sample-numeric.json',dict(self.summary,reporter_sha256='different'))
            with self.assertRaisesRegex(ValueError,'MEASURE_LINEAGE_FILES'):
                repeat(trace)
            save('sample-review.json',dict(self.report,wheel='other'))
            with self.assertRaisesRegex(ValueError,'MEASURE_REVIEW_SHA'):
                attach('sample')


class IndependentTPProfile(unittest.TestCase):
    def setUp(self):
        self.members=[0,1]
        route=dict(op='SUM',dtype='bf16',step='local_absmax',bits=8,model='q4',
                   unsharded_tokens=True,group=[0,1],consumer='actual_reader')
        first=dict(step=1,same_scale=False,scale=['x','y'],received='pair')
        self.entry=dict(program='dcat',generation=1,states_restored=True,both=True,persistent=True,
                        qualification_granted=False,calls=[1,1],hits=[1,1],readers=[1,1],
                        sum=dict(steps=[first],site='projection',step_count=1,
                                 native_proven=False,dispatch=route))
        source=dict(step=1,ranks=[dict(scale='x'),dict(scale='y')],same_peak=False)
        self.scale=dict(generation=1,program='dcat',steps=[source],distinguishable_steps=1,
                        same_peak_steps=0,independent_words=128,outside_shared_words=25)
        self.records=[dict(generation=1,label='dcat-entry',rank=r,step=1,site='projection',
                           result='pair',dtype='BFP16',count=1024) for r in self.members]

    def verify(self):
        from tools.service_validation.contract_trace import measured_tp_cycle
        return measured_tp_cycle(self.entry,self.scale,self.records,self.members)

    def test_only_one_observed_step(self):
        observed=self.verify()
        self.assertEqual((observed['profiled_step'],observed['distinct'],observed['reader']),
                         (1,1,'actual_reader'))
        self.assertNotIn('grade',observed)
        self.assertNotIn('native_proven',observed)

    def test_wrong_collective_and_rank_scope(self):
        route=self.entry['sum']['dispatch']
        for key,value in [('group',[1,0]),('op','MAX'),('bits',2),('dtype','int8'),
                          ('unsharded_tokens',False),('step','shared')]:
            with self.subTest(key=key):
                initial=route[key]
                route[key]=value
                with self.assertRaisesRegex(ValueError,'TP_TRACE_ROUTE'):
                    self.verify()
                route[key]=initial

    def test_no_borrowed_peer_or_later_step(self):
        for key,value in [('generation',2),('step',2),('rank',0),('site','other'),('result','other'),
                          ('dtype','FP16'),('label','cfe-entry')]:
            with self.subTest(key=key):
                initial=self.records[1][key]
                self.records[1][key]=value
                with self.assertRaisesRegex(ValueError,'TP_TRACE_PROFILE'):
                    self.verify()
                self.records[1][key]=initial

    def test_both_readers_and_recovery_required(self):
        for key,value in [('states_restored',False),('readers',[1,0]),('qualification_granted',True)]:
            with self.subTest(key=key):
                initial=self.entry[key]
                self.entry[key]=value
                with self.assertRaisesRegex(ValueError,'TP_TRACE_CYCLE'):
                    self.verify()
                self.entry[key]=initial

    def test_same_or_crossed_peaks(self):
        self.scale['steps'][0]['ranks'].reverse()
        with self.assertRaisesRegex(ValueError,'TP_TRACE_SCALE'):
            self.verify()
        self.scale['steps'][0].update(same_peak=True,ranks=[dict(scale='x'),dict(scale='x')])
        self.scale.update(same_peak_steps=1,distinguishable_steps=0,outside_shared_words=0)
        self.entry['sum']['steps'][0].update(same_scale=True,scale=['x','x'])
        observed=self.verify()
        self.assertEqual((observed['equal_peak'],observed['distinct']),(1,0))


class NumericAttribution(unittest.TestCase):
    def test_keep_unobserved_separate_from_zero(self):
        from tools.service_validation.contract_trace import replay_text
        self.assertEqual(replay_text({}), '')
        self.assertIn('没有差异包',replay_text(dict(fixed_replay=dict(packets_with_replay=0,counts={}))))

    def test_guard_is_only_in_routed_replay(self):
        from tools.service_validation.contract_trace import replay_text
        routed=dict(division=2,guard=1,rounding=0,conversion=0,mixed=1,unresolved=1,replay_code_delta=2)
        observed=replay_text(dict(fixed_replay=dict(packets_with_replay=3,counts=routed)))
        self.assertIn('商 2、保护条件 1',observed)
        self.assertIn('多阶段 1、未解释 1',observed)
        self.assertIn('实收码共 2 个差异',observed)
        plain=dict(reproduced_division=4,reproduced_round=0,reproduced_cast=0,mixed_stage=0,
                   unresolved=0,replay_code_delta=0)
        observation=replay_text(dict(arithmetic_replay=plain))
        self.assertIn('商 4',observation)
        self.assertNotIn('保护条件',observation)
